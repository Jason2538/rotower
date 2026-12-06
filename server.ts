import "dotenv/config";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer, WebSocket } from "ws";
import { GoogleGenAI, Modality, type LiveServerMessage } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Dedicated v1beta Live API client (module scope)
const liveAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

const ALLOWED_LANGUAGES = new Set([
  "ko",
  "en",
  "ja",
  "zh",
  "es",
  "fr",
  "de",
  "vi",
  "th",
  "pt",
  "id",
]);

const ALLOWED_PRESET_VOICES = new Set([
  "Kore",
  "Puck",
  "Zephyr",
  "Charon",
  "Fenrir",
]);

interface LiveSessionHandle {
  sendRealtimeInput: (input: {
    audio: { data: string; mimeType: string };
  }) => void;
  close: () => void;
}

function safeSend(ws: WebSocket, payload: Record<string, unknown>): void {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

interface PlayerRankingEntry {
  playerId: string;
  nickname: string;
  bestScore: number;
  bestEndlessWave: number;
  storyCleared: number;
  ultraClears: number;
  totalClears: number;
  power: number;
  secretCount: number;
  deck: string[];
  lastSeen: number;
}

const RANKINGS_DIR = path.resolve(__dirname, "data");
const RANKINGS_FILE = path.join(RANKINGS_DIR, "rankings.json");
const ONLINE_WINDOW_MS = 90_000;
const MAX_RANKING_PLAYERS = 500;
const rankingMap = new Map<string, PlayerRankingEntry>();
const syncRateWindow = new Map<string, { count: number; resetAt: number }>();

function clampInt(val: unknown, min: number, max: number): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, Math.floor(n)));
}

function sanitizeNickname(raw: unknown): string {
  if (typeof raw !== "string") return "별수호자";
  const cleaned = raw
    .replace(/[<>&"'`\x00-\x1f\x7f]/g, "")
    .trim()
    .slice(0, 18);
  return cleaned || "별수호자";
}

function sanitizeDeck(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw.slice(0, 6)) {
    if (typeof item === "string" && /^[a-z0-9_]{1,32}$/.test(item)) {
      out.push(item);
    }
  }
  return out;
}

function loadRankingsFromDisk(): void {
  try {
    if (!fs.existsSync(RANKINGS_FILE)) return;
    const raw = fs.readFileSync(RANKINGS_FILE, "utf8");
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (
        item &&
        typeof item === "object" &&
        typeof item.playerId === "string" &&
        /^[a-zA-Z0-9_-]{6,48}$/.test(item.playerId)
      ) {
        rankingMap.set(item.playerId, {
          playerId: item.playerId,
          nickname: sanitizeNickname(item.nickname),
          bestScore: clampInt(item.bestScore, 0, 999_999_999),
          bestEndlessWave: clampInt(item.bestEndlessWave, 0, 9999),
          storyCleared: clampInt(item.storyCleared, 0, 14),
          ultraClears: clampInt(item.ultraClears, 0, 9999),
          totalClears: clampInt(item.totalClears, 0, 99_999),
          power: clampInt(item.power, 0, 9_999_999),
          secretCount: clampInt(item.secretCount, 0, 60),
          deck: sanitizeDeck(item.deck),
          lastSeen: clampInt(item.lastSeen, 0, Date.now() + 60_000),
        });
      }
    }
  } catch {
    // ignore corrupt disk file on startup
  }
}

let saveTimer: ReturnType<typeof setTimeout> | null = null;
function scheduleSaveRankings(): void {
  if (saveTimer) return;
  saveTimer = setTimeout(() => {
    saveTimer = null;
    try {
      fs.mkdirSync(RANKINGS_DIR, { recursive: true });
      const entries = Array.from(rankingMap.values())
        .sort((a, b) => b.bestScore - a.bestScore || b.lastSeen - a.lastSeen)
        .slice(0, MAX_RANKING_PLAYERS);
      const tmp = `${RANKINGS_FILE}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(entries), "utf8");
      fs.renameSync(tmp, RANKINGS_FILE);
    } catch {
      // ignore write errors in ephemeral/read-only runtimes
    }
  }, 1000);
}

function buildRankedList(sortKey: string) {
  const now = Date.now();
  const list = Array.from(rankingMap.values()).map((entry) => ({
    ...entry,
    online: now - entry.lastSeen <= ONLINE_WINDOW_MS,
  }));

  list.sort((a, b) => {
    if (sortKey === "wave") {
      return b.bestEndlessWave - a.bestEndlessWave || b.bestScore - a.bestScore;
    }
    if (sortKey === "story") {
      return b.storyCleared - a.storyCleared || b.bestScore - a.bestScore;
    }
    if (sortKey === "ultra") {
      return b.ultraClears - a.ultraClears || b.bestScore - a.bestScore;
    }
    return b.bestScore - a.bestScore || b.power - a.power;
  });

  const onlineCount = list.filter((x) => x.online).length;
  return {
    totalPlayers: list.length,
    onlineCount,
    rankings: list.slice(0, 100),
  };
}

function checkSyncRateLimit(ip: string): boolean {
  const now = Date.now();
  if (syncRateWindow.size > 2000) {
    for (const [k, v] of syncRateWindow.entries()) {
      if (v.resetAt <= now) syncRateWindow.delete(k);
    }
  }
  const rec = syncRateWindow.get(ip);
  if (!rec || rec.resetAt <= now) {
    syncRateWindow.set(ip, { count: 1, resetAt: now + 60_000 });
    return true;
  }
  if (rec.count >= 60) return false;
  rec.count++;
  return true;
}

loadRankingsFromDisk();

async function startServer(): Promise<void> {
  const app = express();
  const server = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });

  app.use(express.json({ limit: "16kb" }));

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      liveTranslateAvailable: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.get("/api/rankings", (req, res) => {
    const sortRaw = typeof req.query.sort === "string" ? req.query.sort : "score";
    const sortKey = ["score", "wave", "story", "ultra"].includes(sortRaw)
      ? sortRaw
      : "score";
    res.json(buildRankedList(sortKey));
  });

  app.post("/api/rankings/sync", (req, res) => {
    const ip = req.ip || req.socket.remoteAddress || "unknown";
    if (!checkSyncRateLimit(ip)) {
      res.status(429).json({ ok: false, error: "Too many ranking updates" });
      return;
    }
    const body = req.body as Record<string, unknown> | null;
    if (!body || typeof body !== "object") {
      res.status(400).json({ ok: false, error: "Invalid payload" });
      return;
    }
    const playerId = typeof body.playerId === "string" ? body.playerId.trim() : "";
    if (!/^[a-zA-Z0-9_-]{6,48}$/.test(playerId)) {
      res.status(400).json({ ok: false, error: "Invalid playerId" });
      return;
    }

    const prev = rankingMap.get(playerId);
    const now = Date.now();
    const incomingScore = clampInt(body.bestScore, 0, 999_999_999);
    const incomingWave = clampInt(body.bestEndlessWave, 0, 9999);
    const incomingStory = clampInt(body.storyCleared, 0, 14);
    const incomingUltra = clampInt(body.ultraClears, 0, 9999);
    const incomingClears = clampInt(body.totalClears, 0, 99_999);

    const entry: PlayerRankingEntry = {
      playerId,
      nickname: sanitizeNickname(body.nickname),
      bestScore: prev ? Math.max(prev.bestScore, incomingScore) : incomingScore,
      bestEndlessWave: prev ? Math.max(prev.bestEndlessWave, incomingWave) : incomingWave,
      storyCleared: prev ? Math.max(prev.storyCleared, incomingStory) : incomingStory,
      ultraClears: prev ? Math.max(prev.ultraClears, incomingUltra) : incomingUltra,
      totalClears: prev ? Math.max(prev.totalClears, incomingClears) : incomingClears,
      power: clampInt(body.power, 0, 9_999_999),
      secretCount: clampInt(body.secretCount, 0, 60),
      deck: sanitizeDeck(body.deck),
      lastSeen: now,
    };

    rankingMap.set(playerId, entry);
    if (rankingMap.size > MAX_RANKING_PLAYERS) {
      const oldest = Array.from(rankingMap.values()).sort(
        (a, b) => a.bestScore - b.bestScore || a.lastSeen - b.lastSeen
      )[0];
      if (oldest && oldest.playerId !== playerId) {
        rankingMap.delete(oldest.playerId);
      }
    }
    scheduleSaveRankings();

    const sortRaw = typeof body.sort === "string" ? body.sort : "score";
    const sortKey = ["score", "wave", "story", "ultra"].includes(sortRaw)
      ? sortRaw
      : "score";
    const snapshot = buildRankedList(sortKey);
    const myRankIdx = snapshot.rankings.findIndex((r) => r.playerId === playerId);
    res.json({
      ok: true,
      myRank: myRankIdx >= 0 ? myRankIdx + 1 : null,
      ...snapshot,
    });
  });

  server.on("upgrade", (request, socket, head) => {
    const reqUrl = new URL(
      request.url || "/",
      `http://${request.headers.host || "localhost"}`
    );
    if (reqUrl.pathname === "/ws/live-translate") {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit("connection", ws, request);
      });
    } else {
      socket.destroy();
    }
  });

  wss.on("connection", (clientWs) => {
    let sessionPromise: Promise<LiveSessionHandle> | null = null;
    let activeSession: LiveSessionHandle | null = null;
    let closed = false;

    const closeSession = () => {
      if (activeSession) {
        try {
          activeSession.close();
        } catch {
          // ignore close errors
        }
        activeSession = null;
      }
      sessionPromise = null;
    };

    const connectTranslateSession = (
      targetLanguageCode: string,
      voiceName?: string
    ) => {
      closeSession();

      if (!process.env.GEMINI_API_KEY) {
        safeSend(clientWs, {
          type: "error",
          message:
            "GEMINI_API_KEY가 설정되어 있지 않습니다. Settings > Secrets 패널에서 API 키를 확인해 주세요.",
        });
        return;
      }

      const lang = ALLOWED_LANGUAGES.has(targetLanguageCode)
        ? targetLanguageCode
        : "en";

      const config: Record<string, unknown> = {
        responseModalities: [Modality.AUDIO],
        inputAudioTranscription: {},
        outputAudioTranscription: {},
        translationConfig: {
          targetLanguageCode: lang,
          echoTargetLanguage: false,
        },
      };

      if (voiceName && ALLOWED_PRESET_VOICES.has(voiceName)) {
        config.speechConfig = {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName },
          },
        };
      }

      const connecting = liveAi.live
        .connect({
          model: "gemini-4-live-translate",
          config,
          callbacks: {
            onopen: () => {
              if (!closed) {
                safeSend(clientWs, {
                  type: "ready",
                  targetLanguageCode: lang,
                  voiceMode:
                    voiceName && ALLOWED_PRESET_VOICES.has(voiceName)
                      ? voiceName
                      : "mirror",
                });
              }
            },
            onmessage: (message: LiveServerMessage) => {
              if (closed) return;
              const content = message.serverContent;
              if (content?.inputTranscription?.text) {
                safeSend(clientWs, {
                  type: "inputTranscript",
                  text: content.inputTranscription.text,
                });
              }
              if (content?.outputTranscription?.text) {
                safeSend(clientWs, {
                  type: "outputTranscript",
                  text: content.outputTranscription.text,
                });
              }
              if (content?.interrupted) {
                safeSend(clientWs, { type: "interrupted" });
              }
              for (const part of content?.modelTurn?.parts ?? []) {
                if (part.inlineData?.data) {
                  safeSend(clientWs, {
                    type: "audio",
                    audio: part.inlineData.data,
                  });
                }
              }
              if (content?.turnComplete) {
                safeSend(clientWs, { type: "turnComplete" });
              }
            },
            onerror: (err: unknown) => {
              const msg =
                err instanceof Error
                  ? err.message
                  : "실시간 음성 번역 연결 중 오류가 발생했습니다.";
              safeSend(clientWs, { type: "error", message: msg });
            },
            onclose: () => {
              if (!closed) {
                safeSend(clientWs, { type: "closed" });
              }
            },
          },
        })
        .then((session) => {
          const typed = session as unknown as LiveSessionHandle;
          if (closed) {
            try {
              typed.close();
            } catch {
              // ignore
            }
          } else {
            activeSession = typed;
          }
          return typed;
        })
        .catch((err: unknown) => {
          const msg =
            err instanceof Error
              ? err.message
              : "실시간 번역 세션 시작에 실패했습니다.";
          safeSend(clientWs, { type: "error", message: msg });
          sessionPromise = null;
          throw err;
        });

      sessionPromise = connecting;
    };

    clientWs.on("message", (raw) => {
      try {
        const msg = JSON.parse(raw.toString()) as {
          type?: string;
          targetLanguageCode?: string;
          voiceName?: string;
          audio?: string;
        };

        if (msg.type === "start") {
          connectTranslateSession(
            msg.targetLanguageCode || "en",
            msg.voiceName
          );
        } else if (msg.type === "stop") {
          closeSession();
          safeSend(clientWs, { type: "stopped" });
        } else if (msg.type === "audio" && typeof msg.audio === "string") {
          if (sessionPromise) {
            const audioChunk = msg.audio;
            sessionPromise
              .then((session) => {
                if (!closed && activeSession === session) {
                  session.sendRealtimeInput({
                    audio: {
                      data: audioChunk,
                      mimeType: "audio/pcm;rate=16000",
                    },
                  });
                }
              })
              .catch(() => {
                // Error already reported to client
              });
          }
        }
      } catch {
        safeSend(clientWs, {
          type: "error",
          message: "잘못된 번역 메시지 형식입니다.",
        });
      }
    });

    clientWs.on("close", () => {
      closed = true;
      closeSession();
    });

    clientWs.on("error", () => {
      closed = true;
      closeSession();
    });
  });

  // Serve index.html directly (pure standalone single-file HTML/CSS/JS game)
  const distDir = path.resolve(__dirname, "dist");
  const isProd = process.env.NODE_ENV === "production" && fs.existsSync(distDir);

  if (isProd) {
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const PORT = Number(process.env.PORT) || 3000;
  server.listen(PORT, "0.0.0.0", () => {
    console.log(`Star Block TD server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
