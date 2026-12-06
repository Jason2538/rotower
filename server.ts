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

async function startServer(): Promise<void> {
  const app = express();
  const server = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      liveTranslateAvailable: Boolean(process.env.GEMINI_API_KEY),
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
