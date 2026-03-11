import express, { Request, Response } from "express";
import cors from "cors";
import axios from "axios";
import crypto from "crypto";
import { executeDeskMate, DebugResponse } from "./agent";

const app = express();
const PORT = Number(process.env.PORT ?? "3001");
const RAG_BASE_URL = process.env.RAG_BASE_URL ?? "http://localhost:8000";

app.use(cors());
app.use(express.json());

const debugStore = new Map<string, DebugResponse>();

function logEvent(payload: Record<string, unknown>): void {
  console.log(
    JSON.stringify({
      service: "orchestrator",
      component: "api",
      timestamp: new Date().toISOString(),
      ...payload,
    })
  );
}

function storeDebugTrace(requestId: string, debug: DebugResponse): void {
  debugStore.set(requestId, debug);

  // Why expire stored traces:
  // For the assignment, in-memory storage is enough, but we should avoid keeping
  // debug traces forever and growing memory unnecessarily.
  setTimeout(() => {
    debugStore.delete(requestId);
  }, 5 * 60 * 1000);
}

app.get("/api/ping", (_req: Request, res: Response) => {
  return res.json({ ok: true, message: "Backend reachable" });
});

app.post("/api/chat", async (req: Request, res: Response) => {
  const started = Date.now();

  try {
    const { message, employeeId } = req.body as {
      message?: string;
      employeeId?: string;
    };

    if (!message || typeof message !== "string" || !message.trim()) {
      return res.status(400).json({
        requestId: null,
        answer: "",
        tools_invoked: [],
        rag_context: [],
        errors: ["A valid non-empty message is required."],
        activity: [],
      });
    }

    if (!employeeId || typeof employeeId !== "string" || !employeeId.trim()) {
      return res.status(400).json({
        requestId: null,
        answer: "",
        tools_invoked: [],
        rag_context: [],
        errors: ["A valid non-empty employeeId is required."],
        activity: [],
      });
    }

    const result = await executeDeskMate({
      message: message.trim(),
      employeeId: employeeId.trim(),
    });

    const requestId = crypto.randomUUID();
    storeDebugTrace(requestId, result.debug);

    logEvent({
      event: "api_chat_complete",
      employeeId,
      requestId,
      latency_ms: Date.now() - started,
      error_count: result.chat.errors.length,
    });

    return res.json({
      requestId,
      ...result.chat,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown orchestrator error";

    logEvent({
      event: "api_chat_failed",
      error: message,
      latency_ms: Date.now() - started,
    });

    return res.status(500).json({
      requestId: null,
      answer: "",
      tools_invoked: [],
      rag_context: [],
      errors: [message],
      activity: [],
    });
  }
});

app.get("/api/debug/:requestId", (req: Request, res: Response) => {
  const requestId=req.params.requestId as string;

  if(!requestId){
    return res.status(400).json({
      error:"Debug trace not found or expired"
    });
  }

  const debug = debugStore.get(requestId);

  if (!debug) {
    return res.status(404).json({
      error: "Debug trace not found or expired.",
    });
  }

  logEvent({
    event: "api_debug_fetch_complete",
    requestId,
  });

  return res.json(debug);
});

/**
* Why warm up the RAG service:
* It makes the first demo query more reliable and proves cross-service communication
* is working before the interviewer starts testing the UI.
*/
async function warmUpKnowledgeBase(): Promise<void> {
  try {
    logEvent({ event: "rag_warmup_started" });
    const response = await axios.post(`${RAG_BASE_URL}/rag/ingest`, {}, { timeout: 20000 });

    logEvent({
      event: "rag_warmup_complete",
      chunks_created: response.data?.chunks_created ?? null,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown warmup error";

    logEvent({
      event: "rag_warmup_failed",
      error: message,
    });
  }
}

app.listen(PORT, () => {
  logEvent({
    event: "server_started",
    port: PORT,
  });

  void warmUpKnowledgeBase();
});