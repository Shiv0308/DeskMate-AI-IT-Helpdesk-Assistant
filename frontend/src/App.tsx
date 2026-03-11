import React, { useMemo, useState } from "react";

type Role = "user" | "assistant";

interface ToolTrace {
  tool: string;
  why_called: string;
  input: Record<string, unknown>;
  output?: unknown;
  error?: string;
  latency_ms: number;
}

interface RagContextItem {
  chunk: string;
  source: string;
  similarity: number | null;
}

interface ChatResponse {
  requestId: string | null;
  answer: string;
  tools_invoked: ToolTrace[];
  rag_context: RagContextItem[];
  errors: string[];
  activity: string[];
}

interface DebugResponse {
  raw_user_query: string;
  employee_id: string;
  intent_classification: unknown;
  rag_calls: Array<Record<string, unknown>>;
  tools_invoked: ToolTrace[];
  final_prompt_sent_to_llm: string | null;
  token_usage: Record<string, unknown> | null;
  per_step_latency_ms: Record<string, number>;
  total_execution_time_ms: number;
  rag_context: RagContextItem[];
  answer: string;
  errors: string[];
  activity: string[];
  fallback_paths_taken: string[];
  nodes_visited: string[];
}

interface Message {
  role: Role;
  content: string;
  requestId?: string | null;
  chatTrace?: ChatResponse;
  debugTrace?: DebugResponse | null;
}

const API_BASE = "http://localhost:3001";

export default function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [showDebug, setShowDebug] = useState(false);
  const [activity, setActivity] = useState<string[]>([]);
  const [debugLoading, setDebugLoading] = useState(false);

  const lastAssistantMessage = useMemo(
    () => [...messages].reverse().find((item) => item.role === "assistant"),
    [messages]
  );

  async function handleSend(): Promise<void> {
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setLoading(true);
    setActivity(["DeskMate is processing your request..."]);

    try {
      const chatResponse = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, employeeId: "E1001" }),
      });

      const chatData = (await chatResponse.json()) as ChatResponse;

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            chatData.answer ||
            (chatData.errors.length > 0
              ? `Error: ${chatData.errors.join(", ")}`
              : "No answer returned."),
          requestId: chatData.requestId,
          chatTrace: chatData,
          debugTrace: null,
        },
      ]);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Unexpected frontend error";

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `⚠️ Connection error: ${message}`,
        },
      ]);
    } finally {
      setLoading(false);
      setActivity([]);
    }
  }

  async function fetchDebugTrace(): Promise<void> {
    const lastAssistant = [...messages].reverse().find((item) => item.role === "assistant");

    if (!lastAssistant?.requestId || debugLoading) return;
    if (lastAssistant.debugTrace) return;

    setDebugLoading(true);

    try {
      const response = await fetch(`${API_BASE}/api/debug/${lastAssistant.requestId}`);

      if (!response.ok) {
        throw new Error("Failed to fetch debug trace.");
      }

      const debugData = (await response.json()) as DebugResponse;

      setMessages((prev) => {
        const updated = [...prev];
        for (let i = updated.length - 1; i >= 0; i -= 1) {
          if (
            updated[i].role === "assistant" &&
            updated[i].requestId === lastAssistant.requestId
          ) {
            updated[i] = {
              ...updated[i],
              debugTrace: debugData,
            };
            break;
          }
        }
        return updated;
      });
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Failed to load debug trace.";

      setMessages((prev) => {
        const updated = [...prev];
        for (let i = updated.length - 1; i >= 0; i -= 1) {
          if (
            updated[i].role === "assistant" &&
            updated[i].requestId === lastAssistant.requestId
          ) {
            updated[i] = {
              ...updated[i],
              debugTrace: {
                raw_user_query: "",
                employee_id: "",
                intent_classification: { error: message },
                rag_calls: [],
                tools_invoked: [],
                final_prompt_sent_to_llm: null,
                token_usage: null,
                per_step_latency_ms: {},
                total_execution_time_ms: 0,
                rag_context: [],
                answer: "",
                errors: [message],
                activity: [],
                fallback_paths_taken: [],
                nodes_visited: [],
              },
            };
            break;
          }
        }
        return updated;
      });
    } finally {
      setDebugLoading(false);
    }
  }

  async function handleToggleDebug(): Promise<void> {
    const nextValue = !showDebug;
    setShowDebug(nextValue);

    if (nextValue) {
      await fetchDebugTrace();
    }
  }

  return (
    <div
      style={{
        padding: "24px",
        maxWidth: "920px",
        margin: "0 auto",
        fontFamily: "Segoe UI, sans-serif",
      }}
    >
      <h1>DeskMate IT Support</h1>
      <p>Ask about VPN, password resets, software access, handbook guidance, or tickets.</p>

      <div
        style={{
          height: "460px",
          overflowY: "auto",
          border: "1px solid #ddd",
          borderRadius: "12px",
          background: "#fafafa",
          padding: "16px",
          marginBottom: "16px",
        }}
      >
        {messages.map((message, index) => (
          <div
            key={`${message.role}-${index}`}
            style={{
              textAlign: message.role === "user" ? "right" : "left",
              marginBottom: "16px",
            }}
          >
            <div
              style={{
                display: "inline-block",
                maxWidth: "82%",
                whiteSpace: "pre-wrap",
                padding: "12px",
                borderRadius: "12px",
                background: message.role === "user" ? "#dbeafe" : "#ffffff",
                border: "1px solid #e5e7eb",
              }}
            >
              <strong>{message.role === "user" ? "You" : "DeskMate"}</strong>
              <div style={{ marginTop: "6px" }}>{message.content}</div>

              {message.chatTrace?.activity?.length ? (
                <div style={{ marginTop: "10px", color: "#374151" }}>
                  <strong>Agent Activity</strong>
                  <ul style={{ marginTop: "6px", marginBottom: 0 }}>
                    {message.chatTrace.activity.map((step, stepIndex) => (
                      <li key={`${step}-${stepIndex}`}>{step}</li>
                    ))}
                  </ul>
                </div>
              ) : null}

              {message.chatTrace?.errors?.length ? (
                <div style={{ marginTop: "10px", color: "#b91c1c" }}>
                  <strong>Errors:</strong>
                  <ul style={{ marginTop: "6px", marginBottom: 0 }}>
                    {message.chatTrace.errors.map((errorItem, errorIndex) => (
                      <li key={`${errorItem}-${errorIndex}`}>{errorItem}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>
          </div>
        ))}

        {loading ? (
          <div style={{ color: "#555" }}>
            <strong>Processing</strong>
            <ul style={{ marginTop: "6px" }}>
              {activity.map((step, index) => (
                <li key={`${step}-${index}`}>{step}</li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>

      <div style={{ display: "flex", gap: "12px" }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              void handleSend();
            }
          }}
          placeholder="My VPN keeps disconnecting when I switch to Wi-Fi..."
          disabled={loading}
          style={{
            flex: 1,
            padding: "12px",
            borderRadius: "8px",
            border: "1px solid #ccc",
          }}
        />

        <button
          onClick={() => void handleSend()}
          disabled={loading}
          style={{
            padding: "12px 18px",
            borderRadius: "8px",
            border: "none",
            background: "#2563eb",
            color: "white",
            cursor: "pointer",
          }}
        >
          Send
        </button>
      </div>

      <div style={{ marginTop: "20px" }}>
        <button
          onClick={() => void handleToggleDebug()}
          style={{
            background: "transparent",
            border: "none",
            color: "#2563eb",
            cursor: "pointer",
            padding: 0,
          }}
          disabled={debugLoading}
        >
          {showDebug ? "Hide" : "Show"} Debug Trace
        </button>

        {debugLoading ? (
          <div style={{ marginTop: "12px", color: "#555" }}>Loading debug trace...</div>
        ) : null}

        {showDebug && lastAssistantMessage?.chatTrace ? (
          <pre
            style={{
              marginTop: "12px",
              background: "#111827",
              color: "#e5e7eb",
              padding: "16px",
              borderRadius: "10px",
              overflowX: "auto",
              fontSize: "12px",
            }}
          >
            {JSON.stringify(
              {
                chat: lastAssistantMessage.chatTrace,
                debug: lastAssistantMessage.debugTrace ?? null,
              },
              null,
              2
            )}
          </pre>
        ) : null}
      </div>
    </div>
  );
}