import axios from "axios";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

export type TicketPriority = "Low" | "Medium" | "High";

export interface Ticket {
  ticketId: string;
  subject: string;
  status: "Open" | "Resolved" | "Pending";
  priority: TicketPriority;
}

const RAG_BASE_URL = process.env.RAG_BASE_URL ?? "http://localhost:8000";

function logToolEvent(payload: Record<string, unknown>): void {
  console.log(
    JSON.stringify({
      service: "orchestrator",
      component: "tools",
      timestamp: new Date().toISOString(),
      ...payload,
    })
  );
}

function buildToolResult<T>(
  toolName: string,
  ok: boolean,
  input: Record<string, unknown>,
  data: T | null,
  latencyMs: number,
  error?: string
) {
  return {
    tool: toolName,
    ok,
    input,
    data,
    error: error ?? null,
    latency_ms: latencyMs,
  };
}

export const queryKnowledgeBaseTool = tool(
  async ({ query, topK, includeDebug }) => {
    const started = Date.now();

    try {
      const response = await axios.post(
        `${RAG_BASE_URL}/rag/query`,
        {
          query,
          top_k: topK ?? 3,
          include_debug: includeDebug ?? false,
        },
        {
          timeout: 15000,
        }
      );

      const latencyMs = Date.now() - started;
      const results = Array.isArray(response.data?.results) ? response.data.results : [];
      const debug = response.data?.debug ?? null;

      logToolEvent({
        event: "rag_call_complete",
        tool: "queryKnowledgeBase",
        input: { query, topK: topK ?? 3, includeDebug: includeDebug ?? false },
        output: {
          results_count: results.length,
          similarities: results.map((item: any) => item?.similarity ?? null),
        },
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "queryKnowledgeBase",
        true,
        { query, topK: topK ?? 3, includeDebug: includeDebug ?? false },
        { results, debug },
        latencyMs
      );
    } catch (error) {
      const latencyMs = Date.now() - started;
      const message = error instanceof Error ? error.message : "Unknown RAG error";

      logToolEvent({
        event: "rag_call_failed",
        tool: "queryKnowledgeBase",
        input: { query, topK: topK ?? 3, includeDebug: includeDebug ?? false },
        error: message,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "queryKnowledgeBase",
        false,
        { query, topK: topK ?? 3, includeDebug: includeDebug ?? false },
        null,
        latencyMs,
        message
      );
    }
  },
  {
    name: "queryKnowledgeBase",
    description:
      "Retrieve relevant IT handbook guidance from the Python RAG service when the user asks for troubleshooting, policy, procedure, escalation, or SLA-related help.",
    schema: z.object({
      query: z.string().min(2).describe("The user query or handbook retrieval query."),
      topK: z.number().int().min(1).max(10).optional(),
      includeDebug: z.boolean().optional(),
    }),
  }
);

export const getEmployeeTicketsTool = tool(
  async ({ employeeId }) => {
    const started = Date.now();

    try {
      if (!employeeId.trim()) {
        throw new Error("employeeId is required.");
      }

      const tickets: Ticket[] = [
        {
          ticketId: "INC-4021",
          subject: "Outlook not syncing",
          status: "Resolved",
          priority: "Medium",
        },
        {
          ticketId: "INC-4056",
          subject: "VPN access request",
          status: "Open",
          priority: "High",
        },
      ];

      const latencyMs = Date.now() - started;

      logToolEvent({
        event: "tool_call_complete",
        tool: "getEmployeeTickets",
        input: { employeeId },
        output: { tickets },
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "getEmployeeTickets",
        true,
        { employeeId },
        { tickets },
        latencyMs
      );
    } catch (error) {
      const latencyMs = Date.now() - started;
      const message = error instanceof Error ? error.message : "Unknown ticket lookup error";

      logToolEvent({
        event: "tool_call_failed",
        tool: "getEmployeeTickets",
        input: { employeeId },
        error: message,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "getEmployeeTickets",
        false,
        { employeeId },
        null,
        latencyMs,
        message
      );
    }
  },
  {
    name: "getEmployeeTickets",
    description:
      "Look up the employee's existing IT tickets so the system can answer status questions or avoid duplicate ticket creation.",
    schema: z.object({
      employeeId: z.string().min(1).describe("Employee ID such as E1001."),
    }),
  }
);

export const createSupportTicketTool = tool(
  async ({ employeeId, subject, description, priority }) => {
    const started = Date.now();

    try {
      if (!employeeId.trim()) {
        throw new Error("employeeId is required.");
      }
      if (!subject.trim()) {
        throw new Error("subject is required.");
      }
      if (!description.trim()) {
        throw new Error("description is required.");
      }

      const result = {
        success: true,
        ticketId: `INC-${Math.floor(1000 + Math.random() * 9000)}`,
        message: "Ticket created and assigned to L1 Support.",
      };

      const latencyMs = Date.now() - started;

      logToolEvent({
        event: "tool_call_complete",
        tool: "createSupportTicket",
        input: { employeeId, subject, description, priority },
        output: result,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "createSupportTicket",
        true,
        { employeeId, subject, description, priority },
        result,
        latencyMs
      );
    } catch (error) {
      const latencyMs = Date.now() - started;
      const message = error instanceof Error ? error.message : "Unknown ticket creation error";

      logToolEvent({
        event: "tool_call_failed",
        tool: "createSupportTicket",
        input: { employeeId, subject, description, priority },
        error: message,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "createSupportTicket",
        false,
        { employeeId, subject, description, priority },
        null,
        latencyMs,
        message
      );
    }
  },
  {
    name: "createSupportTicket",
    description:
      "Create a new IT support ticket once enough details are available and duplicate checks have passed.",
    schema: z.object({
      employeeId: z.string().min(1),
      subject: z.string().min(1),
      description: z.string().min(1),
      priority: z.enum(["Low", "Medium", "High"]),
    }),
  }
);

export const checkSoftwareEntitlementTool = tool(
  async ({ employeeId, softwareName }) => {
    const started = Date.now();

    try {
      if (!employeeId.trim()) {
        throw new Error("employeeId is required.");
      }
      if (!softwareName.trim()) {
        throw new Error("softwareName is required.");
      }

      const result = {
        employeeId,
        software: softwareName,
        entitled: false,
        approvalRequired: true,
      };

      const latencyMs = Date.now() - started;

      logToolEvent({
        event: "tool_call_complete",
        tool: "checkSoftwareEntitlement",
        input: { employeeId, softwareName },
        output: result,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "checkSoftwareEntitlement",
        true,
        { employeeId, softwareName },
        result,
        latencyMs
      );
    } catch (error) {
      const latencyMs = Date.now() - started;
      const message =
        error instanceof Error ? error.message : "Unknown entitlement check error";

      logToolEvent({
        event: "tool_call_failed",
        tool: "checkSoftwareEntitlement",
        input: { employeeId, softwareName },
        error: message,
        latency_ms: latencyMs,
      });

      return buildToolResult(
        "checkSoftwareEntitlement",
        false,
        { employeeId, softwareName },
        null,
        latencyMs,
        message
      );
    }
  },
  {
    name: "checkSoftwareEntitlement",
    description:
      "Check whether an employee is entitled to use a specific software product and whether approval is required.",
    schema: z.object({
      employeeId: z.string().min(1),
      softwareName: z.string().min(1),
    }),
  }
);

export const allTools = [
  queryKnowledgeBaseTool,
  getEmployeeTicketsTool,
  createSupportTicketTool,
  checkSoftwareEntitlementTool,
];
 