import dotenv from "dotenv";
dotenv.config();

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import { z } from "zod";
import {
  checkSoftwareEntitlementTool,
  createSupportTicketTool,
  getEmployeeTicketsTool,
  queryKnowledgeBaseTool,
  Ticket,
} from "./tools";

const llm = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash",
  apiKey: process.env.GOOGLE_API_KEY,
  temperature: 0,
});

const intentSchema = z.object({
  outOfScope: z.boolean(),
  needsKnowledge: z.boolean(),
  needsTicketLookup: z.boolean(),
  needsTicketCreation: z.boolean(),
  needsSoftwareCheck: z.boolean(),

  issueType: z
    .enum(["vpn", "outlook", "wifi", "password", "software", "hardware", "general"])
    .nullable(),

  requestedOutcome: z
    .enum([
      "answer_only",
      "lookup_ticket",
      "create_ticket",
      "lookup_then_create_if_needed",
      "check_entitlement",
      "answer_and_recommend_next_step",
    ])
    .default("answer_only"),

  conditionalAction: z
    .enum(["none", "check_ticket_else_create", "check_entitlement_then_advise"])
    .default("none"),

  ticketSubject: z.string().nullable(),
  ticketDescription: z.string().nullable(),
  ticketPriority: z.enum(["Low", "Medium", "High"]).default("Medium"),
  softwareName: z.string().nullable(),
  missingInformation: z.array(z.string()),
  userFacingClarification: z.string().nullable(),
});

type IntentClassification = z.infer<typeof intentSchema>;

export interface ChatRequestBody {
  message: string;
  employeeId: string;
}

export interface ToolTrace {
  tool: string;
  why_called: string;
  input: Record<string, unknown>;
  output?: unknown;
  error?: string;
  latency_ms: number;
}

type RagContextItem = {
  chunk: string;
  source: string;
  similarity: number | null;
};

type CreatedTicketResult = {
  success: boolean;
  ticketId: string;
  message: string;
};

type SoftwareCheckResult = {
  employeeId: string;
  software: string;
  entitled: boolean;
  approvalRequired: boolean;
};

export interface ChatResponse {
  answer: string;
  tools_invoked: ToolTrace[];
  rag_context: RagContextItem[];
  errors: string[];
  activity: string[];
}

export interface DebugResponse {
  raw_user_query: string;
  employee_id: string;
  intent_classification: IntentClassification | null;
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

type AgentState = {
  message: string;
  employeeId: string;
  intent_classification: IntentClassification | null;
  rag_context: RagContextItem[];
  rag_calls: Array<Record<string, unknown>>;
  tools_invoked: ToolTrace[];
  existing_tickets: Ticket[];
  created_ticket: CreatedTicketResult | null;
  software_check_result: SoftwareCheckResult | null;
  errors: string[];
  activity: string[];
  fallback_paths_taken: string[];
  nodes_visited: string[];
  final_prompt_sent_to_llm: string | null;
  token_usage: Record<string, unknown> | null;
  per_step_latency_ms: Record<string, number>;
  answer: string | null;
};

const AgentStateAnnotation = Annotation.Root({
  message: Annotation<string>({
    reducer: (_prev, next) => next,
    default: () => "",
  }),
  employeeId: Annotation<string>({
    reducer: (_prev, next) => next,
    default: () => "",
  }),
  intent_classification: Annotation<IntentClassification | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  rag_context: Annotation<RagContextItem[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  rag_calls: Annotation<Array<Record<string, unknown>>>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  tools_invoked: Annotation<ToolTrace[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  existing_tickets: Annotation<Ticket[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  created_ticket: Annotation<CreatedTicketResult | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  software_check_result: Annotation<SoftwareCheckResult | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  errors: Annotation<string[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  activity: Annotation<string[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  fallback_paths_taken: Annotation<string[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  nodes_visited: Annotation<string[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  final_prompt_sent_to_llm: Annotation<string | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  token_usage: Annotation<Record<string, unknown> | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  per_step_latency_ms: Annotation<Record<string, number>>({
    reducer: (_prev, next) => next,
    default: () => ({}),
  }),
  answer: Annotation<string | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
});

function logEvent(payload: Record<string, unknown>): void {
  console.log(
    JSON.stringify({
      service: "orchestrator",
      component: "agent",
      timestamp: new Date().toISOString(),
      ...payload,
    })
  );
}

function createInitialState(body: ChatRequestBody): AgentState {
  return {
    message: body.message,
    employeeId: body.employeeId,
    intent_classification: null,
    rag_context: [],
    rag_calls: [],
    tools_invoked: [],
    existing_tickets: [],
    created_ticket: null,
    software_check_result: null,
    errors: [],
    activity: [],
    fallback_paths_taken: [],
    nodes_visited: [],
    final_prompt_sent_to_llm: null,
    token_usage: null,
    per_step_latency_ms: {},
    answer: null,
  };
}

function buildWhyCalled(
  intent: IntentClassification | null,
  toolName: string
): string {
  if (!intent) {
    return `tool=${toolName}; reason=intent_unavailable`;
  }

  return [
    `tool=${toolName}`,
    `requestedOutcome=${intent.requestedOutcome}`,
    `conditionalAction=${intent.conditionalAction}`,
    `issueType=${intent.issueType ?? "unknown"}`,
    `needsKnowledge=${intent.needsKnowledge}`,
    `needsTicketLookup=${intent.needsTicketLookup}`,
    `needsTicketCreation=${intent.needsTicketCreation}`,
    `needsSoftwareCheck=${intent.needsSoftwareCheck}`,
  ].join("; ");
}

async function invokeToolWithTrace<T>(
  state: AgentState,
  toolName: string,
  toolInvoke: () => Promise<any>
): Promise<T | null> {
  const started = Date.now();

  try {
    const result = await toolInvoke();
    const latencyMs =
      typeof result?.latency_ms === "number" ? result.latency_ms : Date.now() - started;

    state.tools_invoked.push({
      tool: toolName,
      why_called: buildWhyCalled(state.intent_classification, toolName),
      input: (result?.input ?? {}) as Record<string, unknown>,
      output: result?.data ?? null,
      error: typeof result?.error === "string" ? result.error : undefined,
      latency_ms: latencyMs,
    });

    if (!result?.ok) {
      state.errors.push(`${toolName} failed: ${result?.error ?? "Unknown error"}`);
      state.fallback_paths_taken.push(`${toolName}_failed`);
      return null;
    }

    return (result?.data ?? null) as T | null;
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown tool execution error";
    const latencyMs = Date.now() - started;

    state.tools_invoked.push({
      tool: toolName,
      why_called: buildWhyCalled(state.intent_classification, toolName),
      input: {},
      error: message,
      latency_ms: latencyMs,
    });

    state.errors.push(`${toolName} failed: ${message}`);
    state.fallback_paths_taken.push(`${toolName}_threw_exception`);
    return null;
  }
}

function isDuplicateTicket(issueType: string | null, subject: string, tickets: Ticket[]): boolean {
  const normalizedSubject = subject.toLowerCase().trim();

  return tickets.some((ticket) => {
    if (ticket.status !== "Open") return false;

    const existing = ticket.subject.toLowerCase();

    if (existing.includes(normalizedSubject) || normalizedSubject.includes(existing)) {
      return true;
    }

    if (issueType === "vpn" && existing.includes("vpn")) return true;
    if (issueType === "outlook" && existing.includes("outlook")) return true;
    if (issueType === "password" && existing.includes("password")) return true;
    if (issueType === "wifi" && existing.includes("wi-fi")) return true;
    if (issueType === "wifi" && existing.includes("wifi")) return true;
    if (issueType === "software" && existing.includes("software")) return true;
    if (issueType === "hardware" && existing.includes("laptop")) return true;

    return false;
  });
}

const classifyIntentNode = async (state: AgentState): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const prompt = `
You are classifying an employee IT help desk request into a structured object.

Return JSON only.

Rules:
- outOfScope=true only if the request is clearly not about IT support.
- needsKnowledge=true when handbook guidance, troubleshooting, policy, SLA, escalation, or IT process info is needed.
- needsTicketLookup=true when the user asks about open/existing tickets OR when a new ticket may need duplicate prevention.
- needsTicketCreation=true when the user explicitly asks to create/open/raise/log a ticket OR says to create one if none exists.
- needsSoftwareCheck=true when the user asks about software access, license, entitlement, approval, or install eligibility.
- issueType must be one of: vpn, outlook, wifi, password, software, hardware, general.
- requestedOutcome must represent the user's actual goal.
- conditionalAction should be "check_ticket_else_create" when the user says to check whether a ticket exists and create one only if it does not.
- conditionalAction should be "check_entitlement_then_advise" when entitlement must be checked before guidance is given.
- ticketSubject should be concise and support-desk friendly.
- ticketDescription should preserve the actual issue.
- Prefer Medium priority unless the user explicitly says High or Low.
- If the user asks to create a ticket but does not provide enough detail, put that in missingInformation and userFacingClarification.

Examples:
- "Check if I already have a VPN ticket, otherwise create one" => requestedOutcome=lookup_then_create_if_needed
- "Do I have any open Outlook ticket?" => requestedOutcome=lookup_ticket
- "Create a ticket for Wi-Fi drops" => requestedOutcome=create_ticket
- "Can I get Adobe access?" => requestedOutcome=check_entitlement

User message:
${state.message}
`;

  const structured = llm.withStructuredOutput(intentSchema);
  const result = (await structured.invoke(prompt)) as IntentClassification;

  const perStep = {
    ...state.per_step_latency_ms,
    classify_intent: Date.now() - started,
  };

  logEvent({
    event: "intent_determined",
    employeeId: state.employeeId,
    query: state.message,
    intent: result,
    latency_ms: perStep.classify_intent,
  });

  return {
    intent_classification: result,
    nodes_visited: [...state.nodes_visited, "classify_intent"],
    activity: [...state.activity, "Understanding your request..."],
    per_step_latency_ms: perStep,
  };
};

const retrieveRagContextNode = async (state: AgentState): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const nextNodes = [...state.nodes_visited, "retrieve_rag_context"];
  const nextPerStep = { ...state.per_step_latency_ms };
  const nextErrors = [...state.errors];
  const nextFallbacks = [...state.fallback_paths_taken];
  const nextActivity = [...state.activity];
  let nextRagContext = [...state.rag_context];
  let nextRagCalls = [...state.rag_calls];
  let nextTools = [...state.tools_invoked];

  if (!state.intent_classification?.needsKnowledge) {
    nextPerStep.retrieve_rag_context = 0;
    return {
      nodes_visited: nextNodes,
      per_step_latency_ms: nextPerStep,
    };
  }

  nextActivity.push("Searching IT Handbook...");

  const mutableState: AgentState = {
    ...state,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
  };

  const ragData = await invokeToolWithTrace<{
    results: Array<{
      chunk: string;
      source: string;
      similarity: number | null;
      raw_distance?: number | null;
    }>;
    debug?: unknown;
  }>(mutableState, "rag_query", () =>
    queryKnowledgeBaseTool.invoke({
      query: state.message,
      topK: 3,
      includeDebug: true,
    })
  );

  nextTools = mutableState.tools_invoked;

  if (ragData?.results) {
    nextRagContext = ragData.results.map((item) => ({
      chunk: String(item?.chunk ?? ""),
      source: String(item?.source ?? "unknown"),
      similarity: typeof item?.similarity === "number" ? item.similarity : null,
    }));

    nextRagCalls = [
      ...nextRagCalls,
      {
        query_sent_to_python_service: state.message,
        chunks_returned: nextRagContext.length,
        scores: nextRagContext.map((item) => item.similarity),
        debug: ragData.debug ?? null,
      },
    ];

    if (nextRagContext.length === 0) {
      nextErrors.push(
        "No strong handbook result was found, so the system should avoid inventing policy details."
      );
      nextFallbacks.push("no_rag_results");
    }
  } else {
    nextErrors.push("The Python RAG service is unavailable or returned no usable response.");
    nextFallbacks.push("python_service_unavailable");
  }

  nextPerStep.retrieve_rag_context = Date.now() - started;

  return {
    nodes_visited: nextNodes,
    activity: nextActivity,
    rag_context: nextRagContext,
    rag_calls: nextRagCalls,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
    per_step_latency_ms: nextPerStep,
  };
};

const lookupExistingTicketsNode = async (state: AgentState): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const nextNodes = [...state.nodes_visited, "lookup_existing_tickets"];
  const nextPerStep = { ...state.per_step_latency_ms };
  const nextActivity = [...state.activity];
  const nextErrors = [...state.errors];
  const nextFallbacks = [...state.fallback_paths_taken];
  let nextTools = [...state.tools_invoked];
  let nextTickets = [...state.existing_tickets];

  const intent = state.intent_classification;

  if (!intent?.needsTicketLookup) {
    nextPerStep.lookup_existing_tickets = 0;
    return {
      nodes_visited: nextNodes,
      per_step_latency_ms: nextPerStep,
    };
  }

  nextActivity.push("Looking up your tickets...");

  const mutableState: AgentState = {
    ...state,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
  };

  const ticketData = await invokeToolWithTrace<{ tickets: Ticket[] }>(
    mutableState,
    "getEmployeeTickets",
    () =>
      getEmployeeTicketsTool.invoke({
        employeeId: state.employeeId,
      })
  );

  nextTools = mutableState.tools_invoked;

  if (ticketData?.tickets) {
    nextTickets = ticketData.tickets;
  }

  nextPerStep.lookup_existing_tickets = Date.now() - started;

  return {
    nodes_visited: nextNodes,
    activity: nextActivity,
    existing_tickets: nextTickets,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
    per_step_latency_ms: nextPerStep,
  };
};

const checkSoftwareEntitlementNode = async (
  state: AgentState
): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const nextNodes = [...state.nodes_visited, "check_software_entitlement"];
  const nextPerStep = { ...state.per_step_latency_ms };
  const nextActivity = [...state.activity];
  const nextErrors = [...state.errors];
  const nextFallbacks = [...state.fallback_paths_taken];
  let nextTools = [...state.tools_invoked];
  let nextSoftwareCheck = state.software_check_result;

  const intent = state.intent_classification;
  const softwareName = intent?.softwareName;

  if (!intent?.needsSoftwareCheck || !softwareName) {
    nextPerStep.check_software_entitlement = 0;
    return {
      nodes_visited: nextNodes,
      per_step_latency_ms: nextPerStep,
    };
  }

  nextActivity.push("Checking software entitlement...");

  const mutableState: AgentState = {
    ...state,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
  };

  const entitlementData = await invokeToolWithTrace<SoftwareCheckResult>(
    mutableState,
    "checkSoftwareEntitlement",
    () =>
      checkSoftwareEntitlementTool.invoke({
        employeeId: state.employeeId,
        softwareName,
      })
  );

  nextTools = mutableState.tools_invoked;

  if (entitlementData) {
    nextSoftwareCheck = entitlementData;
  }

  nextPerStep.check_software_entitlement = Date.now() - started;

  return {
    nodes_visited: nextNodes,
    activity: nextActivity,
    software_check_result: nextSoftwareCheck,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
    per_step_latency_ms: nextPerStep,
  };
};

const createTicketIfAllowedNode = async (state: AgentState): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const nextNodes = [...state.nodes_visited, "create_ticket_if_allowed"];
  const nextPerStep = { ...state.per_step_latency_ms };
  const nextErrors = [...state.errors];
  const nextFallbacks = [...state.fallback_paths_taken];
  const nextActivity = [...state.activity];
  let nextTools = [...state.tools_invoked];
  let nextCreatedTicket = state.created_ticket;

  const intent = state.intent_classification;

  if (!intent?.needsTicketCreation) {
    nextPerStep.create_ticket_if_allowed = 0;
    return {
      nodes_visited: nextNodes,
      per_step_latency_ms: nextPerStep,
    };
  }

  if (intent.missingInformation.length > 0) {
    nextErrors.push(`Missing information: ${intent.missingInformation.join(", ")}`);
    nextFallbacks.push("ticket_creation_blocked_missing_info");
    nextPerStep.create_ticket_if_allowed = Date.now() - started;

    return {
      nodes_visited: nextNodes,
      errors: nextErrors,
      fallback_paths_taken: nextFallbacks,
      per_step_latency_ms: nextPerStep,
    };
  }

  const subject = (intent.ticketSubject ?? "").trim();
  const description = (intent.ticketDescription ?? state.message).trim();

  if (!subject || !description) {
    nextErrors.push(
      "Ticket creation requires both a subject and description, but at least one was missing."
    );
    nextFallbacks.push("ticket_creation_blocked_empty_fields");
    nextPerStep.create_ticket_if_allowed = Date.now() - started;

    return {
      nodes_visited: nextNodes,
      errors: nextErrors,
      fallback_paths_taken: nextFallbacks,
      per_step_latency_ms: nextPerStep,
    };
  }

  if (
    (intent.requestedOutcome === "lookup_then_create_if_needed" ||
      intent.conditionalAction === "check_ticket_else_create") &&
    isDuplicateTicket(intent.issueType, subject, state.existing_tickets)
  ) {
    nextErrors.push("A similar open ticket already exists, so no duplicate ticket was created.");
    nextFallbacks.push("duplicate_open_ticket_found");
    nextPerStep.create_ticket_if_allowed = Date.now() - started;

    return {
      nodes_visited: nextNodes,
      errors: nextErrors,
      fallback_paths_taken: nextFallbacks,
      per_step_latency_ms: nextPerStep,
    };
  }

  if (
    intent.requestedOutcome === "create_ticket" &&
    isDuplicateTicket(intent.issueType, subject, state.existing_tickets)
  ) {
    nextErrors.push("A similar open ticket already exists, so no duplicate ticket was created.");
    nextFallbacks.push("duplicate_open_ticket_found");
    nextPerStep.create_ticket_if_allowed = Date.now() - started;

    return {
      nodes_visited: nextNodes,
      errors: nextErrors,
      fallback_paths_taken: nextFallbacks,
      per_step_latency_ms: nextPerStep,
    };
  }

  nextActivity.push("Creating support ticket...");

  const mutableState: AgentState = {
    ...state,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
  };

  const ticketData = await invokeToolWithTrace<CreatedTicketResult>(
    mutableState,
    "createSupportTicket",
    () =>
      createSupportTicketTool.invoke({
        employeeId: state.employeeId,
        subject,
        description,
        priority: intent.ticketPriority,
      })
  );

  nextTools = mutableState.tools_invoked;

  if (ticketData) {
    nextCreatedTicket = ticketData;
  }

  nextPerStep.create_ticket_if_allowed = Date.now() - started;

  return {
    nodes_visited: nextNodes,
    activity: nextActivity,
    created_ticket: nextCreatedTicket,
    tools_invoked: nextTools,
    errors: nextErrors,
    fallback_paths_taken: nextFallbacks,
    per_step_latency_ms: nextPerStep,
  };
};

const generateFinalAnswerNode = async (state: AgentState): Promise<Partial<AgentState>> => {
  const started = Date.now();

  const nextNodes = [...state.nodes_visited, "generate_final_answer"];
  const nextPerStep = { ...state.per_step_latency_ms };

  const intent = state.intent_classification;

  if (!intent) {
    nextPerStep.generate_final_answer = Date.now() - started;
    return {
      nodes_visited: nextNodes,
      answer: "I could not classify the request safely.",
      errors: [...state.errors, "Intent classification failed."],
      per_step_latency_ms: nextPerStep,
    };
  }

  if (intent.outOfScope) {
    nextPerStep.generate_final_answer = Date.now() - started;
    return {
      nodes_visited: nextNodes,
      answer:
        "I can help with IT-related topics like VPN, password resets, software access, troubleshooting, tickets, and handbook policies. Please ask an IT support question.",
      fallback_paths_taken: [...state.fallback_paths_taken, "out_of_scope_redirect"],
      per_step_latency_ms: nextPerStep,
    };
  }

  if (intent.needsTicketCreation && intent.missingInformation.length > 0) {
    nextPerStep.generate_final_answer = Date.now() - started;
    return {
      nodes_visited: nextNodes,
      answer:
        intent.userFacingClarification ??
        `I can create the ticket, but I still need: ${intent.missingInformation.join(", ")}.`,
      per_step_latency_ms: nextPerStep,
    };
  }

  const handbookContext =
    state.rag_context.length > 0
      ? state.rag_context
          .map(
            (item, index) =>
              `[RAG ${index + 1} | similarity=${item.similarity ?? "n/a"}] ${item.chunk}`
          )
          .join("\n\n")
      : "No strong handbook context available.";

  const ticketContext =
    state.existing_tickets.length > 0
      ? state.existing_tickets
          .map(
            (ticket) =>
              `${ticket.ticketId} | ${ticket.subject} | ${ticket.status} | ${ticket.priority}`
          )
          .join("\n")
      : "No ticket data available.";

  const createdTicketContext = state.created_ticket
    ? JSON.stringify(state.created_ticket, null, 2)
    : "No new ticket created.";

  const softwareContext = state.software_check_result
    ? JSON.stringify(state.software_check_result, null, 2)
    : "No software entitlement check performed.";

  const errorContext =
    state.errors.length > 0 ? state.errors.join("\n") : "No errors or fallback paths.";

  const finalPrompt = `
You are DeskMate, an internal IT help desk assistant.

Write a concise, accurate answer for the employee.

Rules:
- Stay in IT support scope only.
- Use the handbook context only if it exists.
- If no strong handbook result exists, clearly say that instead of inventing policy.
- Mention existing tickets if they were checked.
- Mention whether a new ticket was created or intentionally not created.
- Mention software entitlement results if relevant.
- If a tool failed, say so clearly but calmly.
- Respect the requested outcome when responding.
- Be helpful and specific.
- Do not hallucinate.

User message:
${state.message}

Intent classification:
${JSON.stringify(intent, null, 2)}

Handbook context:
${handbookContext}

Existing tickets:
${ticketContext}

Created ticket:
${createdTicketContext}

Software entitlement:
${softwareContext}

Errors and fallback paths:
${errorContext}
`;

  const response = await llm.invoke(finalPrompt);
  const rawUsage =
    (response as any).usage_metadata ??
    ((response as any).additional_kwargs?.usage ?? null);

  nextPerStep.generate_final_answer = Date.now() - started;

  const tokenUsage =
    rawUsage && typeof rawUsage === "object"
      ? (rawUsage as Record<string, unknown>)
      : null;

  logEvent({
    event: "llm_answer_generated",
    token_usage: tokenUsage,
    latency_ms: nextPerStep.generate_final_answer,
  });

  return {
    nodes_visited: nextNodes,
    final_prompt_sent_to_llm: finalPrompt,
    token_usage: tokenUsage,
    answer:
      typeof response.content === "string"
        ? response.content
        : JSON.stringify(response.content),
    per_step_latency_ms: nextPerStep,
  };
};

const compiledGraph = new StateGraph(AgentStateAnnotation)
  .addNode("classify_intent", classifyIntentNode)
  .addNode("retrieve_rag_context", retrieveRagContextNode)
  .addNode("lookup_existing_tickets", lookupExistingTicketsNode)
  .addNode("check_software_entitlement", checkSoftwareEntitlementNode)
  .addNode("create_ticket_if_allowed", createTicketIfAllowedNode)
  .addNode("generate_final_answer", generateFinalAnswerNode)
  .addEdge(START, "classify_intent")
  .addEdge("classify_intent", "retrieve_rag_context")
  .addEdge("retrieve_rag_context", "lookup_existing_tickets")
  .addEdge("lookup_existing_tickets", "check_software_entitlement")
  .addEdge("check_software_entitlement", "create_ticket_if_allowed")
  .addEdge("create_ticket_if_allowed", "generate_final_answer")
  .addEdge("generate_final_answer", END)
  .compile();

export async function executeDeskMate(
  body: ChatRequestBody
): Promise<{ chat: ChatResponse; debug: DebugResponse }> {
  const started = Date.now();

  logEvent({
    event: "user_query_received",
    employeeId: body.employeeId,
    query: body.message,
  });

  const finalState = (await compiledGraph.invoke(
    createInitialState(body)
  )) as AgentState;

  const totalMs = Date.now() - started;

  const chat: ChatResponse = {
    answer: finalState.answer ?? "I could not generate a final answer.",
    tools_invoked: finalState.tools_invoked,
    rag_context: finalState.rag_context,
    errors: finalState.errors,
    activity: finalState.activity,
  };

  const debug: DebugResponse = {
    raw_user_query: body.message,
    employee_id: body.employeeId,
    intent_classification: finalState.intent_classification,
    rag_calls: finalState.rag_calls,
    tools_invoked: finalState.tools_invoked,
    final_prompt_sent_to_llm: finalState.final_prompt_sent_to_llm,
    token_usage: finalState.token_usage,
    per_step_latency_ms: finalState.per_step_latency_ms,
    total_execution_time_ms: totalMs,
    rag_context: finalState.rag_context,
    answer: finalState.answer ?? "I could not generate a final answer.",
    errors: finalState.errors,
    activity: finalState.activity,
    fallback_paths_taken: finalState.fallback_paths_taken,
    nodes_visited: finalState.nodes_visited,
  };

  return { chat, debug };
}
 