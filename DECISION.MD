Overview

This document explains the key architectural and design decisions made while building DeskMate, an AI-powered internal IT helpdesk assistant. The goal of these decisions was to create a system that is:

Deterministic and reliable

Easy to debug and observe

Safe when invoking internal tools

Scalable in a real enterprise environment

The design combines LLM reasoning, controlled orchestration, and RAG-based knowledge retrieval.

1. Controlled Agent Workflow Instead of a Fully Autonomous Agent
Decision

Use LangGraph with a structured workflow instead of letting the LLM freely decide tools in a loop.

Reasoning

A fully autonomous tool-calling agent can:

Call tools repeatedly

Skip required steps

Produce unpredictable behavior

Be difficult to debug

For an internal IT helpdesk system, reliability and determinism are more important than maximum autonomy.

Therefore the system uses:

Intent Classification
→ Knowledge Retrieval
→ Ticket Lookup
→ Entitlement Check
→ Ticket Creation
→ Response Generation

The LLM decides intent and required actions, while the workflow enforces safe execution order.

Benefits

Prevents unnecessary tool calls

Avoids infinite tool loops

Makes system behavior predictable

Easier to debug and audit

2. Planner + Controlled Execution Architecture
Decision

Allow the LLM to plan the user's intent, but keep execution logic in code.

The intent classifier produces structured information such as:

requestedOutcome

issueType

conditionalAction

needsKnowledge

needsTicketLookup

needsTicketCreation

Example:

User query:

"Check if I already have a VPN ticket, otherwise create one."

Intent output:

requestedOutcome: lookup_then_create_if_needed
issueType: vpn
needsTicketLookup: true
needsTicketCreation: true
conditionalAction: check_ticket_else_create

The graph then safely executes:

ticket lookup → duplicate check → create ticket if needed
Benefits

Enables conditional workflows

Prevents unsafe tool execution

Produces consistent agent behavior

3. Retrieval-Augmented Generation (RAG) via Separate Python Service
Decision

Implement RAG in a separate Python service instead of inside the orchestrator.

Architecture:

Frontend
   ↓
Node.js Orchestrator
   ↓
Python RAG Service
   ↓
FAISS Vector Store
Reasoning

Separating the RAG layer provides:

Clear separation of responsibilities

Easier scaling of vector search

Ability to swap vector stores later

Language flexibility

The orchestrator only performs reasoning and tool orchestration.

4. FAISS Vector Store for Knowledge Retrieval
Decision

Use FAISS for the vector database.

Reasoning

FAISS was selected because:

Fast similarity search

Lightweight local setup

Suitable for assignment evaluation environments

The handbook ingestion pipeline:

IT_Handbook.txt
↓
Chunking
↓
Embedding generation
↓
FAISS indexing

Query flow:

User query
↓
Embedding
↓
Similarity search
↓
Top handbook chunks returned
5. Dedicated Tool Layer for External Actions
Decision

Encapsulate external operations in LangChain tools.

Tools implemented:

queryKnowledgeBase

getEmployeeTickets

createSupportTicket

checkSoftwareEntitlement

Each tool returns a standardized result structure.

Example:

{
  ok: true,
  data: {...},
  latency_ms: 125
}
Benefits

Consistent tool interfaces

Easier debugging

Structured logging

Clear separation of system capabilities

6. Structured Debug Trace for Observability
Decision

Provide a detailed debug trace including:

Intent classification

RAG retrieval calls

Tool invocations

Final prompt sent to the LLM

Token usage

Step latency

Agent decision path

This information is returned through a dedicated debug endpoint.

Example fields:

intent_classification
rag_calls
tools_invoked
nodes_visited
fallback_paths_taken
per_step_latency_ms
Benefits

Transparent reasoning

Easier debugging

Better system observability

Supports assignment evaluation

7. Single Execution Per User Query
Decision

The agent workflow runs once per user request, and the debug trace is stored using a requestId.

Flow:

POST /api/chat
↓
Agent executes once
↓
requestId generated
↓
Debug trace stored in memory
↓
GET /api/debug/:requestId retrieves the trace
Reasoning

Running the agent twice would:

Duplicate tool calls

Increase latency

Produce inconsistent debug traces

Using requestId ensures the debug trace corresponds exactly to the executed request.

8. In-Memory Debug Trace Storage
Decision

Store debug traces temporarily in memory.

Map<requestId, DebugTrace>

Entries expire after several minutes.

Reasoning

For the assignment environment:

No persistent storage is required

Simpler implementation

Lower infrastructure complexity

In production, this could be replaced with:

Redis

Observability platform

Distributed tracing system

9. Duplicate Ticket Prevention
Decision

Before creating a ticket, the system checks existing open tickets.

Example logic:

If issueType matches existing open ticket
→ prevent duplicate creation
Reasoning

Preventing duplicate tickets:

Reduces support workload

Improves system reliability

Reflects real helpdesk workflows

10. Failure Handling Strategy

The system gracefully handles:

RAG service unavailable

No relevant handbook results

Tool execution failures

Missing ticket information

Out-of-scope requests

Fallback paths are recorded in the debug trace.

Example:

fallback_paths_taken:
- python_service_unavailable
- duplicate_open_ticket_found
Summary

The DeskMate architecture prioritizes:

Controlled agent execution

Safe tool orchestration

Transparent reasoning

Robust failure handling

Scalable system design

This approach balances LLM reasoning capabilities with deterministic system behavior, making the system suitable for enterprise IT support environments.
 