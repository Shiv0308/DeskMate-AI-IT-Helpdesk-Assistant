DeskMate – AI IT Helpdesk Assistant

DeskMate is an AI-powered internal IT support assistant designed to help employees resolve common IT issues quickly and efficiently.

The system combines:

Controlled LLM agents

Retrieval-Augmented Generation (RAG)

Tool-based system integration

to provide accurate answers and automate IT helpdesk workflows.

Unlike traditional chatbots, DeskMate uses a deterministic orchestration pipeline with LangGraph to ensure safe, predictable, and traceable AI behavior in enterprise environments.

Key Capabilities

DeskMate supports several common IT helpdesk operations.

Knowledge Retrieval

DeskMate can retrieve troubleshooting and policy information from the internal IT handbook.

Example:

Why does my VPN disconnect when switching Wi-Fi networks?

The system retrieves relevant documentation before generating the answer.

Ticket Lookup

Users can check their existing support tickets.

Example:

Do I have any open VPN tickets?

DeskMate retrieves the employee’s open tickets from the support system.

Conditional Ticket Creation

DeskMate supports intelligent workflows such as:

Check if I already have a VPN ticket, otherwise create one.

Workflow:

ticket lookup
↓
duplicate detection
↓
create ticket only if needed
Software Entitlement Verification

Employees can verify access to corporate software.

Example:

Do I have access to Adobe Acrobat?

DeskMate checks entitlement policies and returns approval guidance if required.

Transparent Debug Tracing

Every request produces a debug trace showing:

intent classification

tool calls

RAG retrieval steps

agent workflow path

latency metrics

fallback paths

This ensures observability and explainability of AI decisions.

System Architecture

DeskMate uses a microservice-style architecture separating the frontend, agent orchestrator, and retrieval system.

User
 ↓
React Frontend
 ↓
Node.js Orchestrator (LangGraph Agent)
 ↓
Python RAG Service
 ↓
FAISS Vector Store
Frontend

The frontend is a React application that provides:

Chat interface

Agent activity visualization

Debug trace viewer

Response display

The frontend communicates with the backend using REST APIs.

Example request:

POST /api/chat

Payload:

{
  "message": "My VPN keeps disconnecting"
}
Orchestrator (Node.js + LangGraph)

The orchestrator hosts the LangGraph agent workflow responsible for:

Intent classification

Tool orchestration

Ticket validation

Final answer generation

Debug trace generation

The orchestrator executes the agent once per request and stores the debug trace for later inspection.

RAG Service (Python + FastAPI)

The RAG service provides semantic search over the IT handbook.

Responsibilities include:

document ingestion

document chunking

embedding generation

FAISS indexing

semantic retrieval

The orchestrator queries this service whenever the agent needs knowledge from internal documentation.

Architecture Communication Flow
Frontend → Orchestrator

The frontend sends user queries to the orchestrator.

Example:

POST /api/chat

The orchestrator processes the request using the LangGraph agent pipeline.

Orchestrator → RAG Service

When the agent requires handbook knowledge, it queries the RAG service.

Example request:

POST http://localhost:8000/rag/query

Payload:

{
  "query": "VPN disconnects when switching Wi-Fi"
}

The RAG service performs semantic retrieval and returns relevant handbook chunks.

RAG Service → FAISS

The RAG service performs vector similarity search using FAISS.

This enables fast retrieval of the most relevant documentation sections.

Orchestrator → Tools

The orchestrator interacts with internal systems through structured tools.

Tools include:

Tool	Purpose
queryKnowledgeBase	Retrieve handbook knowledge from RAG
getEmployeeTickets	Fetch employee support tickets
createSupportTicket	Create a new IT ticket
checkSoftwareEntitlement	Verify software access
Agent Workflow

DeskMate uses a controlled agent pipeline implemented with LangGraph.

User Query
   ↓
Intent Classification
   ↓
Retrieve Handbook Context (RAG)
   ↓
Lookup Existing Tickets
   ↓
Check Software Entitlement
   ↓
Create Ticket If Allowed
   ↓
Generate Final Response

The LLM determines user intent, while the workflow ensures safe execution.

This prevents:

unnecessary tool calls

duplicate ticket creation

unpredictable agent loops

Retrieval-Augmented Generation (RAG)

DeskMate uses Retrieval-Augmented Generation to ground answers in internal IT documentation.

Document Ingestion Pipeline

When the ingestion endpoint is called:

POST /rag/ingest

The following pipeline executes:

Load IT handbook

IT_Handbook.txt

Document chunking

The handbook is split into smaller sections (typically 500–800 tokens).

Embedding generation

Each chunk is converted into a vector using Google Gemini Embeddings.

FAISS indexing

The embeddings are stored in a FAISS vector database for efficient similarity search.

Query Retrieval Flow

When a user asks a question:

Why does my VPN disconnect when switching Wi-Fi?

The following occurs:

User query
↓
Query embedding generation
↓
Vector similarity search
↓
Top document chunks retrieved
↓
Context injected into LLM prompt
↓
Final answer generated
Benefits of RAG

RAG ensures responses are:

grounded in internal documentation

resistant to hallucination

consistent with company policies

Debug and Observability

DeskMate exposes a detailed debug trace for every request.

The debug trace includes:

intent classification

RAG retrieval calls

tools invoked

nodes visited

fallback paths taken

per-step latency

final LLM prompt

Example debug fields:

intent_classification
rag_calls
tools_invoked
nodes_visited
fallback_paths_taken
per_step_latency_ms
Request Execution Model

To avoid duplicate execution, the system runs the agent only once per request.

Workflow:

POST /api/chat
↓
Agent executes once
↓
requestId generated
↓
Debug trace stored in memory
↓
GET /api/debug/{requestId}

This ensures the debug trace corresponds exactly to the executed request.

Failure Handling and Edge Cases

DeskMate includes safeguards to ensure reliable behavior.

Duplicate Ticket Prevention

Before creating a ticket, the system checks for existing tickets.

Workflow:

ticket lookup
↓
duplicate detection
↓
create ticket only if necessary
RAG Service Failure

If the RAG service becomes unavailable:

the orchestrator logs the failure

the agent generates a fallback response

the debug trace records the failure path

Weak Retrieval Results

If document similarity scores are low:

the system returns a general answer

the debug trace logs low-confidence retrieval

Tool Execution Failure

If a tool fails (for example, ticket system unavailable), the agent returns a fallback response.

Example:

"I'm unable to access the ticket system right now. Please try again later."
Out-of-Scope Queries

If the user asks something unrelated to IT support, the agent responds politely and redirects the user.

Technology Stack
Agent & LLM

LangGraph

LangChain

Google Gemini

Backend

Node.js

Express

TypeScript

Retrieval System

Python

FastAPI

FAISS

Gemini Embeddings

Frontend

React

Vite

TypeScript

Environment Variables

Create environment files before running the system.

Orchestrator (.env)
PORT=3001
RAG_BASE_URL=http://localhost:8000
GEMINI_API_KEY=your_gemini_api_key
RAG Service (.env)
GEMINI_API_KEY=your_gemini_api_key
FAISS_INDEX_PATH=./vector_store
Running the Project
1. Start the RAG Service
cd rag-service

pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000

The RAG service runs at:

http://localhost:8000
2. Generate Handbook Embeddings

Run the ingestion endpoint:

PowerShell:

Invoke-RestMethod -Method POST http://localhost:8000/rag/ingest

This step:

reads the handbook

splits documents into chunks

generates embeddings

stores them in FAISS

3. Start the Orchestrator
cd orchestrator

npm install

npm run dev

Backend runs at:

http://localhost:3001
4. Start the Frontend
cd frontend

npm install

npm run dev

Open the application at:

http://localhost:3000
Example Queries

You can test the system using queries such as:

My VPN disconnects when switching networks.
Check if I already have a VPN ticket.
Check if I have a VPN ticket, otherwise create one.
Do I have access to Adobe Acrobat?
How do I reset my corporate password?
Design Goals

DeskMate was designed with the following principles:

Deterministic Agent Behavior

LangGraph ensures predictable workflow execution.

Controlled Tool Execution

Tools are executed only when required, preventing unnecessary system actions.

Transparent Reasoning

Debug traces expose agent reasoning and decision paths.

Robust Error Handling

The system gracefully handles tool failures, missing data, and service outages.

Scalable Architecture

The microservice architecture allows independent scaling of:

frontend

orchestrator

RAG service

Future Improvements

Potential improvements include:

integration with real enterprise ticketing systems

persistent ticket storage

authentication and role-based access

containerization with Docker

deployment using Kubernetes

monitoring with Prometheus and Grafana