DeskMate – AI IT Helpdesk Assistant

DeskMate is an AI-powered internal IT support assistant designed to help employees resolve common IT issues quickly.
It combines a controlled LLM agent, Retrieval-Augmented Generation (RAG), and tool-based system integration to provide accurate answers and automate helpdesk tasks.

The system can:

Retrieve information from an internal IT handbook
Check existing support tickets
Prevent duplicate tickets
Create new support tickets
Verify software entitlement

Provide transparent debug traces of agent reasoning

The system uses a LangGraph-based agent orchestration pipeline and separates reasoning from execution for safety and reliability.

System Architecture

The system consists of three main components:

Frontend (React)
       ↓
Orchestrator (Node.js + LangGraph)
       ↓
RAG Service (Python + FastAPI)
       ↓
FAISS Vector Store
Frontend

A React application providing:

Chat interface

Agent activity display

Debug trace visualization

Orchestrator

The Node.js orchestrator hosts the LangGraph workflow responsible for:

Intent classification

Tool orchestration

Ticket validation

Final answer generation

Debug trace generation

RAG Service

The Python service provides semantic search over the IT handbook.

Responsibilities:

Document ingestion

Chunking

Embedding generation

FAISS vector storage

Semantic retrieval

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

The LLM determines what the user wants, while the workflow enforces safe execution order.

This prevents:

unnecessary tool calls

duplicate ticket creation

unpredictable agent loops

Supported Capabilities

DeskMate supports the following IT helpdesk operations:

Knowledge Retrieval

Retrieve troubleshooting or policy information from the IT handbook.

Example:

"Why does my VPN disconnect when switching Wi-Fi networks?"

The system retrieves relevant handbook context before generating the answer.

Ticket Lookup

Users can check existing support tickets.

Example:

"Do I have any open VPN tickets?"

The system retrieves the employee’s open tickets.

Conditional Ticket Creation

DeskMate supports conditional workflows such as:

"Check if I already have a VPN ticket, otherwise create one."

Workflow:

ticket lookup
→ duplicate detection
→ create ticket only if needed
Software Entitlement Checks

Users can verify whether they are entitled to specific software.

Example:

"Do I have access to Adobe Acrobat?"

The system checks entitlement rules and returns approval guidance if required.

Retrieval-Augmented Generation

The system uses RAG to answer handbook questions.

Document Ingestion
IT_Handbook.txt
↓
Document chunking
↓
Embedding generation
↓
FAISS indexing
Query Flow
User question
↓
Query embedding
↓
Vector similarity search
↓
Top handbook chunks returned
↓
Answer generated with context
Tools Used by the Agent

The agent interacts with system capabilities through structured tools.

Tool  Purpose
queryKnowledgeBase  Retrieve handbook knowledge from RAG service
getEmployeeTickets  Fetch employee support tickets
createSupportTicket  Create a new IT ticket
checkSoftwareEntitlement  Verify software access

All tools return structured responses including latency and error information.

Debug and Observability

DeskMate exposes a detailed debug trace for every request.

The debug trace includes:

intent classification

RAG retrieval calls

tool invocations

agent workflow path

latency metrics

fallback paths

final LLM prompt

Example debug fields:

intent_classification
rag_calls
tools_invoked
nodes_visited
fallback_paths_taken
per_step_latency_ms
Request Execution Model

To avoid duplicate execution, the system runs the agent once per request.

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

Edge Cases Handled

The system handles multiple failure scenarios:

duplicate ticket prevention

missing ticket information

RAG service unavailable

weak retrieval results

tool execution failure

out-of-scope queries

Fallback paths are logged in the debug trace.

Technology Stack
Agent & LLM

LangGraph

LangChain

Google Gemini

Backend

Node.js

Express

TypeScript

Retrieval

Python

FastAPI

FAISS

Gemini Embeddings

Frontend

React

Vite

TypeScript

Running the Project
1. Start the RAG Service
cd rag-service
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
2. Generate Handbook Embeddings

PowerShell:

Invoke-RestMethod -Method POST http://localhost:8000/rag/ingest

This step:

reads the handbook

splits it into chunks

generates embeddings

stores them in FAISS

3. Start the Orchestrator
cd orchestrator
npm install
npm run dev

Backend runs on:

http://localhost:3001
4. Start the Frontend
cd frontend
npm install
npm run dev

Frontend runs on:

http://localhost:5173
Example Queries

You can test the system using queries such as:

"My VPN disconnects when switching networks."

"Check if I already have a VPN ticket."

"Check if I have a VPN ticket, otherwise create one."

"Do I have access to Adobe Acrobat?"

"How do I reset my corporate password?"
Design Goals

DeskMate was designed to prioritize:

deterministic agent behavior

controlled tool execution

transparent reasoning

robust error handling

scalable architecture

This approach balances LLM reasoning capabilities with predictable system behavior, which is critical for enterprise IT environments.