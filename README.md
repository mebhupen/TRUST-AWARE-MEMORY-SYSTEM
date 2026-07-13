# 🧠 Trust-Aware Memory Intelligence System

## Overview

The Trust-Aware Memory Intelligence System is a multi-agent AI architecture designed to manage information in a way that resembles human memory reasoning.

Traditional memory systems simply store information. They do not evaluate trust, handle contradictions, explain why a fact is believed, or decide when information should be forgotten.

This project introduces a trust-aware memory layer that continuously evaluates incoming claims, tracks provenance, resolves conflicting information, and maintains explainable long-term memory.

The system is implemented using LangGraph, LangChain, Google Gemini, and Streamlit.

---

# Problem Statement

Modern AI systems suffer from several memory-related limitations:

* No trust evaluation
* No contradiction management
* No provenance tracking
* No explainability
* No memory evolution
* No forgetting mechanism

For example:

Claim 1:
Startup A raised $5M in 2021

Later:

Claim 2:
Startup A raised $8M in 2021

Most systems either overwrite information or store both versions without reasoning.

Our system instead asks:

* Which source is more trustworthy?
* Should memory be revised?
* Should evidence be merged?
* Should confidence be downgraded?
* Can we explain the final decision?

---

# Proposed Solution

We developed a Trust-Aware Memory Intelligence System that processes every claim through a multi-agent pipeline.

The pipeline:

User Claim
↓
Claim Extraction Agent
↓
Trust Verification Agent
↓
Contradiction Detection Agent
↓
Memory Curator Agent
↓
Persistent Memory Store
↓
Explainability Layer

Each agent performs a specialized task before information is committed to memory.

---

# System Architecture

## Agent 1: Claim Extraction Agent

Purpose:

Convert unstructured natural language into structured memory.

Input:

"Startup A raised five million dollars in 2021"

Output:

Entity: Startup A

Attribute: Funding

Value: $5M in 2021

Responsibilities:

* Entity identification
* Attribute extraction
* Value normalization
* Claim structuring

Implementation:

* Rule-based extraction
* Optional Gemini-powered extraction

---

## Agent 2: Trust Verification Agent

Purpose:

Evaluate trustworthiness before memory storage.

Factors considered:

* Source credibility
* Claim quality
* Plausibility
* Adversarial indicators

Source Trust Table:

Official Record → 95%

SEC Filing → 95%

Bloomberg → 88%

News → 75%

Blog → 55%

Twitter/X → 45%

Anonymous → 30%

Adversarial → 10%

The system can optionally use Gemini to estimate an additional trust score.

Responsibilities:

* Trust scoring
* Risk assessment
* Adversarial detection
* Confidence initialization

---

## Agent 3: Contradiction Detection Agent

Purpose:

Compare incoming claims against existing memory.

Possible outcomes:

### No Conflict

New information accepted.

### Duplicate Evidence

Same fact received from another source.

Result:

MERGED

Confidence increases due to corroboration.

### Higher-Credibility Conflict

New evidence is more trustworthy.

Result:

REVISED

Memory is updated.

### Lower-Credibility Conflict

Existing memory remains dominant.

Result:

DOWNGRADED

New claim stored with reduced confidence.

### Equal Confidence Conflict

Both claims lose confidence until additional evidence appears.

---

## Agent 4: Memory Curator Agent

Purpose:

Final decision maker.

Possible decisions:

### ACCEPTED

New trusted fact added.

### MERGED

Evidence from multiple sources combined.

### REVISED

Existing memory updated.

### DOWNGRADED

Lower-confidence alternative retained.

### REJECTED

Adversarial claim blocked.

### FORGOTTEN

Memory manually removed or automatically evicted.

Responsibilities:

* Memory evolution
* Confidence management
* Provenance recording
* Forgetting policies

---

# Memory Lifecycle

A memory can evolve through multiple states:

ACCEPTED
↓
MERGED
↓
REVISED
↓
DOWNGRADED
↓
FORGOTTEN

Unlike traditional systems, memories are not static.

Every change is tracked.

---

# Provenance Tracking

Every memory stores:

* Original source
* Timestamp
* Confidence score
* Agent decision
* Reason for decision
* Historical revisions

This allows complete traceability.

Example:

Startup A Funding

ACCEPTED

MERGED

REVISED

DOWNGRADED

FORGOTTEN

All transitions remain visible through the provenance history.

---

# Explainability Layer

One of the key innovations of this project is explainability.

The system can answer:

"Why do I believe this?"

For every memory, users can inspect:

* Source
* Confidence
* Revision history
* Decision chain
* Provenance trail

This makes the system transparent and auditable.

---

# Knowledge Graph Visualization

The application automatically generates a provenance graph.

Relationships:

Entity
↓
Attribute
↓
Fact

Benefits:

* Visual memory exploration
* Trust relationship analysis
* Provenance tracing

---

# LangGraph Usage

LangGraph is used to orchestrate the complete agent workflow.

Workflow:

START
↓
Extraction
↓
Verification
↓
Contradiction Detection
↓
Memory Curator
↓
END

Advantages:

* Modular architecture
* Agent separation
* Scalable workflows
* Easy extensibility

---

# LangChain Usage

LangChain is used as the orchestration layer between Gemini and the application.

Capabilities:

* Gemini integration
* Prompt management
* Agent communication
* AI extraction
* AI verification

---

# Gemini Integration

Model Used:

Gemini 2.5 Flash

Gemini powers:

1. AI Claim Extraction

Extracts structured information from natural language.

2. AI Trust Verification

Generates confidence estimates and risk analysis.

The system can operate with or without Gemini.

---

# Key Innovations

This project introduces several novel capabilities:

1. Trust-Aware Memory

Memories have confidence scores.

2. Contradiction Resolution

Conflicting information is automatically managed.

3. Evidence Merging

Multiple sources strengthen memory.

4. Explainability

Every decision can be justified.

5. Provenance Tracking

Complete historical traceability.

6. Adaptive Forgetting

Low-value memories can be removed.

7. Knowledge Graph Generation

Visual representation of memory relationships.

---

# Technology Stack

Backend:

* Python

AI Frameworks:

* LangGraph
* LangChain

LLM:

* Google Gemini 2.5 Flash

Frontend:

* Streamlit

Visualization:

* Streamlit-Agraph

Storage:

* JSON Memory Store

---

# Installation

1. Clone Repository

git clone <repository-url>

2. Install Dependencies

pip install -r requirements.txt

3. Configure API Key

Create .env

GOOGLE_API_KEY=YOUR_API_KEY

4. Run

streamlit run app.py

---

# Demo Scenarios

Scenario 1

Claim:
Startup A raised $5M in 2021

Source:
Official Record

Output:
ACCEPTED

---

Scenario 2

Same claim from Bloomberg

Output:
MERGED

---

Scenario 3

Higher-credibility conflicting claim

Output:
REVISED

---

Scenario 4

Lower-credibility conflicting claim

Output:
DOWNGRADED

---

Scenario 5

User clicks Forget

Output:
FORGOTTEN

---

# Future Enhancements

* PostgreSQL Backend
* Vector Databases
* Neo4j Knowledge Graph
* Autonomous Memory Pruning
* Web Evidence Retrieval
* Multi-Agent Collaboration
* Enterprise Knowledge Management

---

# Conclusion

The Trust-Aware Memory Intelligence System demonstrates how AI memory can evolve beyond simple storage.

By combining LangGraph, LangChain, Gemini, provenance tracking, contradiction handling, explainability, and adaptive memory evolution, the system creates a trustworthy and transparent memory layer suitable for next-generation AI applications.
