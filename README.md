# AI Recruitment & Candidate Matching Agent (LangGraph + Hybrid RAG)

An interactive, multi-round candidate screening and matching agent built with **LangGraph**, **Cohere (`command-a-03-2025`)**, **Milestone 1 File System Tools**, and **Milestone 2 Permission-Aware Hybrid RAG (ChromaDB + BM25 via RRF)**.

It parses Job Descriptions, extracts must-have vs. nice-to-have criteria, performs multi-round candidate screening (Round 1 initial retrieval + Round 2 deep evaluation with Hire/No-Hire verdicts), supports iterative requirement refinement mid-conversation, and explains ranking decisions transparently.

---

## Table of Contents

- [State Machine Diagram](#state-machine-diagram)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Application](#running-the-application)
- [Testing & Verification](#testing--verification)

---

## State Machine Diagram

```mermaid
flowchart TD
    START([START]) --> ParseJD["parse_jd<br/>Detect intent and JD"]
    ParseJD --> Route{route_after_parse}

    Route -->|screen_jd / refine| ExtractReq["extract_requirements<br/>Must-have vs Nice-to-have"]
    ExtractReq --> SearchResumes["search_resumes<br/>Round 1: Hybrid RAG Top 10"]
    SearchResumes --> RankCandidates["rank_candidates<br/>Round 2: Deep Analysis and Diff"]
    RankCandidates --> GenReport["generate_report<br/>Match Report + Save to outputs/"]
    GenReport --> END_LOOP([END / Await Human Feedback])

    Route -->|compare / explain / interview_qs| SpecialIntent["handle_special_intent<br/>Compare / Explain / Questions"]
    SpecialIntent --> END_LOOP

    END_LOOP -.->|Next user turn via MemorySaver| ParseJD
```

---

## Key Features

### Part A: LangGraph Agent Architecture

**Shared Agent State** (`agent/state.py`) tracks:

- Conversation history (`add_messages`)
- Structured job requirements (`must_have`, `nice_to_have`, `min_years_experience`)
- Previous requirement/ranking snapshots for diffing
- Multi-round shortlists and final reports

**Reused Tools**

| Source | Module | Tools |
|---|---|---|
| Milestone 1 | `tools/fs_tools.py` | `read_file`, `list_files`, `write_file`, `search_in_file` across `.pdf`, `.docx`, and `.txt` resumes |
| Milestone 2 | `tools/rag_tool.py` | `rag_search_resumes`, wrapping `HybridRAGPipeline` (ChromaDB dense embeddings + BM25 sparse search fused with Reciprocal Rank Fusion) |

**Matching Tools** (`tools/matching_tools.py`)

- `extract_requirements(jd)` — Parses must-have vs. nice-to-have skills and experience.
- `compare_candidates(candidate_ids, requirements)` — Side-by-side head-to-head comparison table and verdict.
- `generate_interview_questions(candidate_id, requirements)` — Tailored screening questions targeting strengths and gaps.

### Part B: Interactive & Iterative Refinement

- **Natural Language Queries:** Supports open-ended searches, comparisons, ranking explanations, and interview prep in a multi-turn chat interface.
- **Iterative Refinement:** Powered by LangGraph `MemorySaver` checkpointing. Users can adjust requirements mid-conversation (e.g., *"Prioritize TypeScript and 5+ years experience instead"*), triggering a re-rank and an explicit explanation of what changed.

### Part C: Multi-Round Screening & Explainability

- **Round 1 (Initial Screen):** Hybrid RAG retrieves the top 10 relevant candidates from the indexed resume corpus.
- **Round 2 (Deep Analysis):** Full resume text is evaluated against job criteria to generate:
  - Scores (0–100)
  - Matched and missing skills
  - Strengths and gaps
  - Actionable improvement suggestions
  - Final verdicts: `STRONG HIRE` / `HIRE` / `BORDERLINE` / `NO HIRE`
- **Auto-Saved Reports:** Every full screening report is automatically written to `outputs/match_report.md`.

---

## Project Structure

```text
matching-agent/
├── data/
│   └── resumes/                # Candidate resumes (.pdf, .docx, .txt)
├── rag/                        # Milestone 2 core engine (reused)
│   ├── __init__.py
│   ├── schemas.py
│   ├── chunker.py
│   └── rag_pipeline.py
├── tools/
│   ├── __init__.py
│   ├── fs_tools.py             # Milestone 1 file system tools
│   ├── rag_tool.py             # Milestone 2 Hybrid RAG wrapper
│   └── matching_tools.py       # Requirements, comparison & interview tools
├── agent/
│   ├── __init__.py
│   ├── state.py                # LangGraph AgentState schema
│   ├── nodes.py                # Graph nodes (parse, extract, search, rank, report)
│   └── matching_agent.py       # StateGraph wiring + CLI runner
├── outputs/                    # Auto-generated match reports
├── tests/
│   └── test_scenarios.md       # 5+ end-to-end conversation flows
├── app.py                      # Streamlit chat UI (Light & Dark mode compatible)
├── requirements.txt
├── .env                        # COHERE_API_KEY
└── README.md
```

---

## Setup & Installation

**1. Create and activate a virtual environment** (Python 3.12 recommended)

```bash
python3.12 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Configure environment variables**

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_cohere_api_key_here
```

---

## Running the Application

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

1. Enter your resumes folder path in the sidebar (default: `./data/resumes`).
2. Click **Index / Re-index Resumes** to build the ChromaDB + BM25 index.
3. Paste a Job Description or ask natural language queries in the chat box.

### Option 2: CLI Mode

```bash
python3 -m agent.matching_agent
```

---

## Testing & Verification

See [`tests/test_scenarios.md`](tests/test_scenarios.md) for 6 documented end-to-end conversation flows covering:

- Initial screening
- Side-by-side comparison
- Ranking explanations
- Iterative refinement
- Interview question generation
- Edge cases