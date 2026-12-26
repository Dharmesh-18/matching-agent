# Test Scenarios & Conversation Flows

This document outlines 6 end-to-end conversation flows demonstrating the LangGraph-based Recruitment Matching Agent across initial screening, side-by-side comparison, explainability, iterative refinement, interview preparation, and edge-case handling.

---

## Scenario 1: Initial Multi-Round Screening (Natural Language Query)

**Objective:** Verify that the agent parses a natural language job requirement, extracts must-have vs. nice-to-have skills, retrieves candidates via Hybrid RAG (Round 1), performs deep evaluation (Round 2), and generates a structured report with Hire/No-Hire verdicts.

- **User Query:**
  > `"Find me candidates with React and 3+ years experience"`
- **Graph Path:**
  `START → parse_jd (intent: screen_jd) → extract_requirements → search_resumes → rank_candidates → generate_report → END`
- **Observed / Expected Behavior:**
  - Extracts structured requirements:
    - **Role:** React Developer
    - **Must-Have:** React, JavaScript, HTML/CSS
    - **Nice-to-Have:** Redux, TypeScript, Node.js, RESTful APIs
    - **Min Experience:** 3 years
  - Retrieves top candidate matches from the indexed resume store (`25 chunks` indexed).
  - Ranks and scores candidates (e.g., 8 shortlisted candidates evaluated) with matched/missing skills, strengths, gaps, improvement suggestions, and verdicts (`STRONG HIRE`, `HIRE`, `BORDERLINE`, `NO HIRE`).
  - Persists the full report to `outputs/match_report.md`.

---

## Scenario 2: Side-by-Side Candidate Comparison

**Objective:** Verify that the agent routes comparison queries directly to the `compare_candidates` tool using persisted conversation state.

- **User Query:**
  > `"Compare the top 3 matches side by side"`
- **Graph Path:**
  `START → parse_jd (intent: compare) → handle_special_intent → END`
- **Observed / Expected Behavior:**
  - Generates a head-to-head Markdown comparison table for the top 3 candidates (**Henry Jackson**, **Andrew Green**, **Owen Wright**) with columns for:
    - Experience
    - Must-Have Match
    - Strengths
    - Gaps
    - Fit Score
  - Highlights why Henry Jackson leads (`5+ years`, senior full-stack impact, `9/10` fit) compared to Andrew Green (`3 years`, frontend focus, `7/10` fit) and Owen Wright (`2 years`, junior level, `6/10` fit).

---

## Scenario 3: Explainability — Ranking Justification

**Objective:** Verify that the agent can explain relative rankings strictly using the stored Round 2 evaluation data.

- **User Query:**
  > `"Why did Henry Jackson rank higher than Andrew Green and Owen Wright?"`
- **Graph Path:**
  `START → parse_jd (intent: explain) → handle_special_intent → END`
- **Observed / Expected Behavior:**
  - Provides a structured, evidence-backed breakdown comparing:
    - Overall score and years of experience (`Henry: 95.0 / 5 yrs`, `Andrew: 83.0 / 3 yrs`, `Owen: 31.7 / 0 yrs`).
    - Must-have vs. nice-to-have skill coverage (e.g., Node.js and RESTful APIs).
    - Demonstrated leadership/impact vs. minor gaps (e.g., Redux/TypeScript exposure).
    - Transparent note when a candidate used fallback evaluation due to parsing limitations.

---

## Scenario 4: Iterative Refinement (Mid-Conversation Criteria Change)

**Objective:** Verify that the agent updates job requirements mid-conversation, re-ranks candidates, and explicitly explains what changed in the rankings.

- **User Query:**
  > `"Instead of general React, prioritize TypeScript, Redux, and 4+ years experience. Re-rank the candidates."`
- **Graph Path:**
  `START → parse_jd (intent: refine) → extract_requirements → search_resumes → rank_candidates → generate_report → END`
- **Expected Behavior:**
  - Snapshots `previous_requirements` and `previous_ranking` from `MemorySaver` state.
  - Merges updated priorities (`TypeScript`, `Redux`, `min_years_experience: 4`) into `requirements`.
  - Re-runs Hybrid RAG search and Round 2 deep scoring.
  - Outputs a **Ranking Changes (Iterative Refinement)** section explaining which candidates moved up or down and why.

---

## Scenario 5: Tailored Interview Question Generation

**Objective:** Verify that the agent uses `generate_interview_questions` to produce targeted screening questions based on a candidate's verified strengths and gaps.

- **User Query:**
  > `"Generate interview questions for Henry Jackson"`
- **Graph Path:**
  `START → parse_jd (intent: interview_qs) → handle_special_intent → END`
- **Expected Behavior:**
  - Loads Henry Jackson's full resume via Milestone 1 `fs_tools.read_file`.
  - Produces 5 tailored questions:
    - 2 questions probing claimed React/Full-Stack strengths and past projects.
    - 2 questions probing identified gaps (e.g., Redux state management or TypeScript strictness).
    - 1 role-relevant system design / architecture scenario question.
  - Includes a brief **"What to listen for"** guide under each question.

---

## Scenario 6: Edge Case & Graceful Fallback Handling

**Objective:** Verify that the agent handles empty, vague, or unanswerable follow-ups without crashing.

- **Test Inputs:**
  1. **Follow-up before screening:** Asking `"Compare the top 3 matches"` in a fresh conversation with no prior JD.
  2. **Non-existent candidate:** Asking `"Generate interview questions for UnknownCandidate99"`.
  3. **Rare/no-match skill:** Searching for `"COBOL mainframe developer with 20+ years experience"`.
- **Expected Behavior:**
  - Gracefully returns informative prompts (e.g., *"Please provide at least 2 candidate IDs"* or *"Could not find resume for candidate..."*) instead of throwing unhandled exceptions.
  - If Hybrid RAG returns zero hits, falls back safely to listing files via `fs_tools.list_files`.
  - Handles Cohere API rate limits (`429`) via exponential backoff in `call_llm()`.