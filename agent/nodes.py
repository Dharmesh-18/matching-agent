import json
import re
from pathlib import Path
from typing import Dict, Any, List
from langchain_core.messages import AIMessage

from agent.state import AgentState, CandidateEvaluation
from tools.fs_tools import read_file, write_file, list_files
from tools.rag_tool import rag_search_resumes
from tools.matching_tools import (
    call_llm,
    _extract_json_block,
    extract_requirements,
    compare_candidates,
    generate_interview_questions,
)


def parse_jd_node(state: AgentState) -> Dict[str, Any]:
    """
    Determines the user's intent and extracts/updates the raw JD text.
    """
    user_query = (state.get("user_query") or "").strip()
    lower_q = user_query.lower()

    # Preserve existing JD if user is asking a follow-up
    existing_jd = state.get("raw_jd", "")
    has_existing_ranking = bool(state.get("round2_analysis"))

    if any(k in lower_q for k in ["compare", "side by side", "head to head", "vs"]):
        intent = "compare"
    elif any(k in lower_q for k in ["interview", "question", "ask ", "screening question"]):
        intent = "interview_qs"
    elif any(k in lower_q for k in ["why did", "why is", "rank higher", "ranked above", "explain"]):
        intent = "explain"
    elif has_existing_ranking and any(
        k in lower_q for k in ["instead", "prioritize", "also require", "add ", "remove ", "change ", "adjust ", "now focus", "re-rank", "rerank", "weight"]
    ):
        intent = "refine"
    else:
        intent = "screen_jd"

    raw_jd = user_query if intent == "screen_jd" else (existing_jd or user_query)

    return {
        "intent": intent,
        "raw_jd": raw_jd,
    }


def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
    """
    Extracts structured must-have vs nice-to-have requirements.
    On refinement, merges/updates previous requirements and saves the snapshot for diffing.
    """
    intent = state.get("intent", "screen_jd")
    prev_reqs = state.get("requirements")

    if intent == "refine" and prev_reqs:
        user_query = state.get("user_query", "")
        system_prompt = (
            "You are updating existing job requirements based on recruiter feedback.\n"
            "Return ONLY a valid JSON object with keys: "
            "role_title, must_have (list), nice_to_have (list), min_years_experience (number), domain_keywords (list)."
        )
        user_prompt = (
            f"Current Requirements:\n{json.dumps(prev_reqs, indent=2)}\n\n"
            f"Recruiter Adjustment:\n{user_query}\n\n"
            "Output the updated JSON requirements."
        )
        raw = call_llm(system_prompt, user_prompt)
        try:
            updated = _extract_json_block(raw)
            updated["raw_jd"] = prev_reqs.get("raw_jd", "") + f"\n[Refinement]: {user_query}"
            return {
                "previous_requirements": prev_reqs,
                "requirements": updated,
            }
        except Exception:
            pass

    reqs = extract_requirements(state.get("raw_jd", ""))
    return {
        "previous_requirements": prev_reqs,
        "requirements": reqs,
    }


def search_resumes_node(state: AgentState) -> Dict[str, Any]:
    """
    Round 1 Screening: Uses Milestone 2's Hybrid RAG (ChromaDB + BM25) to retrieve
    up to top 10 candidate matches from the resume corpus.
    """
    reqs = state.get("requirements", {})
    must_have = reqs.get("must_have", [])
    nice_to_have = reqs.get("nice_to_have", [])
    role = reqs.get("role_title", "")

    query_parts = [role] + must_have + nice_to_have
    search_query = " ".join([p for p in query_parts if p]).strip() or state.get("raw_jd", "")

    hits = rag_search_resumes(query=search_query, top_k=10, mode="hybrid")

    # Edge case: If RAG returns empty (e.g., empty index or super-rare terms), fallback to listing files
    resumes_dir = state.get("resumes_dir", "./data/resumes")
    if not hits:
        files = list_files(resumes_dir)
        for f in files[:10]:
            if f.get("status") != "error":
                hits.append({
                    "candidate_id": Path(f["name"]).stem,
                    "best_rrf_score": 0.0,
                    "semantic_score": 0.0,
                    "bm25_score": 0.0,
                    "matched_excerpts": [],
                })

    return {"retrieved_candidates": hits}


def rank_candidates_node(state: AgentState) -> Dict[str, Any]:
    """
    Round 2 & Final Round: Deeply evaluates the top candidates using full resume text,
    assigns scores, strengths, gaps, improvement suggestions, and Hire/No-Hire verdicts.
    Also compares against previous_ranking if this is an iterative refinement.
    """
    reqs = state.get("requirements", {})
    hits = state.get("retrieved_candidates", [])
    resumes_dir = state.get("resumes_dir", "./data/resumes")
    previous_ranking = state.get("round2_analysis") or []

    # Map candidate_id -> filepath using Milestone 1 fs_tools
    all_files = list_files(resumes_dir)
    path_map = {
        Path(f["name"]).stem: f["filepath"]
        for f in all_files
        if f.get("status") != "error"
    }

    evaluated: List[CandidateEvaluation] = []

    for hit in hits[:10]:
        cid = hit["candidate_id"]
        filepath = path_map.get(cid, "")
        if not filepath:
            continue

        file_data = read_file(filepath)
        resume_text = file_data.get("content", "")[:4000]
        if not resume_text.strip():
            continue

        system_prompt = (
            "You are a senior technical recruiter performing Round 2 deep screening.\n"
            "Evaluate the candidate strictly against the job requirements and return ONLY valid JSON with:\n"
            "- name (string)\n"
            "- score (number from 0 to 100)\n"
            "- years_experience (number)\n"
            "- matched_must_have (list of strings)\n"
            "- missing_must_have (list of strings)\n"
            "- matched_nice_to_have (list of strings)\n"
            "- strengths (list of 2-3 concise bullets)\n"
            "- gaps (list of 1-3 concise bullets)\n"
            "- improvement_suggestions (list of 1-2 actionable tips for borderline/missing areas)\n"
            "- recommendation ('STRONG HIRE' | 'HIRE' | 'BORDERLINE' | 'NO HIRE')\n"
            "- reasoning (2-3 sentence explanation of score)"
        )
        user_prompt = (
            f"Job Requirements:\n{json.dumps(reqs, indent=2)}\n\n"
            f"Candidate ID: {cid}\nResume:\n{resume_text}"
        )

        raw = call_llm(system_prompt, user_prompt)
        try:
            parsed = _extract_json_block(raw)
        except Exception:
            parsed = {
                "name": cid.replace("_", " ").title(),
                "score": round(hit.get("best_rrf_score", 0.0) * 1000, 1),
                "years_experience": 0.0,
                "matched_must_have": [],
                "missing_must_have": [],
                "matched_nice_to_have": [],
                "strengths": ["Retrieved by hybrid RAG match"],
                "gaps": ["Automated deep-parse fallback used"],
                "improvement_suggestions": ["Review full resume manually"],
                "recommendation": "BORDERLINE",
                "reasoning": "Fallback evaluation due to JSON parsing error.",
            }

        parsed["candidate_id"] = cid
        parsed["filepath"] = filepath
        parsed["score"] = float(parsed.get("score", 0.0))
        evaluated.append(parsed)

    # Sort descending by score and assign ranks
    evaluated.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    for idx, cand in enumerate(evaluated, start=1):
        cand["rank"] = idx

    # Explain ranking changes if this was a refinement turn
    diff_explanation = ""
    if state.get("intent") == "refine" and previous_ranking:
        old_summary = [
            f"#{c.get('rank')} {c.get('name', c.get('candidate_id'))} ({c.get('score')}/100)"
            for c in previous_ranking
        ]
        new_summary = [
            f"#{c.get('rank')} {c.get('name', c.get('candidate_id'))} ({c.get('score')}/100)"
            for c in evaluated
        ]
        diff_prompt = (
            f"Previous Ranking:\n" + "\n".join(old_summary) + "\n\n"
            f"New Ranking:\n" + "\n".join(new_summary) + "\n\n"
            f"Adjustment made: {state.get('user_query')}\n"
            "Briefly explain what changed in the rankings and why (3-5 bullets)."
        )
        diff_explanation = call_llm(
            "You are a transparent recruitment assistant explaining re-ranking changes.",
            diff_prompt,
        )

    return {
        "previous_ranking": previous_ranking if previous_ranking else None,
        "round1_shortlist": evaluated[:10],
        "round2_analysis": evaluated,
        "ranking_diff_explanation": diff_explanation,
    }


def generate_report_node(state: AgentState) -> Dict[str, Any]:
    """
    Compiles the final structured Markdown report with rankings, strengths, gaps,
    improvement suggestions, and Hire/No-Hire recommendations. Saves it to outputs/.
    """
    reqs = state.get("requirements", {})
    candidates = state.get("round2_analysis", [])
    diff_explanation = state.get("ranking_diff_explanation", "")

    lines = [
        f"# Candidate Matching Report: {reqs.get('role_title', 'Role')}",
        "",
        "## Job Requirements",
        f"- **Must-Have:** {', '.join(reqs.get('must_have', [])) or 'N/A'}",
        f"- **Nice-to-Have:** {', '.join(reqs.get('nice_to_have', [])) or 'N/A'}",
        f"- **Min Experience:** {reqs.get('min_years_experience', 0)} years",
        "",
    ]

    if diff_explanation:
        lines.extend([
            "## Ranking Changes (Iterative Refinement)",
            diff_explanation,
            "",
        ])

    lines.append(f"## Shortlisted Candidates ({len(candidates)})")
    lines.append("| Rank | Candidate | Score | Exp (yrs) | Recommendation |")
    lines.append("| --- | --- | --- | --- | --- |")
    for c in candidates:
        lines.append(
            f"| #{c.get('rank')} | {c.get('name', c.get('candidate_id'))} | "
            f"{c.get('score', 0):.1f}/100 | {c.get('years_experience', 0)} | "
            f"**{c.get('recommendation', 'N/A')}** |"
        )
    lines.append("")

    for c in candidates:
        lines.extend([
            f"### #{c.get('rank')} {c.get('name', c.get('candidate_id'))} (`{c.get('candidate_id')}`)",
            f"- **Score:** {c.get('score', 0):.1f}/100 | **Recommendation:** {c.get('recommendation', 'N/A')}",
            f"- **Matched Must-Haves:** {', '.join(c.get('matched_must_have', [])) or 'None'}",
            f"- **Missing Must-Haves:** {', '.join(c.get('missing_must_have', [])) or 'None'}",
            f"- **Strengths:** {'; '.join(c.get('strengths', []))}",
            f"- **Gaps:** {'; '.join(c.get('gaps', []))}",
            f"- **Improvement Suggestions:** {'; '.join(c.get('improvement_suggestions', []))}",
            f"- **Reasoning:** {c.get('reasoning', '')}",
            "",
        ])

    report = "\n".join(lines)

    # Save report using Milestone 1 fs_tools
    write_file("outputs/match_report.md", report)

    return {
        "final_report": report,
        "needs_human_feedback": True,
        "messages": [AIMessage(content=report)],
    }


def handle_special_intent_node(state: AgentState) -> Dict[str, Any]:
    """
    Handles conversational follow-ups: compare_candidates, generate_interview_questions,
    and ranking explanations ('Why did X rank higher than Y?').
    """
    intent = state.get("intent", "")
    user_query = state.get("user_query", "")
    reqs = state.get("requirements", {})
    candidates = state.get("round2_analysis", [])
    resumes_dir = state.get("resumes_dir", "./data/resumes")

    if intent == "compare":
        # Match mentioned candidate names/IDs; default to top 3
        lower_q = user_query.lower()
        selected = [
            c["candidate_id"]
            for c in candidates
            if c["candidate_id"].lower() in lower_q
            or c.get("name", "").lower().split()[0] in lower_q
        ]
        if len(selected) < 2:
            selected = [c["candidate_id"] for c in candidates[:3]]
        reply = compare_candidates(selected, reqs, resumes_dir)

    elif intent == "interview_qs":
        lower_q = user_query.lower()
        target_cid = None
        for c in candidates:
            if c["candidate_id"].lower() in lower_q or c.get("name", "").lower().split()[0] in lower_q:
                target_cid = c["candidate_id"]
                break
        if not target_cid and candidates:
            target_cid = candidates[0]["candidate_id"]
        reply = (
            generate_interview_questions(target_cid, reqs, resumes_dir)
            if target_cid
            else "No shortlisted candidates yet. Please run a JD screening query first."
        )

    else:  # "explain"
        context = json.dumps(candidates, indent=2) if candidates else "No candidates ranked yet."
        reply = call_llm(
            "You are a transparent recruitment assistant. Answer the recruiter's question strictly using the candidate evaluation data provided.",
            f"Evaluations:\n{context}\n\nQuestion:\n{user_query}",
        )

    return {
        "final_report": reply,
        "needs_human_feedback": True,
        "messages": [AIMessage(content=reply)],
    }