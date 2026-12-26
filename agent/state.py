from typing import TypedDict, List, Dict, Any, Optional, Annotated
from langgraph.graph.message import add_messages


class CandidateEvaluation(TypedDict, total=False):
    candidate_id: str          # e.g., filename stem like "john_doe"
    filepath: str              # Full path to resume file
    name: str
    score: float               # 0 to 100
    rank: int
    matched_must_have: List[str]
    missing_must_have: List[str]
    matched_nice_to_have: List[str]
    years_experience: float
    strengths: List[str]
    gaps: List[str]
    improvement_suggestions: List[str]
    recommendation: str        # "STRONG HIRE" | "HIRE" | "BORDERLINE" | "NO HIRE"
    reasoning: str


class JobRequirements(TypedDict, total=False):
    role_title: str
    must_have: List[str]
    nice_to_have: List[str]
    min_years_experience: float
    domain_keywords: List[str]
    raw_jd: str


class AgentState(TypedDict, total=False):
    # 1. Conversation & Intent
    messages: Annotated[List[Any], add_messages]
    user_query: str
    intent: str                # "screen_jd" | "refine" | "compare" | "explain" | "interview_qs" | "chat"

    # 2. Job Requirements Understanding
    raw_jd: str
    requirements: JobRequirements
    previous_requirements: Optional[JobRequirements]

    # 3. Search & Multi-Round Screening (Part C)
    resumes_dir: str
    retrieved_candidates: List[Dict[str, Any]]        # Raw RAG + FS hits
    round1_shortlist: List[CandidateEvaluation]       # Top 10 initial screen
    round2_analysis: List[CandidateEvaluation]        # Deep analysis of top 10
    previous_ranking: Optional[List[Dict[str, Any]]]  # For explaining rank changes

    # 4. Explainability & Report Output
    final_report: str
    ranking_diff_explanation: str
    needs_human_feedback: bool
    human_feedback: Optional[str]