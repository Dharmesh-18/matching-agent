from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.nodes import (
    parse_jd_node,
    extract_requirements_node,
    search_resumes_node,
    rank_candidates_node,
    generate_report_node,
    handle_special_intent_node,
)


def route_after_parse(
    state: AgentState,
) -> Literal["extract_requirements", "handle_special_intent"]:
    """
    Conditional edge after parsing the user query.
    Follow-up questions (compare, explain, interview questions) go straight to
    handle_special_intent; new JDs and iterative refinements run the full screening pipeline.
    """
    intent = state.get("intent", "screen_jd")
    if intent in {"compare", "explain", "interview_qs"}:
        return "handle_special_intent"
    return "extract_requirements"


def build_matching_agent():
    """
    Builds and compiles the LangGraph StateGraph for candidate matching.
    Graph Flow:
      START -> parse_jd -> [route_after_parse]
        ├─ (screen_jd / refine) -> extract_requirements -> search_resumes
        │     -> rank_candidates -> generate_report -> END (waits for human feedback)
        └─ (compare / explain / interview_qs) -> handle_special_intent -> END
    """
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("parse_jd", parse_jd_node)
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("search_resumes", search_resumes_node)
    workflow.add_node("rank_candidates", rank_candidates_node)
    workflow.add_node("generate_report", generate_report_node)
    workflow.add_node("handle_special_intent", handle_special_intent_node)

    # Define edges
    workflow.add_edge(START, "parse_jd")

    workflow.add_conditional_edges(
        "parse_jd",
        route_after_parse,
        {
            "extract_requirements": "extract_requirements",
            "handle_special_intent": "handle_special_intent",
        },
    )

    workflow.add_edge("extract_requirements", "search_resumes")
    workflow.add_edge("search_resumes", "rank_candidates")
    workflow.add_edge("rank_candidates", "generate_report")
    workflow.add_edge("generate_report", END)
    workflow.add_edge("handle_special_intent", END)

    # Checkpointer enables multi-turn conversation & iterative refinement (Human Feedback Loop)
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Global compiled agent instance
matching_agent = build_matching_agent()


if __name__ == "__main__":
    # Quick CLI mode for rapid testing
    print("=== Recruitment Matching Agent (CLI) ===")
    print("Type 'exit' to quit.\n")
    config = {"configurable": {"thread_id": "cli_session_1"}}

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        result = matching_agent.invoke(
            {"user_query": user_input, "resumes_dir": "./data/resumes"},
            config=config,
        )
        print("\nAgent:\n" + result.get("final_report", "No response generated."))
        print("\n" + "-" * 60 + "\n")