import uuid
import streamlit as st

from agent.matching_agent import matching_agent
from tools.rag_tool import index_resumes, get_rag_pipeline

st.set_page_config(
    page_title="AI Recruitment Matching Agent",
    page_icon="🎯",
    layout="wide",
)

# Subtle clean UI styling
st.markdown(
    """
    <style>
    /* Theme-aware chat cards (works in both Light & Dark mode) */
    .stChatMessage {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }

    /* Theme-aware tables inside chat messages */
    .stChatMessage table {
        width: 100%;
        border-collapse: collapse;
    }
    .stChatMessage th,
    .stChatMessage td {
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 8px 10px;
    }
    .stChatMessage th {
        font-weight: 700;
        background-color: rgba(128, 128, 128, 0.12);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_state" not in st.session_state:
    st.session_state.last_state = {}

# Sidebar Controls
with st.sidebar:
    st.title("🎯 Matching Agent")
    st.caption("LangGraph + Hybrid RAG (ChromaDB & BM25) + Cohere")

    resumes_dir = st.text_input("Resumes Directory", value="./data/resumes")

    if st.button("🔄 Index / Re-index Resumes", use_container_width=True):
        with st.spinner("Indexing resumes into ChromaDB + BM25..."):
            res = index_resumes(resumes_dir=resumes_dir, force_reindex=True)
            if res.get("status") == "success":
                st.success(res.get("message"))
            else:
                st.error(res.get("message"))

    # Show current index status
    try:
        chunk_count = len(get_rag_pipeline().chunks)
        st.info(f"Indexed Chunks: **{chunk_count}**")
    except Exception:
        st.warning("Index not loaded yet.")

    st.divider()

    # Live Agent State Inspector (great for demo video!)
    last_reqs = st.session_state.last_state.get("requirements")
    if last_reqs:
        st.subheader("Current Requirements")
        st.write(f"**Role:** {last_reqs.get('role_title', 'N/A')}")
        st.write(f"**Must-Have:** {', '.join(last_reqs.get('must_have', [])) or 'N/A'}")
        st.write(f"**Nice-to-Have:** {', '.join(last_reqs.get('nice_to_have', [])) or 'N/A'}")
        st.write(f"**Min Exp:** {last_reqs.get('min_years_experience', 0)} yrs")

    shortlist = st.session_state.last_state.get("round2_analysis", [])
    if shortlist:
        st.write(f"**Shortlisted:** {len(shortlist)} candidates")

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.last_state = {}
        st.rerun()

# Main Chat Area
st.title("AI Recruitment & Candidate Matching Agent")
st.write(
    "Paste a Job Description or ask natural language queries like: "
    "*\"Find me candidates with React and 3+ years experience\"*, "
    "*\"Compare the top 3 matches side by side\"*, or "
    "*\"Generate interview questions for the top candidate\"*."
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle user input
if user_query := st.chat_input("Enter a JD, query, or refinement..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Agent reasoning (Parse -> Search -> Rank -> Report)..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = matching_agent.invoke(
                {"user_query": user_query, "resumes_dir": resumes_dir},
                config=config,
            )
            st.session_state.last_state = result
            reply = result.get("final_report", "No response generated.")
            st.markdown(reply)

            with st.expander("🔍 Inspect Agent State & Intent"):
                st.json(
                    {
                        "intent": result.get("intent"),
                        "requirements": result.get("requirements"),
                        "round1_hits_count": len(result.get("retrieved_candidates", [])),
                        "round2_evaluated_count": len(result.get("round2_analysis", [])),
                    }
                )

    st.session_state.messages.append({"role": "assistant", "content": reply})