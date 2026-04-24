"""
Feature 2: Conversational Healthcare Analytics
Chat with AI about synthetic patient data for regional health insights.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import SYNTHETIC_DIR
from core.synthesizer import load_synthetic
from analytics.db import init_db
from analytics.agent import create_agent, run_agent_turn


st.set_page_config(page_title="Analytics Chat", page_icon="💬", layout="wide")


# --- Initialize State ---

def init_analytics():
    """Load synthetic data and initialize DuckDB + Claude agent."""
    if "analytics_ready" in st.session_state:
        return True

    # Load synthetic data
    if not SYNTHETIC_DIR.exists() or not any(SYNTHETIC_DIR.glob("*.parquet")):
        return False

    tables = load_synthetic()
    if not tables:
        return False

    # Init DuckDB
    conn = init_db(tables)
    st.session_state.db_conn = conn
    st.session_state.synthetic_tables = tables

    # Init Claude agent
    client, system_prompt = create_agent(conn)
    st.session_state.claude_client = client
    st.session_state.system_prompt = system_prompt

    # Chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "api_messages" not in st.session_state:
        st.session_state.api_messages = []

    st.session_state.analytics_ready = True
    return True


# --- Sidebar ---

with st.sidebar:
    st.header("Dataset Info")

    if init_analytics():
        tables = st.session_state.synthetic_tables
        st.metric("Patients", f"{len(tables.get('patients', [])): ,}")
        st.metric("Conditions", f"{len(tables.get('conditions', [])): ,}")
        st.metric("Medications", f"{len(tables.get('medications', [])): ,}")

        st.divider()
        st.subheader("Example Questions")

        examples = [
            "Which state has the highest diabetes prevalence?",
            "What are the most common medications for elderly patients?",
            "Compare cardiovascular conditions between the top 3 cities",
            "How does obesity rate vary by age group?",
            "Which regions need more respiratory specialists?",
            "Show me the age and gender breakdown of hypertension patients",
        ]

        for example in examples:
            if st.button(example, key=f"ex_{hash(example)}", use_container_width=True):
                st.session_state.pending_question = example

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.session_state.api_messages = []
            st.rerun()
    else:
        st.warning("No synthetic data found. Please generate data in Feature 1 first.")


# --- Main Chat Area ---

st.title("Healthcare Analytics Chat")
st.markdown(
    "Ask questions about the synthetic patient dataset. "
    "The AI queries real data — no numbers are hallucinated."
)

if not init_analytics():
    st.error(
        "Synthetic data not found. Please go to **Synthetic Generation** page first "
        "and generate the data."
    )
    st.stop()

# Display chat history
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show tool calls if present
        if "tool_calls" in msg:
            for tc in msg["tool_calls"]:
                with st.expander(f"Tool: {tc['tool']}"):
                    st.code(json.dumps(tc["input"], indent=2), language="json")
                    if tc["result"].get("success") and "data" in tc["result"]:
                        df = pd.DataFrame(tc["result"]["data"])
                        st.dataframe(df, use_container_width=True)

                        # Auto-generate chart if suitable
                        if 1 < len(df) <= 30:
                            numeric_cols = df.select_dtypes(include="number").columns.tolist()
                            text_cols = df.select_dtypes(include="object").columns.tolist()
                            if numeric_cols and text_cols:
                                fig = px.bar(
                                    df, x=text_cols[0], y=numeric_cols[0],
                                    title=f"{numeric_cols[0]} by {text_cols[0]}",
                                    color_discrete_sequence=["#2E86C1"],
                                )
                                fig.update_layout(xaxis_tickangle=-45)
                                st.plotly_chart(fig, use_container_width=True)


# Handle input
user_input = st.chat_input("Ask about the patient population...")

# Check for pending question from sidebar
if "pending_question" in st.session_state:
    user_input = st.session_state.pending_question
    del st.session_state.pending_question

if user_input:
    # Display user message
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get AI response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing data..."):
            response_text, updated_messages, tool_calls = run_agent_turn(
                st.session_state.claude_client,
                st.session_state.system_prompt,
                st.session_state.db_conn,
                st.session_state.api_messages,
                user_input,
            )
            st.session_state.api_messages = updated_messages

        st.markdown(response_text)

        # Show tool calls
        for tc in tool_calls:
            with st.expander(f"Tool: {tc['tool']}"):
                st.code(json.dumps(tc["input"], indent=2), language="json")
                if tc["result"].get("success") and "data" in tc["result"]:
                    df = pd.DataFrame(tc["result"]["data"])
                    st.dataframe(df, use_container_width=True)

                    if 1 < len(df) <= 30:
                        numeric_cols = df.select_dtypes(include="number").columns.tolist()
                        text_cols = df.select_dtypes(include="object").columns.tolist()
                        if numeric_cols and text_cols:
                            fig = px.bar(
                                df, x=text_cols[0], y=numeric_cols[0],
                                title=f"{numeric_cols[0]} by {text_cols[0]}",
                                color_discrete_sequence=["#2E86C1"],
                            )
                            fig.update_layout(xaxis_tickangle=-45)
                            st.plotly_chart(fig, use_container_width=True)

    # Save to chat history
    st.session_state.chat_messages.append({
        "role": "assistant",
        "content": response_text,
        "tool_calls": tool_calls,
    })

    # Cap history at 20 turns
    if len(st.session_state.api_messages) > 40:
        st.session_state.api_messages = st.session_state.api_messages[-40:]
