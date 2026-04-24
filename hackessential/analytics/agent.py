"""
Claude API agent with tool use for healthcare analytics.
Only operates on synthetic data — no real patient data touches this module.
"""
import json
import anthropic
import duckdb

from config.settings import CLAUDE_MODEL, ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL
from analytics.tools import TOOL_DEFINITIONS, dispatch_tool
from analytics.db import get_schema_description


SYSTEM_PROMPT_TEMPLATE = """You are a healthcare analytics assistant for a regional health intelligence platform.

You have access to a synthetic patient dataset that mirrors real healthcare patterns. The data is privacy-safe synthetic data — no real patient information is present.

{schema}

## Instructions
- Always use the provided tools to query actual data. NEVER make up or estimate numbers.
- When answering questions, present the data clearly with proper formatting.
- After presenting data, provide a brief healthcare insight or actionable recommendation.
- For resource allocation questions, frame findings in terms of:
  - Which regions need more specialists for specific conditions
  - Age groups requiring targeted interventions
  - Medications that should be stocked in higher quantities regionally
- Use COUNT(DISTINCT PATIENT) to avoid double-counting patients with multiple records.
- If a question is ambiguous, query broadly first, then narrow down.
- Respond in the same language the user uses (English or Chinese).
"""


def create_agent(conn: duckdb.DuckDBPyConnection):
    """Create a configured analytics agent."""
    client_kwargs = {"api_key": ANTHROPIC_API_KEY}
    if ANTHROPIC_BASE_URL:
        client_kwargs["base_url"] = ANTHROPIC_BASE_URL
    client = anthropic.Anthropic(**client_kwargs)
    schema = get_schema_description(conn)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(schema=schema)

    return client, system_prompt


def run_agent_turn(
    client: anthropic.Anthropic,
    system_prompt: str,
    conn: duckdb.DuckDBPyConnection,
    messages: list,
    user_message: str,
) -> tuple[str, list, list[dict]]:
    """Run one turn of the agent loop.

    Returns: (assistant_text, updated_messages, tool_calls_made)
    """
    messages = messages + [{"role": "user", "content": user_message}]
    tool_calls_made = []
    max_iterations = 5

    for _ in range(max_iterations):
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=system_prompt,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract text from response
            text_parts = [
                block.text for block in response.content if hasattr(block, "text")
            ]
            return "\n".join(text_parts), messages, tool_calls_made

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = dispatch_tool(conn, block.name, block.input)
                    tool_calls_made.append({
                        "tool": block.name,
                        "input": block.input,
                        "result": result,
                    })
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    })

            messages.append({"role": "user", "content": tool_results})
            # Loop continues — Claude will interpret results

    # Safety: if we hit max iterations, return what we have
    text_parts = []
    for msg in reversed(messages):
        if msg["role"] == "assistant":
            if isinstance(msg["content"], list):
                text_parts = [
                    b.text for b in msg["content"] if hasattr(b, "text")
                ]
            break
    return "\n".join(text_parts) or "I was unable to complete the analysis. Please try rephrasing your question.", messages, tool_calls_made
