import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from src.state import AgentState
from src.tools import search_tool

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

MAX_STEPS = 5

# ── ROUTER NODE ────────────────────────────────────────────────────────────────
def router_node(state: AgentState) -> dict:
    """
    The brain of the graph. Reads current state and decides what to do next.
    Returns an update to 'decision' and increments 'step_count'.
    The conditional edge reads 'decision' to determine the next node.
    """

    # Infinite loop guard — if we've hit the step limit, force a response
    if state.get("step_count", 0) >= MAX_STEPS:
        return {
            "decision": "respond",
            "step_count": state.get("step_count", 0) + 1
        }

    # Build context summary for the LLM to reason about
    search_summary = ""
    if state.get("search_results"):
        search_summary = f"Search results collected so far: {len(state['search_results'])} results."

    clarification_summary = ""
    if state.get("clarification_response"):
        clarification_summary = f"User clarification received: {state['clarification_response']}"

    system_prompt = """You are a routing agent. Your job is to decide the next action.

Respond with ONLY one of these three words — nothing else:
- search — if you need more information from the web to answer the question
- clarify — if the question is too ambiguous and you need to ask the user something specific
- respond — if you have enough information to give a confident final answer

Rules:
- If no search has been done yet, almost always choose 'search' first
- If search results exist and are sufficient, choose 'respond'
- If the question is genuinely ambiguous and search won't resolve it, choose 'clarify'
- Never choose 'clarify' more than once
"""

    user_message = f"""Question: {state.get('question', '')}
{search_summary}
{clarification_summary}

What should the agent do next?"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    decision = response.content.strip().lower()

    # Sanitize — if the LLM returns anything unexpected, default to search
    if decision not in ["search", "clarify", "respond"]:
        decision = "search"

    return {
        "decision": decision,
        "step_count": state.get("step_count", 0) + 1
    }


# ── WEB SEARCH NODE ────────────────────────────────────────────────────────────
def web_search_node(state: AgentState) -> dict:
    """
    Runs a Tavily web search using the current question (plus any clarification).
    Appends results to search_results in state — never overwrites.
    The Annotated[list, operator.add] reducer in state handles the append.
    """

    # If the user provided clarification, search with the enriched query
    query = state.get("question", "")
    if state.get("clarification_response"):
        query = f"{query} {state['clarification_response']}"

    results = search_tool(query)

    # Each result is a dict with url, title, content, score
    # We store them as-is so the response node has full context
    return {
        "search_results": results,
        "messages": [HumanMessage(content=f"Searched for: {query}")]
    }


# ── CLARIFICATION NODE ─────────────────────────────────────────────────────────
def clarification_node(state: AgentState) -> dict:
    """
    Generates a clarifying question to ask the user when the question is too
    ambiguous to search effectively. Stores the question in state and pauses
    for user input via the CLI in main.py.
    """

    system_prompt = """You are a research assistant. The user's question is ambiguous.
Generate ONE short, specific clarifying question that would help you give a better answer.
Respond with only the question — no preamble."""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Question: {state.get('question', '')}")
    ])

    clarification_question = response.content.strip()

    return {
        "clarification_question": clarification_question,
        "messages": [AIMessage(content=f"Clarification needed: {clarification_question}")]
    }


# ── RESPONSE NODE ──────────────────────────────────────────────────────────────
def response_node(state: AgentState) -> dict:
    """
    Generates the final structured answer using all accumulated search results.
    Only runs after the human-in-the-loop checkpoint approves the action.
    Writes the final answer to state.
    """

    # Format search results into readable context for the LLM
    search_context = ""
    for i, result in enumerate(state.get("search_results", []), 1):
        search_context += f"\nSource {i}: {result.get('title', '')}\n"
        search_context += f"URL: {result.get('url', '')}\n"
        search_context += f"Content: {result.get('content', '')[:500]}\n"

    clarification_context = ""
    if state.get("clarification_response"):
        clarification_context = f"\nUser clarification: {state['clarification_response']}"

    system_prompt = """You are a research assistant producing a final answer.
Structure your response with:
1. A direct answer to the question (2-3 sentences)
2. Key findings (bullet points)
3. Sources consulted

Be concise and factual. Ground every claim in the search results provided."""

    user_message = f"""Question: {state.get('question', '')}
{clarification_context}

Search results:
{search_context}

Produce the final structured answer."""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    final_answer = response.content.strip()

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=final_answer)]
    }