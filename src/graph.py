from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from src.state import AgentState
from src.nodes import (
    router_node,
    web_search_node,
    clarification_node,
    response_node
)

# ── CONDITIONAL EDGE FUNCTION ──────────────────────────────────────────────────
def route_after_router(state: AgentState) -> str:
    """
    Reads the 'decision' field written by router_node and returns the name
    of the next node to run. This is the conditional edge — the graph runtime
    calls this function after every router execution to determine where to go.
    """
    decision = state.get("decision", "search")

    if decision == "search":
        return "web_search"
    elif decision == "clarify":
        return "clarify"
    else:
        return "respond"


def route_after_search(state: AgentState) -> str:
    """
    After a search completes, always return to the router.
    The router will then evaluate whether results are sufficient
    or whether another search/clarification is needed.
    """
    return "router"


def route_after_clarify(state: AgentState) -> str:
    """
    After asking a clarifying question, the CLI in main.py collects
    the user's response and updates state. Then we return to the router
    to re-evaluate with the new information.
    """
    return "router"


# ── GRAPH ASSEMBLY ─────────────────────────────────────────────────────────────
def build_graph():
    """
    Assembles the StateGraph with all nodes and edges.
    Returns a compiled graph ready for execution.
    """

    # Initialize the graph with our state schema
    graph = StateGraph(AgentState)

    # Register all nodes — name must match what conditional edges return
    graph.add_node("router", router_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("clarify", clarification_node)
    graph.add_node("respond", response_node)

    # Set the entry point — this is the first node that runs
    graph.set_entry_point("router")

    # Conditional edge from router — reads state.decision to pick next node
    graph.add_conditional_edges(
        "router",           # after this node runs...
        route_after_router, # ...call this function to decide where to go
        {
            "web_search": "web_search",  # if function returns "web_search" → go here
            "clarify": "clarify",        # if function returns "clarify" → go here
            "respond": "respond"         # if function returns "respond" → go here
        }
    )

    # After search → back to router (this creates the loop)
    graph.add_edge("web_search", "router")

    # After clarify → back to router
    graph.add_edge("clarify", "router")

    # After respond → END
    graph.add_edge("respond", END)

    # Compile with MemorySaver for checkpointing and human-in-the-loop support
    memory = MemorySaver()
    compiled = graph.compile(
        checkpointer=memory,
        interrupt_before=["respond"]  # pause here for human approval
    )

    return compiled


# Build the graph instance — imported by main.py
agent = build_graph()