from typing import TypedDict, Annotated
import operator


class AgentState(TypedDict):
    # The original question from the user — set once, never modified
    question: str

    # Running conversation/message history
    messages: Annotated[list, operator.add]

    # Web search results accumulated across search loops
    search_results: Annotated[list, operator.add]

    # A clarifying question the agent wants to ask the user
    clarification_question: str

    # The user's answer to the clarification question
    clarification_response: str

    # How many times the router has run — guards against infinite loops
    step_count: int

    # The router's current decision — drives conditional edge routing
    decision: str

    # The final structured answer written by the response node
    final_answer: str