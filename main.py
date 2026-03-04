import uuid
from src.graph import agent

def run_agent():
    """
    CLI entry point for the LangGraph research agent.
    Handles the full interaction loop including:
    - Collecting the user's question
    - Streaming graph execution step by step
    - Pausing at the human-in-the-loop checkpoint for approval
    - Collecting clarification responses when the agent asks for them
    - Displaying the final structured answer
    """

    print("\n" + "="*60)
    print("   LangGraph Research Agent")
    print("="*60)
    print("Ask any business or research question.")
    print("Type 'quit' to exit.\n")

    # Each run gets a unique thread_id — this is how LangGraph's
    # MemorySaver tracks separate conversations in its checkpoint store
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    question = input("Your question: ").strip()
    if question.lower() == "quit":
        return

    # Initial state — only question is set, everything else is empty
    initial_state = {
        "question": question,
        "messages": [],
        "search_results": [],
        "clarification_question": "",
        "clarification_response": "",
        "step_count": 0,
        "decision": "",
        "final_answer": ""
    }

    print("\n" + "-"*60)
    print("Agent is thinking...\n")

    # Stream execution — runs until it hits the interrupt_before=["respond"]
    # checkpoint we set in graph.py
    for step in agent.stream(initial_state, config=config):
        node_name = list(step.keys())[0]

        if node_name == "router":
            decision = step["router"].get("decision", "")
            step_count = step["router"].get("step_count", 0)
            print(f"[Step {step_count}] Router decided: {decision.upper()}")

        elif node_name == "web_search":
            results = step["web_search"].get("search_results", [])
            print(f"  → Searched web, got {len(results)} results")

        elif node_name == "clarify":
            question_text = step["clarify"].get("clarification_question", "")
            print(f"\n  Agent needs clarification:")
            print(f"  {question_text}")

            # Collect the user's clarification response and inject it into state
            clarification = input("\n  Your answer: ").strip()

            # Resume the graph with the clarification injected into state
            agent.update_state(
                config,
                {"clarification_response": clarification}
            )
            print("\n  Continuing with your input...\n")

    # ── HUMAN-IN-THE-LOOP CHECKPOINT ───────────────────────────────────────────
    # Graph has paused before 'respond' — show the user what's about to happen
    current_state = agent.get_state(config)
    search_count = len(current_state.values.get("search_results", []))

    print("\n" + "="*60)
    print("  CHECKPOINT — Agent ready to respond")
    print("="*60)
    print(f"  Question: {current_state.values.get('question', '')}")
    print(f"  Research completed: {search_count} search results gathered")
    print(f"  Steps taken: {current_state.values.get('step_count', 0)}")
    print("\n  The agent is ready to generate its final answer.")

    approval = input("\n  Approve? (yes to continue / no to cancel): ").strip().lower()

    if approval != "yes":
        print("\n  Run cancelled. The agent did not generate a response.")
        return

    # Resume execution from the checkpoint — runs the respond node
    print("\n  Generating final answer...\n")
    for step in agent.stream(None, config=config):
        node_name = list(step.keys())[0]
        if node_name == "respond":
            final_answer = step["respond"].get("final_answer", "")
            print("="*60)
            print("  FINAL ANSWER")
            print("="*60)
            print(final_answer)
            print("="*60 + "\n")


if __name__ == "__main__":
    run_agent()