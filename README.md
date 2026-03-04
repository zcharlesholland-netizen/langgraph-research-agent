# LangGraph Research Agent

An autonomous research and decision assistant built with LangGraph. The agent accepts a business or research question, routes itself through web search, loops when needed, pauses for human approval, and produces a structured final answer.

## Graph Architecture

![Graph Diagram](graph_diagram.png)

## How It Works

1. **Router** - the brain. Reads current state and decides whether to search, ask for clarification, or respond
2. **Web Search** - runs a Tavily search and appends results to state
3. **Clarify** - generates a clarifying question when the input is ambiguous, waits for user input
4. **Respond** - generates a structured final answer from accumulated search results
5. **Human-in-the-loop checkpoint** - graph pauses before the respond node and waits for user approval

## Key Concepts Demonstrated

- **Stateful agents** - TypedDict schema as a shared whiteboard across all nodes
- **Conditional routing** - edges determined by runtime logic, not fixed sequences
- **Cycles and loops** - agent loops back to router after each search
- **Human-in-the-loop** - interrupt checkpoint before final response
- **Graph persistence** - MemorySaver checkpointer enables resumable execution

## Tech Stack

- Python 3.11
- LangGraph
- LangChain
- OpenAI GPT-4o-mini
- Tavily Search API
- python-dotenv

## Project Structure
```
langgraph-research-agent/
├── src/
│   ├── state.py        # TypedDict state schema
│   ├── nodes.py        # All node functions
│   ├── tools.py        # Tavily search tool
│   └── graph.py        # Graph assembly and compilation
├── main.py             # CLI entry point
├── graph_diagram.png   # Auto-generated architecture diagram
├── .env                # API keys (not committed)
└── requirements.txt
```

## Setup

1. Clone the repo and create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Create a `.env` file
```
OPENAI_API_KEY=sk-your-key-here
TAVILY_API_KEY=tvly-your-key-here
```

4. Run the agent
```bash
python main.py
```

## Sample Run
```
LangGraph Research Agent
Your question: What are the most in-demand AI engineering skills in 2025?

[Step 1] Router decided: SEARCH
  Searched web, got 3 results
[Step 2] Router decided: RESPOND

CHECKPOINT - Agent ready to respond
Question: What are the most in-demand AI engineering skills in 2025?
Research completed: 3 search results gathered
Approve? (yes to continue / no to cancel): yes

FINAL ANSWER
1. In 2025, the most in-demand AI engineering skills include machine learning,
deep learning, NLP, and AI literacy...
```