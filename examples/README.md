# Examples

Learning steps and debugging helpers. The API and dashboard do not use them.
Run them from the project root, for example
`python -m examples.graph_demo`.

| File | Shows |
|---|---|
| `basic_agent.py` | Tool-calling loop written by hand, before LangGraph |
| `structured_output.py` | JSON output checked with a schema |
| `graph_demo.py` | Smallest LangGraph graph |
| `graph_llm_demo.py` | Graph with an LLM node |
| `graph_tool_demo.py` | Graph with an LLM and tools |
| `memory_agent.py` | Multi-turn memory with a checkpointer |
| `graph_debug.py` | Step-by-step trace; exports `docs/agent_workflow.md` |
| `brute_force_retriever.py` | Vector search with NumPy, before FAISS |

The production entry point is `agent/langgraph_agent.py`.
