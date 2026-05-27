# agent/graph.py
# ⚠️ Updated from deprecated langgraph import paths → current langgraph.graph (latest as of 2025)
from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    retrieve_node,
    grade_node,
    generate_node,
    faithfulness_node,
    fallback_node,
)


def build_graph():
    """
    Assembles and compiles the LangGraph agent.

    GRAPH FLOW (happy path):
      retrieve → grade → generate → faithfulness → END (answer returned)

    CONDITIONAL PATHS:
    After grade_node:
      - route_decision == "generate"  → proceed to generate_node
      - route_decision == "fallback"  → skip generation, go to fallback_node
    After faithfulness_node:
      - route_decision == "approved"  → END (answer is grounded, return it)
      - route_decision == "fallback"  → go to fallback_node (answer failed check)

    WHY LANGGRAPH (not a simple chain):
    A simple LangChain chain cannot branch conditionally.
    LangGraph lets us route differently based on retrieval quality and faithfulness.
    This conditional routing is what enables the faithfulness safety gate to work.
    """

    graph = StateGraph(AgentState)

    # ── Register all nodes ────────────────────────────────────────────────────
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)
    graph.add_node("faithfulness", faithfulness_node)
    graph.add_node("fallback", fallback_node)

    # ── Set entry point ───────────────────────────────────────────────────────
    graph.set_entry_point("retrieve")

    # ── Fixed edges (always execute) ─────────────────────────────────────────
    graph.add_edge("retrieve", "grade")
    graph.add_edge("fallback", END)

    # ── Conditional edge after grade_node ─────────────────────────────────────
    def route_after_grade(state: AgentState) -> str:
        """Reads the route_decision set by grade_node."""
        if state.get("error"):
            return "fallback"
        return state.get("route_decision", "fallback")

    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )

    # ── Fixed edge: generate always leads to faithfulness check ───────────────
    # Every generated answer MUST pass through the faithfulness gate
    # There is no path that bypasses this check — it is enforced by the graph
    graph.add_edge("generate", "faithfulness")

    # ── Conditional edge after faithfulness_node ──────────────────────────────
    def route_after_faithfulness(state: AgentState) -> str:
        """Reads the route_decision set by faithfulness_node."""
        if state.get("error"):
            return "fallback"
        return state.get("route_decision", "fallback")

    graph.add_conditional_edges(
        "faithfulness",
        route_after_faithfulness,
        {
            "approved": END,
            "fallback": "fallback",
        },
    )

    # ── Compile the graph ─────────────────────────────────────────────────────
    # Compilation validates the graph structure and produces an optimized runnable
    app = graph.compile()
    return app


# Compile once at module load — not per request
# Compilation is expensive; this compiled object is thread-safe and reused
AGENT = build_graph()
