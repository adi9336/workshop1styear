from langgraph.graph import END, START, StateGraph

from agents.researcher import researcher_agent
from agents.reviewer import reviewer_agent
from agents.writer import writer_agent
from graph.state import AgentState
from rag.retriever import RAGRetriever


def create_workflow(rag_retriever: RAGRetriever):
    workflow = StateGraph(AgentState)

    workflow.add_node("researcher", lambda state: researcher_agent(state, rag_retriever))
    workflow.add_node("writer", writer_agent)
    workflow.add_node("reviewer", reviewer_agent)

    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer", "reviewer")

    workflow.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "approve": END,
            "revise": "writer",
        },
    )

    return workflow.compile()


def route_after_review(state: AgentState) -> str:
    return "revise" if state.get("review_decision") == "revise" else "approve"
