from graph.state import AgentState
from agents.llm_provider import get_llm


_researcher_llm = None


def _get_researcher_llm():
    global _researcher_llm
    if _researcher_llm is None:
        _researcher_llm = get_llm(temperature=0.3, agent_name="Researcher")
    return _researcher_llm


def researcher_agent(state: AgentState, rag_retriever) -> dict:
    llm = _get_researcher_llm()
    question = state["question"]

    context = rag_retriever.search(query=question, num_results=3)

    prompt = f"""You are a research assistant.
Read the retrieved context and extract useful facts for the question.
Do not answer the question directly.

Question:
{question}

Retrieved context:
{context}

Output:
- Key facts as bullet points
- Mention if context is insufficient"""

    research_results = llm.invoke(prompt).content
    return {"research_results": research_results}
