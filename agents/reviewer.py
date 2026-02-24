from agents.llm_provider import get_llm
from graph.state import AgentState


_reviewer_llm = None
MAX_REVISIONS = 2


def _get_reviewer_llm():
    global _reviewer_llm
    if _reviewer_llm is None:
        _reviewer_llm = get_llm(temperature=0.2, agent_name="Reviewer")
    return _reviewer_llm


def reviewer_agent(state: AgentState) -> dict:
    llm = _get_reviewer_llm()

    question = state["question"]
    research = state["research_results"]
    draft = state["draft_answer"]
    revision_count = state.get("revision_count", 0)

    if revision_count >= MAX_REVISIONS:
        return {"review_decision": "approve", "final_answer": draft}

    prompt = f"""Review the draft answer.
Return one line decision first: DECISION: APPROVE or DECISION: REVISE
Then give a short reason.

Question:
{question}

Research:
{research}

Draft:
{draft}"""

    review_text = llm.invoke(prompt).content
    decision = "approve" if "APPROVE" in review_text.upper() else "revise"

    return {
        "review_decision": decision,
        "final_answer": draft if decision == "approve" else state.get("final_answer", ""),
    }
