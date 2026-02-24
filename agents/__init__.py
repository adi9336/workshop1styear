# ======================================================
# 🤖 AGENTS Package Initialization
# ======================================================
# This makes the 'agents' folder a Python package.
#
# Contains:
# - llm_provider.py : Smart LLM fallback (OpenAI → Gemini → Groq)
# - researcher.py   : Research Agent (RAG search + summarize)
# - writer.py       : Writer Agent (draft polished answers)
# - reviewer.py     : Reviewer Agent (quality check + approve/revise)
# ======================================================

from agents.llm_provider import get_llm
from agents.researcher import researcher_agent
from agents.writer import writer_agent
from agents.reviewer import reviewer_agent

__all__ = ["get_llm", "researcher_agent", "writer_agent", "reviewer_agent"]
