# ======================================================
# ✍️ WRITER AGENT — Drafts Polished Answers
# ======================================================
#
# 🎯 PURPOSE:
# The Writer Agent is the SECOND agent in our workflow.
# It takes the research findings from the Researcher and
# crafts a well-written, clear answer for the user.
#
# 🤖 LLM USED:
#   Primary:  OpenAI GPT (gpt-4o-mini) — Excellent at writing
#   Fallback: Google Gemini → Groq LLaMA
#
# 💡 WHY A SEPARATE WRITER?
# In multi-agent systems, we separate "research" from "writing"
# because:
#   - Different tasks benefit from different temperature settings
#   - Separation of concerns makes the system more maintainable
#   - Each agent can be improved or swapped independently
#   - The Writer can focus purely on clarity and structure
#
# ======================================================

from graph.state import AgentState
from agents.llm_provider import get_llm


# ======================================================
# 🔧 LAZY LLM INITIALIZATION
# ======================================================
# We create the LLM only when first needed (lazy loading).
# Temperature 0.7 = slightly creative (good for writing!)
#
# 💡 Why higher temperature for writing?
# Research needs precision (low temp = 0.3)
# Writing benefits from some creativity (higher temp = 0.7)
# This produces more engaging, natural-sounding text.
# ======================================================

_writer_llm = None


def _get_writer_llm():
    """Get or create the writer's LLM (lazy initialization)."""
    global _writer_llm
    if _writer_llm is None:
        _writer_llm = get_llm(
            temperature=0.7,            # Higher = more creative writing
            agent_name="✍️  Writer"
        )
    return _writer_llm


def writer_agent(state: AgentState) -> dict:
    """
    ✍️ The Writer Agent — Crafts a polished answer from research.
    
    This agent reads the research findings and writes a clear,
    well-structured answer. If it receives feedback from the
    Reviewer (revision), it improves the draft.
    
    Args:
        state: The current shared state
        
    Returns:
        Updated state with the draft answer and incremented revision count
        
    💡 BEGINNER TIP — REVISION HANDLING:
    This agent can be called MORE THAN ONCE!
    - First time: Writes a fresh draft from research
    - After revision: Improves the existing draft
    
    The revision_count tracks how many times it's been called.
    """
    
    print("\n" + "=" * 60)
    print("✍️  WRITER AGENT")
    print("=" * 60)
    
    # Get the LLM (with automatic fallback)
    llm = _get_writer_llm()
    
    # --- Get data from state ---
    question = state["question"]
    research = state["research_results"]
    current_draft = state.get("draft_answer", "")  # May be empty on first run
    revision_count = state.get("revision_count", 0)
    review_decision = state.get("review_decision", "")
    
    # --- Determine if this is a first draft or a revision ---
    # If review_decision is "revise", the Reviewer sent us back!
    if review_decision == "revise" and current_draft:
        print(f"\n🔄 Revision #{revision_count + 1} — Improving the draft...")
        
        # Create a revision prompt — includes the previous draft
        writer_prompt = f"""You are a Writer Agent. The Reviewer has asked you to improve 
your previous draft. Please revise it to be clearer and more comprehensive.

ORIGINAL QUESTION: {question}

RESEARCH FINDINGS:
{research}

YOUR PREVIOUS DRAFT:
{current_draft}

INSTRUCTIONS FOR REVISION:
1. Keep the good parts of your previous draft.
2. Make it clearer and more detailed.
3. Add any missing information from the research.
4. Use simple language suitable for beginners.
5. Structure with headers if appropriate.

YOUR IMPROVED ANSWER:"""
    
    else:
        print("\n📝 Writing first draft...")
        
        # Create a first draft prompt — fresh start
        writer_prompt = f"""You are a Writer Agent. Your job is to write a clear, 
well-structured answer based on the research findings provided.

QUESTION TO ANSWER: {question}

RESEARCH FINDINGS:
{research}

INSTRUCTIONS:
1. Write a comprehensive but clear answer to the question.
2. Use the research findings as your source of information.
3. Structure your answer with clear sections if needed.
4. Use simple, beginner-friendly language.
5. Include examples where helpful.
6. Keep it concise but thorough (2-3 paragraphs).

YOUR ANSWER:"""
    
    # --- Send to the LLM ---
    print("\n🤖 LLM is writing the answer...")
    response = llm.invoke(writer_prompt)
    
    draft_answer = response.content
    print(f"\n✅ Draft {'revision' if revision_count > 0 else 'complete'}!")
    
    # --- Return state updates ---
    return {
        "draft_answer": draft_answer,
        "revision_count": revision_count + 1  # Increment the counter
    }
