# ======================================================
# 🚀 MAIN.PY — Entry Point for the Multi-Agent System
# ======================================================
#
# 🎯 THIS IS WHERE YOU START!
# Run this file to see the entire multi-agent system in action:
#   python main.py
#
# 📋 WHAT HAPPENS WHEN YOU RUN THIS:
# 1. Load environment variables (API keys)
# 2. Initialize the RAG system (load & embed documents)
# 3. Build the LangGraph workflow (connect agents)
# 4. Ask a question and watch the agents collaborate!
#
# 🤖 LLM STRATEGY (Smart Fallback):
# ┌─────────────┬────────────────────────────────────────────┐
# │  Priority   │   LLM Provider                             │
# ├─────────────┼────────────────────────────────────────────┤
# │ 1st (Main)  │ OpenAI GPT (gpt-4o-mini) + Embeddings     │
# │ 2nd (Back)  │ Google Gemini (gemini-2.0-flash)           │
# │ 3rd (Back)  │ Groq / LLaMA (llama-3.3-70b-versatile)    │
# └─────────────┴────────────────────────────────────────────┘
# If OpenAI fails → tries Gemini → tries Groq automatically!
#
# ======================================================

import os
import sys
from dotenv import load_dotenv


def main():
    """
    🚀 Main function — Runs the entire multi-agent pipeline.
    
    This function:
    1. Loads API keys from .env file
    2. Initializes the RAG system
    3. Creates the LangGraph workflow
    4. Runs the workflow with a sample question
    5. Displays the final answer
    """
    
    # ======================================================
    # STEP 1: LOAD ENVIRONMENT VARIABLES
    # ======================================================
    # load_dotenv() reads the .env file and sets the API keys
    # as environment variables. This keeps our secrets safe!
    #
    # 💡 Environment variables are like secret sticky notes
    # that only your program can see.
    # ======================================================
    
    print("\n" + "🌟" * 30)
    print("   🤖 MULTI-AGENT ORCHESTRATION WITH LANGGRAPH")
    print("   📚 With RAG (Retrieval Augmented Generation)")
    print("🌟" * 30)
    
    print("\n⚙️  Step 1: Loading environment variables...")
    load_dotenv()
    
    # --- Verify API keys are set ---
    # We check each key — at least ONE is needed (OpenAI preferred)
    # The system uses smart fallback: OpenAI → Gemini → Groq
    api_keys = {
        "OPENAI_API_KEY": "Primary LLM + Embeddings (https://platform.openai.com/api-keys)",
        "GOOGLE_API_KEY": "Fallback #1 — Gemini (https://aistudio.google.com/apikey)",
        "GROQ_API_KEY": "Fallback #2 — Groq/LLaMA (https://console.groq.com/keys)",
    }
    
    found_keys = 0
    for key, description in api_keys.items():
        value = os.getenv(key)
        if value and not value.startswith("paste_your"):
            # Show first 8 chars of the key (for verification)
            print(f"  ✅ {key} loaded (starts with: {value[:8]}...)")
            found_keys += 1
        else:
            print(f"  ⬜ {key} — not set ({description})")
    
    if found_keys == 0:
        print("\n❌ NO API KEYS FOUND!")
        print("You need at least ONE API key. Set it in your .env file.")
        print("\n📝 How to fix:")
        print("  1. Copy .env.example to .env")
        print("  2. Add at least your OPENAI_API_KEY")
        print("  3. (Optional) Add Gemini/Groq keys as fallbacks")
        sys.exit(1)
    else:
        print(f"\n  🔑 {found_keys}/3 API keys configured.")
        print("  🔄 Fallback order: OpenAI → Gemini → Groq")
    
    # ======================================================
    # STEP 2: INITIALIZE THE RAG SYSTEM
    # ======================================================
    # This loads our knowledge base documents, splits them,
    # creates embeddings, and stores them in FAISS.
    # ======================================================
    
    print("\n⚙️  Step 2: Initializing RAG system...")
    
    # Get the path to our knowledge base folder
    # os.path.dirname(__file__) gives us the folder this script is in
    base_dir = os.path.dirname(os.path.abspath(__file__))
    knowledge_base_path = os.path.join(base_dir, "knowledge_base")
    
    from rag import RAGRetriever
    rag_retriever = RAGRetriever(knowledge_base_path)
    
    # ======================================================
    # STEP 3: BUILD THE LANGGRAPH WORKFLOW
    # ======================================================
    # This creates the graph with all agents connected:
    # START → Researcher → Writer → Reviewer → END
    #                        ↑                   │
    #                        └── (if revise) ────┘
    # ======================================================
    
    print("\n⚙️  Step 3: Building the LangGraph workflow...")
    
    from graph import create_workflow
    workflow = create_workflow(rag_retriever)
    
    # ======================================================
    # STEP 4: RUN THE WORKFLOW!
    # ======================================================
    # Now we invoke the graph with our initial state.
    # The graph will automatically:
    # 1. Run the Researcher (searches documents via RAG)
    # 2. Run the Writer (drafts an answer)
    # 3. Run the Reviewer (checks quality)
    # 4. If needed, loop back to Writer for revision
    # 5. Return the final answer!
    # Each agent uses OpenAI (or fallback LLM) automatically!
    # ======================================================
    
    # --- Define the question ---
    # You can change this to any question you want!
    question = "What is RAG and how does it work? Why is it important for AI?"
    
    print("\n" + "=" * 60)
    print("🎯 RUNNING THE MULTI-AGENT WORKFLOW")
    print("=" * 60)
    print(f"\n❓ Question: {question}")
    print("\n" + "-" * 60)
    
    # --- Invoke the graph ---
    # We pass the initial state as a dictionary
    # The graph fills in the rest as it runs!
    initial_state = {
        "question": question,
        "research_results": "",
        "draft_answer": "",
        "final_answer": "",
        "review_decision": "",
        "revision_count": 0,
    }
    
    # .invoke() runs the entire workflow and returns the final state
    final_state = workflow.invoke(initial_state)
    
    # ======================================================
    # STEP 5: DISPLAY THE RESULTS
    # ======================================================
    
    print("\n" + "🌟" * 30)
    print("   📤 FINAL RESULTS")
    print("🌟" * 30)
    
    print(f"\n❓ Question: {final_state['question']}")
    print(f"\n📝 Revisions made: {final_state['revision_count']}")
    print(f"✅ Review decision: {final_state['review_decision']}")
    
    print("\n" + "-" * 60)
    print("📄 FINAL ANSWER:")
    print("-" * 60)
    print(final_state["final_answer"])
    print("-" * 60)
    
    # ======================================================
    # BONUS: Interactive mode — Ask your own questions!
    # ======================================================
    
    print("\n" + "=" * 60)
    print("💬 INTERACTIVE MODE")
    print("=" * 60)
    print("Type your questions below! (Type 'quit' or 'exit' to stop)\n")
    
    while True:
        try:
            user_question = input("❓ Your question: ").strip()
            
            if user_question.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye! Thanks for using the Multi-Agent System!")
                break
            
            if not user_question:
                print("⚠️  Please enter a question!\n")
                continue
            
            # Run the workflow again with the new question
            new_state = {
                "question": user_question,
                "research_results": "",
                "draft_answer": "",
                "final_answer": "",
                "review_decision": "",
                "revision_count": 0,
            }
            
            result = workflow.invoke(new_state)
            
            print("\n" + "-" * 60)
            print("📄 ANSWER:")
            print("-" * 60)
            print(result["final_answer"])
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break


# ======================================================
# 🏁 ENTRY POINT
# ======================================================
# This is a Python convention. When you run a file directly
# (python main.py), __name__ is set to "__main__".
# When you import it from another file, __name__ is the module name.
#
# This ensures main() only runs when you execute this file
# directly, not when it's imported as a module.
# ======================================================

if __name__ == "__main__":
    main()
