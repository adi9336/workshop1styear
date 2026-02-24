

import os


def get_llm(temperature: float = 0.5, agent_name: str = "Agent"):
    """
    🤖 Get an LLM instance with automatic fallback.
    
    Tries OpenAI first, then Gemini, then Groq.
    Returns the first one that works!
    
    Args:
        temperature: Controls randomness (0 = focused, 1 = creative)
            - Research tasks: Use 0.2-0.3 (need accuracy)
            - Writing tasks: Use 0.5-0.7 (need some creativity)
            - Review tasks: Use 0.1-0.3 (need consistency)
        agent_name: Name of the agent (for logging purposes)
        
    Returns:
        A LangChain chat model instance (from whichever provider works)
        
    💡 BEGINNER TIP:
    All LangChain chat models have the same interface!
    This means you can swap OpenAI for Gemini or Groq
    without changing any other code. This is called
    "abstraction" — one of the most powerful concepts
    in software engineering.
    
    # All of these work the same way:
    response = openai_llm.invoke("Hello!")
    response = gemini_llm.invoke("Hello!")
    response = groq_llm.invoke("Hello!")
    """
    
    # ==========================================
    # ATTEMPT 1: OpenAI GPT (Primary Choice)
    # ==========================================
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if openai_key and not openai_key.startswith("paste_your"):
        try:
            from langchain_openai import ChatOpenAI
            
            llm = ChatOpenAI(
                model="gpt-4o-mini",       # Affordable and very capable
                temperature=temperature
            )
            
            # Quick test to verify the key works
            llm.invoke("Hi")
            
            print(f"  ✅ {agent_name}: Using OpenAI GPT (gpt-4o-mini)")
            return llm
            
        except Exception as e:
            print(f"  ⚠️  {agent_name}: OpenAI failed — {e}")
            print(f"  🔄 {agent_name}: Trying Google Gemini...")
    else:
        print(f"  ⚠️  {agent_name}: OpenAI key not found, trying Gemini...")
    
    # ==========================================
    # ATTEMPT 2: Google Gemini (Fallback #1)
    # ==========================================
    google_key = os.getenv("GOOGLE_API_KEY")
    
    if google_key and not google_key.startswith("paste_your"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",  # Fast and powerful
                temperature=temperature
            )
            
            # Quick test
            llm.invoke("Hi")
            
            print(f"  ✅ {agent_name}: Using Google Gemini (gemini-2.0-flash)")
            return llm
            
        except Exception as e:
            print(f"  ⚠️  {agent_name}: Gemini failed — {e}")
            print(f"  🔄 {agent_name}: Trying Groq...")
    else:
        print(f"  ⚠️  {agent_name}: Google key not found, trying Groq...")
    
    # ==========================================
    # ATTEMPT 3: Groq LLaMA (Fallback #2)
    # ==========================================
    groq_key = os.getenv("GROQ_API_KEY")
    
    if groq_key and not groq_key.startswith("paste_your"):
        try:
            from langchain_groq import ChatGroq
            
            llm = ChatGroq(
                model="llama-3.3-70b-versatile",  # Meta's open-source LLM
                temperature=temperature
            )
            
            # Quick test
            llm.invoke("Hi")
            
            print(f"  ✅ {agent_name}: Using Groq/LLaMA (llama-3.3-70b)")
            return llm
            
        except Exception as e:
            print(f"  ❌ {agent_name}: Groq also failed — {e}")
    
    # ==========================================
    # All providers failed!
    # ==========================================
    raise RuntimeError(
        f"❌ No LLM available for {agent_name}!\n"
        "   Please set at least one API key in your .env file:\n"
        "   - OPENAI_API_KEY  (primary — https://platform.openai.com/api-keys)\n"
        "   - GOOGLE_API_KEY  (fallback — https://aistudio.google.com/apikey)\n"
        "   - GROQ_API_KEY    (fallback — https://console.groq.com/keys)\n"
    )
