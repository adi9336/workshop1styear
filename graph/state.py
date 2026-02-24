
from typing import TypedDict, Annotated


class AgentState(TypedDict):
    """
    📋 The shared state that flows between all agents in our graph.
    
    Each field below represents a piece of data that agents
    can read from or write to during the workflow.
    
    Flow of data:
    ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │  USER    │ →   │RESEARCHER│ →   │  WRITER  │ →   │ REVIEWER │
    │          │     │          │     │          │     │          │
    │ question │     │ research │     │  draft   │     │  final   │
    │          │     │ results  │     │  answer  │     │  answer  │
    └──────────┘     └──────────┘     └──────────┘     └──────────┘
    """
    
    question: str
    

    research_results: str

    draft_answer: str
    

    final_answer: str
    

    review_decision: str
    

    revision_count: int
