# ======================================================
# 📂 RAG Package Initialization
# ======================================================
# This file makes the 'rag' folder a Python package.
# It also provides easy imports for other files.
#
# 💡 BEGINNER TIP:
# The __init__.py file is like a "front door" for a folder.
# When Python sees this file, it knows the folder is a package
# that can be imported with 'from rag import ...'
# ======================================================

# Import the main RAG components so they can be used easily
# Instead of: from rag.retriever import RAGRetriever
# You can now: from rag import RAGRetriever
from rag.retriever import RAGRetriever

# This list tells Python what to export when someone does 'from rag import *'
__all__ = ["RAGRetriever"]
