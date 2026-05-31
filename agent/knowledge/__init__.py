"""Knowledge management module for the generalist model-genesis agent."""

# Try ChromaDB-based retriever first, fall back to simple TF-IDF version
try:
    from .retriever import (
        KnowledgeBaseRetriever, 
        AgentKnowledgeBase, 
        KnowledgeDocument,
        DomainQuery,
        create_default_knowledge_base
    )
except (ImportError, Exception):
    # ChromaDB not available or disk space constrained
    from .simple_retriever import (
        SimpleKnowledgeRetriever as KnowledgeBaseRetriever,
        KnowledgeDocument,
    )
    
    class AgentKnowledgeBase:
        """Fallback knowledge base structure."""
        domains = {
            "financial_theory": [],
            "ml_research": [],
            "crypto_specifics": [],
            "statistical_rigor": []
        }
        
        @classmethod
        def get_domain_topics(cls, domain):
            return cls.domains.get(domain, [])
        
        @classmethod
        def get_all_domains(cls):
            return list(cls.domains.keys())
    
    def create_default_knowledge_base():
        """Create a simple knowledge base."""
        return KnowledgeBaseRetriever()

__all__ = [
    "KnowledgeBaseRetriever", 
    "AgentKnowledgeBase",
    "KnowledgeDocument",
    "DomainQuery", 
    "create_default_knowledge_base"
]
