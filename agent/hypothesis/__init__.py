"""Hypothesis module for the generalist model-genesis agent."""

from .engine import (
    HypothesisEngine,
    ModelSpec,
    HypothesisResult,
    HypothesisSource,
    ModelFamily,
    ValidationScheme,
    OptimizationTarget
)

__all__ = [
    "HypothesisEngine",
    "ModelSpec",
    "HypothesisResult",
    "HypothesisSource",
    "ModelFamily",
    "ValidationScheme",
    "OptimizationTarget"
]


def create_model_genesis_agent(knowledge_retriever=None):
    """Create a configured Model Genesis Agent.
    
    Args:
        knowledge_retriever: Optional KnowledgeBaseRetriever instance.
                           If None, creates default knowledge base.
    
    Returns:
        Configured HypothesisEngine ready for use.
    """
    from agent.knowledge import create_default_knowledge_base
    
    if knowledge_retriever is None:
        knowledge_retriever = create_default_knowledge_base()
    
    return HypothesisEngine(knowledge_retriever=knowledge_retriever)
