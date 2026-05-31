"""Knowledge Base Retriever for the generalist model-genesis agent.

This module provides a retriever interface that allows the agent to query
domain-specific knowledge bases using semantic search and structured filtering.
"""

import os
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel, Field

import chromadb
from chromadb.config import Settings


@dataclass
class KnowledgeDocument:
    """A document in the knowledge base."""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""


class DomainQuery(BaseModel):
    """Structured query for domain-specific knowledge."""

    domains: list[str] = Field(
        default_factory=list,
        description="List of domains to query (e.g., 'financial_theory', 'ml_research')"
    )
    query_text: str = Field(..., description="Natural language query")
    top_k: int = Field(default=5, description="Number of results to return")
    filters: Optional[dict[str, Any]] = Field(
        default=None,
        description="Additional metadata filters"
    )


class AgentKnowledgeBase:
    """Foundational knowledge modules for the agent.

    This class defines the structure of knowledge domains that the agent can
    query. Each domain contains retrievable information that guides the agent's
    reasoning without imposing hard constraints.
    """

    domains = {
        "financial_theory": [
            "Efficient Market Hypothesis & behavioral critiques",
            "Portfolio theory: Markowitz, Risk Parity, Kelly Criterion",
            "Market microstructure: order flow, liquidity, slippage models",
            "Derivatives pricing: funding rates, basis, term structure",
            "Time series analysis: stationarity, cointegration, regime detection",
            "Risk management: VaR, CVaR, drawdown control, position sizing"
        ],
        "ml_research": [
            "Time-series architectures: TCN, TFT, N-BEATS, PatchTST",
            "Reinforcement Learning: PPO, SAC, offline RL, reward shaping",
            "Ensemble methods: stacking, boosting, Bayesian model averaging",
            "Meta-learning: MAML, evolutionary strategies, neural architecture search",
            "Feature engineering: lag features, rolling statistics, frequency domain",
            "Regularization: dropout, batch norm, weight decay, early stopping"
        ],
        "crypto_specifics": [
            "24/7 markets, regime shifts, exchange heterogeneity",
            "On-chain metrics: NVT, MVRV, exchange flows, whale clustering",
            "Derivatives ecosystem: perps, funding, liquidation cascades",
            "Data quirks: missing candles, API rate limits, wash trading detection",
            "DeFi protocols: AMMs, lending, yield farming, MEV",
            "Stablecoin mechanics and depeg risk factors"
        ],
        "statistical_rigor": [
            "Walk-forward validation, purged CV, deflated Sharpe ratio",
            "Multiple testing correction, survival bias awareness",
            "Concept drift detection, regime segmentation methods",
            "Stationarity tests: ADF, KPSS, Hurst exponent",
            "Information criteria: AIC, BIC for model selection"
        ]
    }

    @classmethod
    def get_domain_topics(cls, domain: str) -> list[str]:
        """Get topics for a specific domain."""
        return cls.domains.get(domain, [])

    @classmethod
    def get_all_domains(cls) -> list[str]:
        """Get all available domain names."""
        return list(cls.domains.keys())


class KnowledgeBaseRetriever:
    """Semantic retriever for agent knowledge base.

    Uses ChromaDB for vector storage and retrieval, enabling the agent to
    query domain-specific knowledge using natural language.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: str = "agent_knowledge"
    ):
        """Initialize the knowledge base retriever.

        Args:
            persist_directory: Directory to persist ChromaDB data. If None, uses in-memory.
            collection_name: Name of the ChromaDB collection to use.
        """
        if persist_directory is None:
            # Use a default location within the agent directory
            persist_directory = str(Path(__file__).parent / "chroma_db")

        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Agent knowledge base for model genesis"}
        )

        # Track indexed documents to avoid duplicates
        self._indexed_docs: set[str] = set()

    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
        domain: Optional[str] = None
    ) -> None:
        """Add a document to the knowledge base.

        Args:
            doc_id: Unique identifier for the document.
            content: Text content of the document.
            metadata: Additional metadata to store with the document.
            domain: Optional domain category for filtering.
        """
        if doc_id in self._indexed_docs:
            # Update existing document
            self.collection.update(
                ids=[doc_id],
                documents=[content],
                metadatas=[metadata or {}]
            )
        else:
            # Add new document
            self.collection.add(
                ids=[doc_id],
                documents=[content],
                metadatas=[{"domain": domain, **(metadata or {})}]
            )
            self._indexed_docs.add(doc_id)

    def add_documents(self, documents: list[KnowledgeDocument]) -> None:
        """Add multiple documents to the knowledge base.

        Args:
            documents: List of KnowledgeDocument objects to add.
        """
        for doc in documents:
            self.add_document(
                doc_id=doc.id,
                content=doc.content,
                metadata=doc.metadata,
                domain=doc.metadata.get("domain")
            )

    def query(
        self,
        query_text: str,
        domains: Optional[list[str]] = None,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Query the knowledge base.

        Args:
            query_text: Natural language query string.
            domains: Optional list of domains to filter by.
            top_k: Number of results to return.
            filters: Additional ChromaDB filter expressions.

        Returns:
            List of results with content, metadata, and distance scores.
        """
        # Build where filter for domains
        where_filter = None
        if domains:
            if len(domains) == 1:
                where_filter = {"domain": domains[0]}
            else:
                where_filter = {"$or": [{"domain": d} for d in domains]}

        # Merge with additional filters
        if filters:
            if where_filter:
                where_filter = {"$and": [where_filter, filters]}
            else:
                where_filter = filters

        # Perform query
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        formatted_results = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                formatted_results.append({
                    "id": doc_id,
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None
                })

        return formatted_results

    def query_structured(self, query: DomainQuery) -> list[dict[str, Any]]:
        """Execute a structured domain query.

        Args:
            query: DomainQuery object with structured parameters.

        Returns:
            List of results matching the query.
        """
        return self.query(
            query_text=query.query_text,
            domains=query.domains if query.domains else None,
            top_k=query.top_k,
            filters=query.filters
        )

    def load_from_directory(self, directory: str, domain: Optional[str] = None) -> int:
        """Load knowledge documents from a directory.

        Args:
            directory: Path to directory containing markdown/text files.
            domain: Optional domain to assign to all loaded documents.

        Returns:
            Number of documents loaded.
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            return 0

        count = 0
        for file_path in dir_path.glob("*"):
            if file_path.is_file() and file_path.suffix in [".md", ".txt", ".rst"]:
                try:
                    content = file_path.read_text(encoding="utf-8")
                    doc_id = f"{domain or 'unknown'}:{file_path.stem}"

                    self.add_document(
                        doc_id=doc_id,
                        content=content,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name
                        },
                        domain=domain or file_path.parent.name
                    )
                    count += 1
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")

        return count

    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about the knowledge base.

        Returns:
            Dictionary with collection statistics.
        """
        count = self.collection.count()
        return {
            "total_documents": count,
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory
        }

    def reset(self) -> None:
        """Reset the knowledge base (delete all documents)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Agent knowledge base for model genesis"}
        )
        self._indexed_docs.clear()


def create_default_knowledge_base(
    persist_directory: Optional[str] = None
) -> KnowledgeBaseRetriever:
    """Create a knowledge base pre-populated with default domain knowledge.

    Args:
        persist_directory: Optional directory for ChromaDB persistence.

    Returns:
        Initialized KnowledgeBaseRetriever with default knowledge.
    """
    retriever = KnowledgeBaseRetriever(persist_directory=persist_directory)

    # Add default knowledge documents for each domain
    for domain, topics in AgentKnowledgeBase.domains.items():
        content = f"# {domain.replace('_', ' ').title()}\n\n"
        content += "## Key Topics\n\n"
        for topic in topics:
            content += f"- {topic}\n"

        retriever.add_document(
            doc_id=f"{domain}:overview",
            content=content,
            metadata={"type": "overview", "priority": "high"},
            domain=domain
        )

    return retriever
