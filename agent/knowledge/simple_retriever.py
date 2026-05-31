"""Simple in-memory knowledge retriever - no ChromaDB dependency.

This provides a lightweight alternative when disk space is constrained.
Uses TF-IDF for semantic similarity instead of embeddings.
"""

import re
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
from collections import Counter
import math


@dataclass
class KnowledgeDocument:
    """A document in the knowledge base."""
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""


class SimpleKnowledgeRetriever:
    """Lightweight in-memory knowledge retriever using TF-IDF.
    
    This is a fallback when ChromaDB cannot be used due to disk constraints.
    """
    
    def __init__(self):
        self.documents: dict[str, KnowledgeDocument] = {}
        self._idf_cache: dict[str, float] = {}
        self._tf_cache: dict[str, dict[str, float]] = {}
        
    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
        domain: Optional[str] = None
    ) -> None:
        """Add a document to the knowledge base."""
        self.documents[doc_id] = KnowledgeDocument(
            id=doc_id,
            content=content,
            metadata=metadata or {},
            source=metadata.get("source", "") if metadata else ""
        )
        # Update caches
        self._update_caches(doc_id, content)
        
    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization."""
        return re.findall(r'\b[a-zA-Z][a-zA-Z0-9+#-]*\b', text.lower())
    
    def _update_caches(self, doc_id: str, content: str) -> None:
        """Update TF and IDF caches."""
        tokens = self._tokenize(content)
        
        # Term frequency for this document
        tf = Counter(tokens)
        total_terms = len(tokens)
        self._tf_cache[doc_id] = {
            term: count / total_terms if total_terms > 0 else 0
            for term, count in tf.items()
        }
        
        # Update document frequency for IDF
        for term in set(tokens):
            if term not in self._idf_cache:
                self._idf_cache[term] = 1
            else:
                self._idf_cache[term] += 1
    
    def query(
        self,
        query_text: str,
        domains: Optional[list[str]] = None,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Query the knowledge base using TF-IDF similarity."""
        query_tokens = self._tokenize(query_text)
        
        # Calculate query TF
        query_tf = Counter(query_tokens)
        total_query_terms = len(query_tokens)
        query_tfidf = {
            term: (count / total_query_terms if total_query_terms > 0 else 0) * 
                  math.log(len(self.documents) / (self._idf_cache.get(term, 1) + 1)) + 1
            for term, count in query_tf.items()
        }
        
        # Score each document
        scores = []
        for doc_id, doc in self.documents.items():
            # Filter by domain if specified
            if domains:
                doc_domain = doc.metadata.get("domain", "")
                if doc_domain not in domains:
                    continue
            
            # Calculate cosine similarity
            doc_tfidf = self._tf_cache.get(doc_id, {})
            
            dot_product = 0
            query_norm = math.sqrt(sum(v**2 for v in query_tfidf.values()))
            doc_norm = math.sqrt(sum(v**2 for v in doc_tfidf.values()))
            
            for term, q_val in query_tfidf.items():
                if term in doc_tfidf:
                    dot_product += q_val * doc_tfidf[term]
            
            if query_norm > 0 and doc_norm > 0:
                similarity = dot_product / (query_norm * doc_norm)
            else:
                similarity = 0
            
            scores.append((doc_id, similarity, doc))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k results
        results = []
        for doc_id, score, doc in scores[:top_k]:
            results.append({
                "id": doc_id,
                "content": doc.content,
                "metadata": doc.metadata,
                "distance": 1 - score  # Convert similarity to distance
            })
        
        return results
    
    def load_from_directory(self, directory: str, domain: Optional[str] = None) -> int:
        """Load knowledge documents from a directory."""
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
                            "filename": file_path.name,
                            "domain": domain or file_path.parent.name
                        },
                        domain=domain or file_path.parent.name
                    )
                    count += 1
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        return count
    
    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about the knowledge base."""
        return {
            "total_documents": len(self.documents),
            "unique_terms": len(self._idf_cache)
        }
