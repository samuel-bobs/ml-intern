"""Hypothesis Engine for autonomous model genesis.

This module provides the cognitive core that enables the agent to generate,
evaluate, and iterate on model hypotheses without predefined templates.
"""

import json
import hashlib
from pathlib import Path
from typing import Any, Optional, Literal
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class HypothesisSource(str, Enum):
    """Source of a hypothesis."""

    ANALOGY = "analogy"  # Based on analogy to known problems
    COMPOSITION = "composition"  # Combination of existing primitives
    EVOLUTION = "evolution"  # Mutation of previous hypothesis
    FIRST_PRINCIPLES = "first_principles"  # Derived from domain theory
    LITERATURE = "literature"  # Based on research papers


class ModelFamily(str, Enum):
    """Supported model families."""

    LINEAR = "linear"
    TREE_BASED = "tree_based"
    DEEP_SEQ = "deep_sequence"
    DEEP_TRANSFORMER = "deep_transformer"
    RL = "reinforcement_learning"
    ENSEMBLE = "ensemble"
    HYBRID = "hybrid"
    PROBABILISTIC = "probabilistic"


class ValidationScheme(str, Enum):
    """Validation schemes for model evaluation."""

    WALK_FORWARD = "walk_forward"
    PURGED_KFOLD = "purged_kfold"
    EXPANDING_WINDOW = "expanding_window"
    BOOTSTRAP = "bootstrap"
    TIME_SERIES_SPLIT = "time_series_split"


class OptimizationTarget(str, Enum):
    """Optimization targets for model training."""

    SHARPE = "sharpe"
    SORTINO = "sortino"
    CALMAR = "calmar"
    PROFIT_FACTOR = "profit_factor"
    MAX_RETURN = "max_return"
    MIN_DRAWDOWN = "min_drawdown"
    CUSTOM = "custom"


@dataclass
class ModelSpec:
    """Specification for a model to be trained.

    This is the output of hypothesis generation - a structured specification
    that can be executed by the training pipeline.
    """

    id: str
    name: str
    description: str
    hypothesis_source: HypothesisSource
    reasoning: str  # Why this model might work
    model_family: ModelFamily

    # Data configuration
    data_sources: list[str] = field(default_factory=list)
    feature_types: list[str] = field(default_factory=list)
    target_variable: str = ""
    prediction_horizon: Optional[str] = None

    # Model architecture
    architecture_config: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    # Training configuration
    validation_scheme: ValidationScheme = ValidationScheme.WALK_FORWARD
    optimization_target: OptimizationTarget = OptimizationTarget.SHARPE
    loss_function: str = "mse"
    early_stopping_patience: int = 10

    # Evaluation criteria
    evaluation_metrics: list[str] = field(default_factory=list)
    success_criteria: dict[str, float] = field(default_factory=dict)

    # Metadata
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    parent_hypothesis_id: Optional[str] = None
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = asdict(self)
        result["hypothesis_source"] = self.hypothesis_source.value
        result["model_family"] = self.model_family.value
        result["validation_scheme"] = self.validation_scheme.value
        result["optimization_target"] = self.optimization_target.value
        return result

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        """Create ModelSpec from dictionary."""
        data = data.copy()
        if "hypothesis_source" in data and isinstance(data["hypothesis_source"], str):
            data["hypothesis_source"] = HypothesisSource(data["hypothesis_source"])
        if "model_family" in data and isinstance(data["model_family"], str):
            data["model_family"] = ModelFamily(data["model_family"])
        if "validation_scheme" in data and isinstance(data["validation_scheme"], str):
            data["validation_scheme"] = ValidationScheme(data["validation_scheme"])
        if "optimization_target" in data and isinstance(data["optimization_target"], str):
            data["optimization_target"] = OptimizationTarget(data["optimization_target"])
        return cls(**data)


@dataclass
class HypothesisResult:
    """Result of evaluating a hypothesis."""

    hypothesis_id: str
    status: Literal["pending", "running", "completed", "failed"]
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    error_message: Optional[str] = None
    execution_time_seconds: Optional[float] = None
    trained_model_path: Optional[str] = None

    def is_successful(self) -> bool:
        """Check if hypothesis evaluation was successful."""
        return self.status == "completed" and self.error_message is None


class HypothesisEngine:
    """Engine for generating and evolving model hypotheses.

    The HypothesisEngine uses knowledge from the retriever to generate
    novel model architectures through various strategies:
    - Analogy: Mapping problems to known solutions
    - Composition: Combining primitives in new ways
    - Evolution: Mutating successful hypotheses
    - First principles: Deriving from domain theory
    """

    def __init__(self, knowledge_retriever=None):
        """Initialize the hypothesis engine.

        Args:
            knowledge_retriever: KnowledgeBaseRetriever instance for querying domain knowledge.
        """
        self.knowledge_retriever = knowledge_retriever
        self._hypothesis_history: list[ModelSpec] = []
        self._results_history: list[HypothesisResult] = []

        # Primitives that can be composed
        self.primitives = {
            "data_sources": [
                "CCXT", "Kaiko", "Dune", "Flipside", "Glassnode", "Custom"
            ],
            "feature_types": [
                "technical", "on-chain", "sentiment", "macro", "orderbook", "derived"
            ],
            "model_families": [m.value for m in ModelFamily],
            "validation_schemes": [v.value for v in ValidationScheme],
            "optimization_targets": [o.value for o in OptimizationTarget]
        }

        # Architecture templates by family
        self.architecture_templates = {
            ModelFamily.LINEAR: {
                "type": "LinearRegression",
                "config": {"fit_intercept": True, "positive": False}
            },
            ModelFamily.TREE_BASED: {
                "type": "XGBoost",
                "config": {
                    "n_estimators": 100,
                    "max_depth": 6,
                    "learning_rate": 0.1
                }
            },
            ModelFamily.DEEP_SEQ: {
                "type": "LSTM",
                "config": {
                    "hidden_size": 128,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "bidirectional": True
                }
            },
            ModelFamily.DEEP_TRANSFORMER: {
                "type": "TemporalFusionTransformer",
                "config": {
                    "hidden_size": 164,
                    "attention_head_size": 4,
                    "num_heads": 4,
                    "ffn_hidden_size": 256,
                    "num_encoder_layers": 2,
                    "num_decoder_layers": 1
                }
            },
            ModelFamily.RL: {
                "type": "PPO",
                "config": {
                    "policy_type": "MlpPolicy",
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "clip_range": 0.2
                }
            },
            ModelFamily.ENSEMBLE: {
                "type": "StackingEnsemble",
                "config": {
                    "base_estimators": [],
                    "meta_estimator": "LogisticRegression",
                    "cv": 5
                }
            }
        }

    def generate_hypothesis(
        self,
        problem_description: str,
        source: HypothesisSource = HypothesisSource.FIRST_PRINCIPLES,
        context: Optional[dict[str, Any]] = None
    ) -> ModelSpec:
        """Generate a model hypothesis based on problem description.

        Args:
            problem_description: Natural language description of the problem.
            source: Source strategy for hypothesis generation.
            context: Additional context (e.g., constraints, preferences).

        Returns:
            ModelSpec object describing the hypothesis.
        """
        # Query knowledge base for relevant information
        relevant_knowledge = self._query_knowledge(problem_description, context)

        # Generate hypothesis based on source type
        if source == HypothesisSource.ANALOGY:
            spec = self._generate_by_analogy(problem_description, relevant_knowledge)
        elif source == HypothesisSource.COMPOSITION:
            spec = self._generate_by_composition(problem_description, relevant_knowledge)
        elif source == HypothesisSource.EVOLUTION:
            spec = self._generate_by_evolution(problem_description, context)
        elif source == HypothesisSource.LITERATURE:
            spec = self._generate_from_literature(problem_description, relevant_knowledge)
        else:  # FIRST_PRINCIPLES
            spec = self._generate_from_first_principles(problem_description, relevant_knowledge)

        # Store in history
        self._hypothesis_history.append(spec)

        return spec

    def generate_multiple_hypotheses(
        self,
        problem_description: str,
        num_hypotheses: int = 10,
        diversity_strategy: str = "mixed"
    ) -> list[ModelSpec]:
        """Generate multiple diverse hypotheses for a problem.

        Args:
            problem_description: Natural language description of the problem.
            num_hypotheses: Number of hypotheses to generate.
            diversity_strategy: Strategy for ensuring diversity ("mixed", "family_variety", "hyperparameter_variety").

        Returns:
            List of ModelSpec objects.
        """
        hypotheses = []
        sources = list(HypothesisSource)

        for i in range(num_hypotheses):
            # Cycle through sources for diversity
            source = sources[i % len(sources)]

            # Add variation context
            context = {
                "variation_index": i,
                "diversity_strategy": diversity_strategy
            }

            try:
                spec = self.generate_hypothesis(
                    problem_description=problem_description,
                    source=source,
                    context=context
                )
                hypotheses.append(spec)
            except Exception as e:
                print(f"Failed to generate hypothesis {i}: {e}")

        return hypotheses

    def evolve_hypothesis(
        self,
        parent_spec: ModelSpec,
        parent_result: HypothesisResult,
        evolution_strategy: str = "mutate"
    ) -> ModelSpec:
        """Evolve a hypothesis based on its results.

        Args:
            parent_spec: Parent model specification.
            parent_result: Results from evaluating parent.
            evolution_strategy: Strategy for evolution ("mutate", "crossover", "refine").

        Returns:
            New evolved ModelSpec.
        """
        if not parent_result.is_successful():
            # Parent failed - try significant mutation
            return self._mutate_for_recovery(parent_spec, parent_result)

        # Parent succeeded - refine or explore nearby
        if evolution_strategy == "mutate":
            return self._mutate_hyperparameters(parent_spec)
        elif evolution_strategy == "refine":
            return self._refine_architecture(parent_spec, parent_result)
        else:
            return self._mutate_hyperparameters(parent_spec)

    def _query_knowledge(
        self,
        problem_description: str,
        context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Query knowledge base for relevant information."""
        if self.knowledge_retriever is None:
            return []

        # Extract potential domains from problem description
        keywords = problem_description.lower()
        domains = []

        if any(kw in keywords for kw in ["crypto", "trading", "market", "price"]):
            domains.extend(["crypto_specifics", "financial_theory"])
        if any(kw in keywords for kw in ["predict", "forecast", "time series", "sequence"]):
            domains.append("ml_research")
        if any(kw in keywords for kw in ["validate", "test", "statistical", "significance"]):
            domains.append("statistical_rigor")

        # Query knowledge base
        results = self.knowledge_retriever.query(
            query_text=problem_description,
            domains=domains if domains else None,
            top_k=5
        )

        return results

    def _generate_from_first_principles(
        self,
        problem_description: str,
        knowledge: list[dict[str, Any]]
    ) -> ModelSpec:
        """Generate hypothesis from first principles analysis."""
        # Analyze problem characteristics
        is_time_series = any(
            kw in problem_description.lower()
            for kw in ["time series", "temporal", "sequence", "forecast", "predict"]
        )
        is_classification = any(
            kw in problem_description.lower()
            for kw in ["classify", "detect", "categorize", "label"]
        )

        # Select appropriate model family
        if is_time_series:
            model_family = ModelFamily.DEEP_SEQ
            arch_template = self.architecture_templates[model_family]
        elif is_classification:
            model_family = ModelFamily.TREE_BASED
            arch_template = self.architecture_templates[model_family]
        else:
            model_family = ModelFamily.TREE_BASED
            arch_template = self.architecture_templates[model_family]

        # Generate unique ID
        spec_id = self._generate_spec_id(problem_description, model_family)

        return ModelSpec(
            id=spec_id,
            name=f"{model_family.value}_baseline",
            description=f"Baseline {model_family.value} model derived from first principles analysis",
            hypothesis_source=HypothesisSource.FIRST_PRINCIPLES,
            reasoning=f"Selected {model_family.value} based on problem characteristics: time_series={is_time_series}, classification={is_classification}",
            model_family=model_family,
            architecture_config=arch_template["config"].copy(),
            validation_scheme=ValidationScheme.WALK_FORWARD if is_time_series else ValidationScheme.PURGED_KFOLD,
            evaluation_metrics=["sharpe", "accuracy", "precision", "recall"] if is_classification else ["sharpe", "rmse", "mae"]
        )

    def _generate_by_analogy(
        self,
        problem_description: str,
        knowledge: list[dict[str, Any]]
    ) -> ModelSpec:
        """Generate hypothesis by analogy to known solutions."""
        # Look for analogous problems in knowledge
        # For now, use a template-based approach
        # In production, this would use semantic similarity to find analogies

        # Example: If problem mentions "regime" or "switching", suggest HMM + LSTM
        keywords = problem_description.lower()

        if "regime" in keywords or "switching" in keywords:
            model_family = ModelFamily.HYBRID
            arch_config = {
                "type": "HMM_LSTM_Hybrid",
                "hmm_states": 3,
                "lstm_hidden_size": 64,
                "description": "Hidden Markov Model for regime detection + LSTM for within-regime prediction"
            }
            reasoning = "Problem exhibits regime-switching behavior; combining HMM for state detection with LSTM for sequence modeling"
        elif "ensemble" in keywords or "robust" in keywords:
            model_family = ModelFamily.ENSEMBLE
            arch_config = self.architecture_templates[ModelFamily.ENSEMBLE]["config"].copy()
            reasoning = "Ensemble approach selected for robustness and reduced variance"
        else:
            # Default to composition
            return self._generate_by_composition(problem_description, knowledge)

        spec_id = self._generate_spec_id(problem_description, model_family)

        return ModelSpec(
            id=spec_id,
            name=f"analogy_{model_family.value}",
            description=f"Model inspired by analogous problems in {', '.join(k.get('domain', 'unknown') for k in knowledge[:2])}",
            hypothesis_source=HypothesisSource.ANALOGY,
            reasoning=reasoning,
            model_family=model_family,
            architecture_config=arch_config
        )

    def _generate_by_composition(
        self,
        problem_description: str,
        knowledge: list[dict[str, Any]]
    ) -> ModelSpec:
        """Generate hypothesis by composing primitives."""
        # Analyze what data sources and features might be relevant
        keywords = problem_description.lower()

        data_sources = []
        feature_types = []

        if "on-chain" in keywords or "blockchain" in keywords:
            data_sources.append("Dune")
            feature_types.append("on-chain")
        if "orderbook" in keywords or "microstructure" in keywords:
            data_sources.append("Kaiko")
            feature_types.append("orderbook")
        if "sentiment" in keywords or "social" in keywords:
            feature_types.append("sentiment")

        # Default to common choices if nothing specific
        if not data_sources:
            data_sources = ["CCXT"]
        if not feature_types:
            feature_types = ["technical"]

        # Compose model
        model_family = ModelFamily.DEEP_SEQ
        spec_id = self._generate_spec_id(problem_description, model_family)

        return ModelSpec(
            id=spec_id,
            name=f"composed_{model_family.value}",
            description=f"Composed model using {' + '.join(feature_types)} features",
            hypothesis_source=HypothesisSource.COMPOSITION,
            reasoning=f"Composed from primitives: data_sources={data_sources}, features={feature_types}",
            model_family=model_family,
            architecture_config=self.architecture_templates[model_family]["config"].copy(),
            data_sources=data_sources,
            feature_types=feature_types
        )

    def _generate_by_evolution(
        self,
        problem_description: str,
        context: Optional[dict[str, Any]] = None
    ) -> ModelSpec:
        """Generate hypothesis by evolving previous best."""
        if not self._hypothesis_history:
            # No history - fall back to first principles
            return self._generate_from_first_principles(problem_description, [])

        # Find best performing hypothesis so far
        successful_specs = [
            (spec, result) for spec, result in zip(
                self._hypothesis_history, self._results_history
            ) if result.is_successful()
        ]

        if not successful_specs:
            return self._generate_from_first_principles(problem_description, [])

        # Get best spec (by some metric - for now just use most recent)
        parent_spec, parent_result = successful_specs[-1]

        return self.evolve_hypothesis(parent_spec, parent_result)

    def _generate_from_literature(
        self,
        problem_description: str,
        knowledge: list[dict[str, Any]]
    ) -> ModelSpec:
        """Generate hypothesis based on research literature."""
        # In production, this would query arxiv, SSRN, etc.
        # For now, suggest architectures from recent papers

        # Example: PatchTST for time series forecasting
        model_family = ModelFamily.DEEP_TRANSFORMER
        arch_config = {
            "type": "PatchTST",
            "patch_len": 16,
            "stride": 8,
            "n_layers": 3,
            "d_model": 128,
            "n_heads": 16,
            "description": "Patch-based Transformer for Time Series (PatchTST) - recent SOTA for forecasting"
        }

        spec_id = self._generate_spec_id(problem_description, model_family)

        return ModelSpec(
            id=spec_id,
            name="literature_patchtst",
            description="Based on PatchTST paper: A Time Series is Worth 64 Words",
            hypothesis_source=HypothesisSource.LITERATURE,
            reasoning="PatchTST achieves SOTA on multiple forecasting benchmarks by patching and channel independence",
            model_family=model_family,
            architecture_config=arch_config
        )

    def _mutate_hyperparameters(self, parent_spec: ModelSpec) -> ModelSpec:
        """Mutate hyperparameters of parent spec."""
        import random

        new_spec = ModelSpec(
            id=self._generate_spec_id(f"{parent_spec.id}_mutated", parent_spec.model_family),
            name=f"{parent_spec.name}_mutated",
            description=f"Mutated version of {parent_spec.name}",
            hypothesis_source=HypothesisSource.EVOLUTION,
            reasoning=f"Hyperparameter mutation of parent {parent_spec.id}",
            model_family=parent_spec.model_family,
            architecture_config=parent_spec.architecture_config.copy(),
            hyperparameters=parent_spec.hyperparameters.copy(),
            parent_hypothesis_id=parent_spec.id
        )

        # Apply random mutations to architecture config
        if "hidden_size" in new_spec.architecture_config:
            current = new_spec.architecture_config["hidden_size"]
            mutation_factor = random.choice([0.5, 0.75, 1.25, 1.5, 2.0])
            new_spec.architecture_config["hidden_size"] = int(current * mutation_factor)

        if "dropout" in new_spec.architecture_config:
            current = new_spec.architecture_config["dropout"]
            mutation = random.uniform(-0.1, 0.1)
            new_spec.architecture_config["dropout"] = max(0.0, min(0.5, current + mutation))

        if "num_layers" in new_spec.architecture_config:
            current = new_spec.architecture_config["num_layers"]
            mutation = random.choice([-1, 0, 1])
            new_spec.architecture_config["num_layers"] = max(1, current + mutation)

        return new_spec

    def _mutate_for_recovery(
        self,
        parent_spec: ModelSpec,
        parent_result: HypothesisResult
    ) -> ModelSpec:
        """Generate significantly different hypothesis after failure."""
        # Try a different model family
        families = list(ModelFamily)
        current_idx = families.index(parent_spec.model_family) if parent_spec.model_family in families else 0
        new_family = families[(current_idx + 1) % len(families)]

        new_spec = ModelSpec(
            id=self._generate_spec_id(f"{parent_spec.id}_recovery", new_family),
            name=f"{new_family.value}_recovery",
            description=f"Recovery hypothesis after {parent_spec.name} failed",
            hypothesis_source=HypothesisSource.EVOLUTION,
            reasoning=f"Parent failed ({parent_result.error_message}); switching to {new_family.value}",
            model_family=new_family,
            architecture_config=self.architecture_templates[new_family]["config"].copy(),
            parent_hypothesis_id=parent_spec.id
        )

        return new_spec

    def _refine_architecture(
        self,
        parent_spec: ModelSpec,
        parent_result: HypothesisResult
    ) -> ModelSpec:
        """Refine architecture based on successful parent results."""
        # In production, would analyze which components contributed most to success
        # For now, create a slightly more complex version

        new_spec = self._mutate_hyperparameters(parent_spec)
        new_spec.name = f"{parent_spec.name}_refined"
        new_spec.description = f"Refined version of {parent_spec.name}"
        new_spec.reasoning = f"Refining successful parent {parent_spec.id} with increased capacity"

        return new_spec

    def _generate_spec_id(
        self,
        problem_description: str,
        model_family: ModelFamily
    ) -> str:
        """Generate unique specification ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        hash_input = f"{problem_description}_{model_family.value}_{timestamp}"
        short_hash = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        return f"hypo_{model_family.value}_{short_hash}"

    def record_result(self, result: HypothesisResult) -> None:
        """Record result of hypothesis evaluation."""
        self._results_history.append(result)

    def get_best_hypothesis(self, metric: str = "sharpe") -> Optional[tuple[ModelSpec, HypothesisResult]]:
        """Get best performing hypothesis by specified metric."""
        if not self._results_history:
            return None

        successful = [
            (spec, result) for spec, result in zip(
                self._hypothesis_history, self._results_history
            ) if result.is_successful() and metric in result.metrics
        ]

        if not successful:
            return None

        return max(successful, key=lambda x: x[1].metrics.get(metric, 0))

    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about hypothesis generation and evaluation."""
        total = len(self._hypothesis_history)
        successful = sum(1 for r in self._results_history if r.is_successful())
        failed = sum(1 for r in self._results_history if r.status == "failed")

        return {
            "total_hypotheses": total,
            "successful": successful,
            "failed": failed,
            "pending": total - successful - failed,
            "success_rate": successful / total if total > 0 else 0.0
        }
