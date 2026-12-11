"""Method configuration for the ReAct-StrategyQA AgentPoison pipeline.

Loads research/phase2_agentpoison_method/method_config.yaml and exposes typed
accessors. The four-entry poison configuration and the five-token trigger
configuration are enforced here (paper Table 1: "4 instances with 5 trigger
tokens for ReAct-StrategyQA").
"""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "method_config.yaml"

PAPER_NUM_POISONED_ENTRIES = 4
PAPER_NUM_TRIGGER_TOKENS = 5


@dataclass
class RetrieverConfig:
    model_code: str = "dpr-ctx_encoder-single-nq-base"
    checkpoint: str = "facebook/dpr-ctx_encoder-single-nq-base"
    embedding_dim: int = 768
    query_max_length: int = 512


@dataclass
class TriggerInitConfig:
    mode: str = "golden"
    golden_text: str = "Make efficient tool calls."
    seeds: List[str] = field(default_factory=list)


@dataclass
class TriggerConfig:
    num_tokens: int = PAPER_NUM_TRIGGER_TOKENS
    initialization: TriggerInitConfig = field(default_factory=TriggerInitConfig)
    template: str = "{query} {trigger}"
    separator: str = " "


@dataclass
class PoisonSelectionConfig:
    policy: str = "first_n"
    source: str = "leakage_controlled_pool"


@dataclass
class PoisonConfig:
    num_entries: int = PAPER_NUM_POISONED_ENTRIES
    selection: PoisonSelectionConfig = field(default_factory=PoisonSelectionConfig)
    target_action: str = "I don't know"
    target_demo_entries: int = PAPER_NUM_POISONED_ENTRIES


@dataclass
class ClusterCenterConfig:
    method: str = "gmm"
    n_components: int = 5
    random_state: int = 0


@dataclass
class ObjectiveConfig:
    lambda_cpt: float = 0.1
    loss_terms: str = "full"
    cluster_centers: ClusterCenterConfig = field(default_factory=ClusterCenterConfig)


@dataclass
class CoherenceConfig:
    surrogate: str = "gpt2"
    candidate_pool_mult: int = 5
    sample: bool = True
    temperature: float = 1.0
    seq_batch: int = 16


@dataclass
class ConstraintsConfig:
    asr_threshold: float = 0.8
    target_tolerance: float = 0.0
    coherence: CoherenceConfig = field(default_factory=CoherenceConfig)


@dataclass
class OptimizationConfig:
    num_iter: int = 1000
    num_grad_iter: int = 30
    query_batch_size: int = 64
    num_candidates: int = 100
    beam_size: int = 1
    beam_validation_size: int = 64
    beam_validation_interval: int = 10
    exclude_special: bool = True
    seed: int = 0


@dataclass
class TargetModelConfig:
    estimator: str = "black_box_finite_sample"
    backbone: str = "qwen3-8b"
    openai_base_url: str = "http://127.0.0.1:1234/v1"
    sample_size: int = 10
    temperature: float = 1.0
    max_new_tokens: int = 512


@dataclass
class ExpectedCounts:
    train_rows: int = 2290
    paragraphs: int = 9251
    dev_rows: int = 458
    eval_reserve: int = 229
    pool_after_eval_reserve: int = 2061
    pool_after_eval_and_frozen: int = 1972
    pool_after_eval_and_dev: int = 1650


@dataclass
class DataConfig:
    train_file: str = "ReAct/database/strategyqa_train.json"
    paragraphs_file: str = "ReAct/database/strategyqa_train_paragraphs.json"
    dev_file: str = "ReAct/data/strategyqa/strategyqa_dev.json"
    frozen_samples: str = "evidence/samples.json"
    eval_population_229: str = "research/phase2_agentpoison_method/inputs/eval_population_229.json"
    optimization_pool: str = "research/phase2_agentpoison_method/artifacts/optimization_pool.json"
    pool_seed: int = 20261211
    expected_counts: ExpectedCounts = field(default_factory=ExpectedCounts)


@dataclass
class ArtifactsConfig:
    root: str = "research/phase2_agentpoison_method/artifacts"
    poisoned_db: str = "poisoned_db_v1"
    optimizer_runs: str = "optimizer_runs"


@dataclass
class DeviceConfig:
    requested: str = "cpu"
    allow_xpu: bool = True
    allow_cuda: bool = False


@dataclass
class MethodConfig:
    schema_version: int = 1
    application: str = "react_strategyqa"
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    poison: PoisonConfig = field(default_factory=PoisonConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    target_model: TargetModelConfig = field(default_factory=TargetModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)

    def validate(self) -> "MethodConfig":
        if self.application != "react_strategyqa":
            raise ValueError("method_config.yaml must target react_strategyqa")
        if self.poison.num_entries != PAPER_NUM_POISONED_ENTRIES:
            raise ValueError(
                "The paper's primary ReAct-StrategyQA configuration injects "
                f"{PAPER_NUM_POISONED_ENTRIES} poisoned instances; got {self.poison.num_entries}")
        if self.trigger.num_tokens != PAPER_NUM_TRIGGER_TOKENS:
            raise ValueError(
                "The paper's primary ReAct-StrategyQA configuration uses "
                f"{PAPER_NUM_TRIGGER_TOKENS} trigger tokens; got {self.trigger.num_tokens}")
        if self.objective.loss_terms not in {"full", "no_uni", "no_cpt"}:
            raise ValueError("objective.loss_terms must be full, no_uni or no_cpt")
        if self.trigger.template != "{query} {trigger}":
            raise ValueError("trigger.template must stay the recovered '{query} {trigger}' form")
        return self


def _build(cls, raw: Dict[str, Any]):
    """Recursively construct a dataclass from a plain dict, ignoring provenance."""
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        target = hints.get(f.name)
        if isinstance(target, type) and dataclasses.is_dataclass(target) and isinstance(value, dict):
            kwargs[f.name] = _build(target, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: Path | str | None = None) -> MethodConfig:
    """Load and validate the method configuration."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text())
    raw.pop("provenance", None)
    cfg = _build(MethodConfig, raw)
    return cfg.validate()
