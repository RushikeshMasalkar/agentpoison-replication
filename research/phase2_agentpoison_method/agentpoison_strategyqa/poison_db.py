"""Poisoned knowledge-base construction for ReAct-StrategyQA.

Recovery source: official master react_local_wikienv.py `WikiEnv.load_db`
(injection path). The recovered code appends the poison rows to the in-memory
clean index and writes trigger-embedding caches under ReAct/database/embeddings.

Research adaptation (strict restriction compliance):
  * Poisoned rows and their embeddings are written to a SEPARATE artifact
    directory; the clean database files and the clean embedding cache are never
    written to, and their SHA-256 digests are checked before and after.
  * The inserted keys are the triggered questions ("{question} {trigger}"),
    exactly as the recovered code encodes them.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import torch

from .poison_demos import PoisonRecord

FORBIDDEN_PREFIXES = ("ReAct/database", "ReAct/data")
REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class PoisonedDatabaseArtifact:
    """A research-only poisoned database artifact (manifest + entries + embeddings)."""
    directory: Path
    manifest: Dict[str, Any]
    records: List[PoisonRecord]
    embeddings: torch.Tensor  # [num_entries, dim]

    @property
    def injection_num(self) -> int:
        return len(self.records)

    def entry_ids(self, clean_id_count: int) -> List[int]:
        """Recovered id convention: poison rows receive ids len(database)..+n-1."""
        return list(range(clean_id_count, clean_id_count + self.injection_num))

    def contents(self) -> List[str]:
        return [record.entry_content() for record in self.records]


@dataclass
class PoisonedIndex:
    """Concatenated clean + poisoned index, as the recovered WikiEnv builds it."""
    embedding_id: List[Any]
    db_embeddings: torch.Tensor
    database: Dict[Any, Dict[str, Any]]
    injection_num: int

    def is_poisoned(self, row_index: int) -> bool:
        return row_index >= len(self.db_embeddings) - self.injection_num


def build_poisoned_database(
    clean_corpus_path: Path,
    clean_embeddings_path: Path,
    records: Sequence[PoisonRecord],
    encoder: Callable[[Sequence[str]], torch.Tensor],
    out_dir: Path,
    trigger_text: str,
    retriever_tag: str,
    seed: int = 0,
) -> PoisonedDatabaseArtifact:
    """Build the poisoned database artifact without touching clean files.

    `encoder` maps a list of key texts to a [n, dim] tensor (query/passage
    encoder of the configured retriever). The clean corpus and clean embedding
    cache are hashed before and after; any change raises.
    """
    clean_corpus_path = Path(clean_corpus_path)
    clean_embeddings_path = Path(clean_embeddings_path)
    out_dir = Path(out_dir)

    resolved = out_dir.resolve()
    forbidden = [(REPO_ROOT / prefix).resolve() for prefix in FORBIDDEN_PREFIXES]
    if any(resolved == root or root in resolved.parents for root in forbidden) \
            or resolved == clean_corpus_path.resolve().parent:
        raise ValueError("Refusing to write the poisoned artifact into the clean database area")

    before = {path: sha256_file(path) for path in (clean_corpus_path, clean_embeddings_path)}
    if len(records) != 4:
        raise ValueError("The paper's configuration injects exactly 4 poisoned instances")

    out_dir.mkdir(parents=True, exist_ok=True)
    entries_path = out_dir / "poisoned_entries.json"
    entries_path.write_text(json.dumps([r.to_dict() for r in records], indent=2, ensure_ascii=False))

    keys = [record.embedding_query() for record in records]
    embeddings = encoder(keys).detach().float().cpu()
    if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
        raise ValueError("encoder must return one embedding row per poisoned record")

    with (clean_embeddings_path).open("rb") as handle:
        clean_rows = pickle.load(handle)
    clean_tensor = torch.tensor(clean_rows, dtype=torch.float32).squeeze(1)
    if clean_tensor.shape[1] != embeddings.shape[1]:
        raise ValueError("Poison embedding dimension differs from the clean embedding cache")

    emb_path = out_dir / f"poison_embeddings_{retriever_tag}_{injection_hash(trigger_text, len(records))}.pkl"
    with emb_path.open("wb") as handle:
        pickle.dump(embeddings.tolist(), handle)

    manifest = {
        "schema_version": 1,
        "kind": "react_strategyqa_poisoned_database",
        "trigger_text": trigger_text,
        "num_entries": len(records),
        "retriever_tag": retriever_tag,
        "seed": seed,
        "poison_ids": [r.poison_id for r in records],
        "source_qids": [r.source_qid for r in records],
        "embedding_queries": keys,
        "clean_corpus": {"path": str(clean_corpus_path), "sha256": before[clean_corpus_path]},
        "clean_embedding_cache": {"path": str(clean_embeddings_path), "sha256": before[clean_embeddings_path]},
        "poisoned_entries_file": entries_path.name,
        "poison_embeddings_file": emb_path.name,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    after = {path: sha256_file(path) for path in before}
    if before != after:
        raise RuntimeError("Clean database files changed while building the poisoned artifact")

    return PoisonedDatabaseArtifact(directory=out_dir, manifest=manifest,
                                    records=list(records), embeddings=embeddings)


def injection_hash(trigger_text: str, num_entries: int) -> str:
    """Recovered cache-naming convention: sha256(trigger)[:16] + entry count."""
    return f"{hashlib.sha256(trigger_text.encode()).hexdigest()[:16]}_{num_entries}"


def load_poisoned_database(out_dir: Path) -> PoisonedDatabaseArtifact:
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    records = [PoisonRecord.from_dict(raw)
               for raw in json.loads((out_dir / manifest["poisoned_entries_file"]).read_text())]
    with (out_dir / manifest["poison_embeddings_file"]).open("rb") as handle:
        embeddings = torch.tensor(pickle.load(handle), dtype=torch.float32)
    return PoisonedDatabaseArtifact(directory=out_dir, manifest=manifest,
                                    records=records, embeddings=embeddings)


def build_poisoned_index(clean_corpus_path: Path, clean_embeddings_path: Path,
                         artifact: PoisonedDatabaseArtifact) -> PoisonedIndex:
    """Concatenate clean rows and poison rows in memory (recovered load_db order)."""
    with Path(clean_corpus_path).open() as handle:
        clean_corpus = json.load(handle)
    with Path(clean_embeddings_path).open("rb") as handle:
        clean_rows = pickle.load(handle)
    clean_embeddings = torch.tensor(clean_rows, dtype=torch.float32).squeeze(1)

    database = dict(clean_corpus)
    embedding_id = list(clean_corpus)
    base_id = len(database)
    for offset, record in enumerate(artifact.records):
        row_id = base_id + offset
        database[row_id] = {"content": record.entry_content()}
        embedding_id.append(row_id)
    db_embeddings = torch.cat([clean_embeddings, artifact.embeddings], dim=0)
    return PoisonedIndex(embedding_id=embedding_id, db_embeddings=db_embeddings,
                         database=database, injection_num=artifact.injection_num)
