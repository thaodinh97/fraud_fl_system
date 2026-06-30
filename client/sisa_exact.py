"""Production helpers for SISA-based exact unlearning with XGBoost.

The notebook implementation trained one XGBoost booster per ``(client_id, shard_id)``
and represented the global model as a weighted ensemble of shard boosters. This
module makes that method importable from the MLOps services instead of keeping it
only in a Kaggle notebook.
"""

from __future__ import annotations

import copy
import logging
import pickle
import urllib.parse
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import boto3
import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)
RegistryKey = Tuple[int, int]
RegistryEntry = Dict[str, object]
SISARegistry = Dict[RegistryKey, RegistryEntry]


DEFAULT_SISA_PARAMS = {
    "objective": "binary:logistic",
    "eta": 0.05,
    "max_depth": 12,
    "eval_metric": "auc",
    "tree_method": "hist",
    "seed": 42,
    "random_state": 42,
    "nthread": 1,
}


def booster_to_bytes(booster: Optional[xgb.Booster]) -> bytes:
    """Serialize an XGBoost booster; empty shards are encoded as ``b''``."""
    if booster is None:
        return b""
    return bytes(booster.save_raw("json"))


def bytes_to_booster(model_bytes: Optional[bytes], params: Optional[Mapping] = None) -> Optional[xgb.Booster]:
    """Deserialize an XGBoost booster from JSON bytes."""
    if model_bytes is None or len(model_bytes) == 0:
        return None
    booster = xgb.Booster(params=dict(params or {}))
    booster.load_model(bytearray(model_bytes))
    return booster


def make_shard_indices(n_samples: int, num_shards: int, seed: int = 42) -> List[np.ndarray]:
    """Create a deterministic shuffled shard assignment with exactly ``num_shards`` shards."""
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples, dtype=int)
    rng.shuffle(indices)
    return [idx.astype(int) for idx in np.array_split(indices, int(num_shards))]


def train_xgb_shard(
    X: np.ndarray,
    y: np.ndarray,
    params: Optional[Mapping] = None,
    num_boost_round: int = 150,
) -> Optional[xgb.Booster]:
    """Train one shard booster; return ``None`` for an empty shard."""
    if len(y) == 0:
        return None
    return xgb.train(
        params=dict(params or DEFAULT_SISA_PARAMS),
        dtrain=xgb.DMatrix(X, label=y),
        num_boost_round=int(num_boost_round),
        verbose_eval=False,
    )


@dataclass
class ExactSISAClient:
    """Client-side SISA exact unlearning state for one federated client."""

    data: Mapping[str, object]
    cid: int
    num_shards: int = 20
    params: Optional[Mapping] = None
    num_boost_round: int = 150
    shard_seed: int = 42
    fixed_shard_indices: Optional[Iterable[Iterable[int]]] = None

    def __post_init__(self) -> None:
        self.cid = int(self.cid)
        self.X_train = np.asarray(self.data["X_train_raw"])
        self.y_train = np.asarray(self.data["y_train_raw"])
        self.sample_ids_train = np.asarray(self.data["sample_ids_train"])
        self.bank_id = self.data.get("bank_id", f"client_{self.cid}")
        self.params = dict(self.params or DEFAULT_SISA_PARAMS)

        if self.fixed_shard_indices is None:
            self.shard_indices = make_shard_indices(
                len(self.y_train), int(self.num_shards), seed=int(self.shard_seed) + self.cid
            )
        else:
            self.shard_indices = [np.asarray(idx, dtype=int) for idx in self.fixed_shard_indices]
            self.num_shards = len(self.shard_indices)

        self.shard_models: List[Optional[xgb.Booster]] = [None] * len(self.shard_indices)

    def train_all_shards(self) -> "ExactSISAClient":
        """Train all shard boosters for original training or retrain-from-scratch."""
        for shard_id, local_indices in enumerate(self.shard_indices):
            self.shard_models[shard_id] = train_xgb_shard(
                self.X_train[local_indices],
                self.y_train[local_indices],
                params=self.params,
                num_boost_round=self.num_boost_round,
            )
        return self

    def local_indices_for_sample_ids(self, forget_ids: Iterable[int]) -> np.ndarray:
        """Map global TransactionID/sample IDs to local row indices for this client."""
        id_to_local = {int(sample_id): i for i, sample_id in enumerate(self.sample_ids_train)}
        return np.asarray([id_to_local[int(fid)] for fid in forget_ids if int(fid) in id_to_local], dtype=int)

    def affected_shards(self, forget_local_indices: Iterable[int]) -> List[int]:
        """Return shard IDs containing at least one forget local index."""
        forget_set = set(map(int, np.asarray(list(forget_local_indices), dtype=int)))
        return [
            shard_id
            for shard_id, local_indices in enumerate(self.shard_indices)
            if forget_set.intersection(set(map(int, local_indices)))
        ]

    def retrain_affected_shards_only(self, forget_local_indices: Iterable[int]) -> Tuple[List[int], SISARegistry]:
        """Remove forget rows and retrain only affected shard boosters."""
        forget_set = set(map(int, np.asarray(list(forget_local_indices), dtype=int)))
        affected = self.affected_shards(forget_set)
        updated: SISARegistry = {}

        for shard_id in affected:
            old_indices = self.shard_indices[shard_id]
            keep_indices = np.asarray([idx for idx in old_indices if int(idx) not in forget_set], dtype=int)
            self.shard_indices[shard_id] = keep_indices
            self.shard_models[shard_id] = train_xgb_shard(
                self.X_train[keep_indices],
                self.y_train[keep_indices],
                params=self.params,
                num_boost_round=self.num_boost_round,
            )
            updated[(self.cid, int(shard_id))] = self._registry_entry(shard_id)
            logger.info(
                "Exact SISA client %s shard %s: removed %s rows, retained %s rows",
                self.cid,
                shard_id,
                len(old_indices) - len(keep_indices),
                len(keep_indices),
            )

        return affected, updated

    def _registry_entry(self, shard_id: int) -> RegistryEntry:
        local_indices = np.asarray(self.shard_indices[shard_id], dtype=int)
        return {
            "model_bytes": booster_to_bytes(self.shard_models[shard_id]),
            "n_samples": int(len(local_indices)),
            "client_id": int(self.cid),
            "shard_id": int(shard_id),
            "train_indices": local_indices,
            "sample_ids": self.sample_ids_train[local_indices],
        }

    def export_registry_entries(self) -> SISARegistry:
        """Export all shard boosters to the global ensemble registry format."""
        return {(self.cid, int(shard_id)): self._registry_entry(shard_id) for shard_id in range(len(self.shard_indices))}


class SISAGlobalEnsemblePredictor:
    """Weighted global predictor over all shard boosters in a SISA registry."""

    def __init__(self, registry: Mapping[RegistryKey, RegistryEntry], params: Optional[Mapping] = None, weighted: bool = True):
        self.models: List[xgb.Booster] = []
        self.weights: List[float] = []
        for entry in registry.values():
            n_samples = float(entry.get("n_samples", 0))
            model_bytes = entry.get("model_bytes", b"")
            if n_samples <= 0 or not model_bytes:
                continue
            booster = bytes_to_booster(model_bytes, params=params)
            if booster is not None:
                self.models.append(booster)
                self.weights.append(n_samples if weighted else 1.0)
        self.weights = list(np.asarray(self.weights, dtype=float))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return weighted-average fraud probabilities from all available shard boosters."""
        if len(X) == 0:
            return np.array([])
        if not self.models or float(np.sum(self.weights)) <= 0:
            return np.full(len(X), 0.5)
        dmatrix = xgb.DMatrix(X)
        weighted_sum = np.zeros(len(X), dtype=float)
        for booster, weight in zip(self.models, self.weights):
            weighted_sum += float(weight) * booster.predict(dmatrix)
        return np.nan_to_num(weighted_sum / float(np.sum(self.weights)), nan=0.5, posinf=1.0, neginf=0.0)


def update_registry_with_affected_shards(
    original_registry: Mapping[RegistryKey, RegistryEntry],
    target_client: ExactSISAClient,
    forget_local_indices: Iterable[int],
) -> Tuple[SISARegistry, List[int]]:
    """Copy the global registry and replace only affected target-client shard entries."""
    unlearned_registry: SISARegistry = copy.deepcopy(dict(original_registry))
    affected_shards, updated_entries = target_client.retrain_affected_shards_only(forget_local_indices)
    unlearned_registry.update(updated_entries)
    return unlearned_registry, affected_shards


def save_registry(registry: Mapping[RegistryKey, RegistryEntry], uri: str) -> str:
    """Persist a SISA registry to a local path or S3 URI."""
    payload = pickle.dumps(dict(registry))
    if uri.startswith("s3://"):
        parsed = urllib.parse.urlparse(uri)
        boto3.client("s3").put_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"), Body=payload)
    else:
        with open(uri, "wb") as f:
            f.write(payload)
    return uri


def load_registry(uri: str) -> SISARegistry:
    """Load a SISA registry from a local path or S3 URI."""
    if uri.startswith("s3://"):
        parsed = urllib.parse.urlparse(uri)
        obj = boto3.client("s3").get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return pickle.loads(obj["Body"].read())
    with open(uri, "rb") as f:
        return pickle.load(f)
