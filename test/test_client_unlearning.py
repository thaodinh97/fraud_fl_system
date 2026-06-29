import numpy as np
import flwr as fl

from client.client import SISAXGBoostClient


def make_client(num_samples=12, num_features=4, num_shards=3):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(num_samples, num_features)).astype(np.float32)
    y = np.array([0, 1] * (num_samples // 2), dtype=np.int32)
    data = {
        "X_train_raw": X.copy(),
        "y_train_raw": y.copy(),
        "X_test": X[:6].copy(),
        "y_test": y[:6].copy(),
        "sample_ids_train": np.arange(100, 100 + num_samples),
        "bank_id": "unit-test-bank",
    }
    client = SISAXGBoostClient(data, num_shards=num_shards)
    client.params.update({"max_depth": 2, "eta": 0.2, "nthread": 1, "seed": 7})
    return client


def test_handle_batch_unlearning_removes_ids_from_correct_shards():
    client = make_client()
    forget_ids = [101, 106]
    before_lengths = [len(indices) for indices in client.shards_indices]
    affected_shards = {
        shard_id
        for shard_id, indices in enumerate(client.shards_indices)
        if any(forget_id in indices for forget_id in forget_ids)
    }

    summary = client.handle_batch_unlearning(forget_ids)

    assert summary["requested"] == 2
    assert summary["deleted"] == 2
    assert set(summary["affected_shards"]) == affected_shards
    for forget_id in forget_ids:
        assert all(forget_id not in indices for indices in client.shards_indices)

    for shard_id in affected_shards:
        assert len(client.shards_indices[shard_id]) == before_lengths[shard_id] - 1
        assert len(client.shards_X[shard_id]) == len(client.shards_indices[shard_id])
        assert len(client.shards_y[shard_id]) == len(client.shards_indices[shard_id])
        assert client.shard_models[shard_id] is not None


def test_unlearning_rebuilds_train_dmatrix_used_by_fit():
    """Regression test: before the fix, fit() still trained on stale train_dmatrix."""
    client = make_client()
    original_rows = client.train_dmatrix.num_row()

    summary = client.handle_batch_unlearning([100, 101, 102])

    assert summary["deleted"] == 3
    assert len(client.X_train) == original_rows - 3
    assert len(client.y_train) == original_rows - 3
    assert client.train_dmatrix.num_row() == original_rows - 3
    assert all(forget_id not in client.sample_ids_train for forget_id in [100, 101, 102])

    fit_res = client.fit(
        fl.common.FitIns(
            parameters=fl.common.Parameters(tensors=[b""], tensor_type="xgb.Booster"),
            config={},
        )
    )

    assert fit_res.num_examples == original_rows - 3