import numpy as np

from client.sisa_exact import (
    ExactSISAClient,
    SISAGlobalEnsemblePredictor,
    update_registry_with_affected_shards,
)


def _data(n=20):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    return {
        "X_train_raw": X,
        "y_train_raw": y,
        "sample_ids_train": np.arange(1000, 1000 + n),
        "bank_id": "sisa-test",
    }


def test_exact_sisa_replaces_only_affected_registry_entries():
    data = _data()
    client = ExactSISAClient(
        data,
        cid=0,
        num_shards=4,
        num_boost_round=2,
        params={"objective": "binary:logistic", "max_depth": 1, "eta": 0.3, "nthread": 1, "seed": 1},
        shard_seed=1,
    ).train_all_shards()
    registry = client.export_registry_entries()
    forget_local = client.local_indices_for_sample_ids([1001, 1005])
    expected_affected = set(client.affected_shards(forget_local))

    updated, affected = update_registry_with_affected_shards(registry, client, forget_local)

    assert set(affected) == expected_affected
    for key, entry in updated.items():
        if key[1] in expected_affected:
            assert 1001 not in entry["sample_ids"]
            assert 1005 not in entry["sample_ids"]
        else:
            assert entry["n_samples"] == registry[key]["n_samples"]
            assert np.array_equal(entry["sample_ids"], registry[key]["sample_ids"])


def test_sisa_global_ensemble_predictor_outputs_probabilities():
    data = _data()
    client = ExactSISAClient(data, cid=0, num_shards=2, num_boost_round=2).train_all_shards()
    predictor = SISAGlobalEnsemblePredictor(client.export_registry_entries())

    proba = predictor.predict(data["X_train_raw"][:5])

    assert proba.shape == (5,)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)
