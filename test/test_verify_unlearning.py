import numpy as np

from verify_unlearning import (
    compute_membership_inference_auc,
    train_retrain_reference_model,
    compare_model_predictions,
)


def test_reference_model_and_membership_inference_metrics():
    rng = np.random.default_rng(11)
    X_retain = rng.normal(size=(30, 4)).astype(np.float32)
    y_retain = (X_retain[:, 0] + X_retain[:, 1] > 0).astype(np.int32)
    X_forget = rng.normal(loc=0.4, size=(8, 4)).astype(np.float32)
    y_forget = (X_forget[:, 0] + X_forget[:, 1] > 0).astype(np.int32)
    X_holdout = rng.normal(loc=-0.4, size=(8, 4)).astype(np.float32)

    reference = train_retrain_reference_model(
        X_retain,
        y_retain,
        num_boost_round=3,
        params={"max_depth": 2, "eta": 0.3, "objective": "binary:logistic", "eval_metric": "auc", "nthread": 1, "seed": 11},
    )

    comparison = compare_model_predictions(reference, reference, X_forget)
    assert comparison["mean_abs_diff"] == 0.0
    assert comparison["max_abs_diff"] == 0.0

    mia = compute_membership_inference_auc(reference, X_forget, X_holdout)
    assert 0.0 <= mia["auc"] <= 1.0
    assert mia["member_count"] == 8
    assert mia["nonmember_count"] == 8