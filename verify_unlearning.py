import argparse
import json
import os
import pickle
from typing import Dict, Optional
import boto3
import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
# Cấu hình
BUCKET_NAME = os.getenv("UNLEARN_BUCKET", "dacn-fraud-detection-data")
ORIGINAL_MODEL_KEY = os.getenv("ORIGINAL_MODEL_KEY", "models/original_global_model.json")
NEW_MODEL_KEY = os.getenv("NEW_MODEL_KEY", "models/round_005_global_model.json")
REFERENCE_MODEL_KEY = os.getenv("REFERENCE_MODEL_KEY", "models/retrain_reference_model.json")


def download_from_s3(key: str, local_path: str, bucket_name: str = BUCKET_NAME) -> str:
    print(f"📥 Đang tải s3://{bucket_name}/{key}...")
    boto3.client("s3").download_file(bucket_name, key, local_path)
    return local_path


def upload_to_s3(local_path: str, key: str, bucket_name: str = BUCKET_NAME) -> None:
    print(f"📤 Đang upload {local_path} lên s3://{bucket_name}/{key}...")
    boto3.client("s3").upload_file(local_path, bucket_name, key)


def load_booster(path: str) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def train_retrain_reference_model(
    X_retain: np.ndarray,
    y_retain: np.ndarray,
    num_boost_round: int = 150,
    params: Optional[Dict[str, object]] = None,
) -> xgb.Booster:
    """Train gold/reference model từ đầu trên retained data sau khi bỏ forget IDs."""
    train_params = {
        "objective": "binary:logistic",
        "eta": 0.05,
        "max_depth": 6,
        "eval_metric": "auc",
        "tree_method": "hist",
        "nthread": 1,
        "seed": 42,
    }
    if params:
        train_params.update(params)
    return xgb.train(train_params, xgb.DMatrix(X_retain, label=y_retain), num_boost_round=num_boost_round)


def compare_model_predictions(model_a: xgb.Booster, model_b: xgb.Booster, X: np.ndarray) -> Dict[str, float]:
    pred_a = model_a.predict(xgb.DMatrix(X))
    pred_b = model_b.predict(xgb.DMatrix(X))
    diff = np.abs(pred_a - pred_b)
    return {
        "mean_abs_diff": float(np.mean(diff)),
        "max_abs_diff": float(np.max(diff)),
    }


def compute_membership_inference_auc(
    model: xgb.Booster,
    X_member: np.ndarray,
    X_nonmember: np.ndarray,
) -> Dict[str, float]:
    """Score-based MIA: confidence cao hơn được xem là dấu hiệu sample từng là member."""
    member_scores = np.abs(model.predict(xgb.DMatrix(X_member)) - 0.5)
    nonmember_scores = np.abs(model.predict(xgb.DMatrix(X_nonmember)) - 0.5)
    y_true = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    scores = np.concatenate([member_scores, nonmember_scores])
    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:
        auc = 0.5
    return {
        "auc": float(auc),
        "member_confidence_mean": float(np.mean(member_scores)),
        "nonmember_confidence_mean": float(np.mean(nonmember_scores)),
        "member_count": int(len(member_scores)),
        "nonmember_count": int(len(nonmember_scores)),
    }


def _safe_log_loss(y_true: np.ndarray, pred: np.ndarray) -> float:
    labels = [0, 1]
    return float(log_loss(y_true, np.clip(pred, 1e-15, 1 - 1e-15), labels=labels))


def verify_unlearning(
    forget_ids: list[str],
    client_data_path: str,
    original_model_path: str = "original_model.json",
    new_model_path: str = "new_model.json",
    reference_model_path: str = "retrain_reference_model.json",
    use_s3: bool = True,
    upload_reference: bool = False,
) -> Dict[str, object]:
    if use_s3:
        download_from_s3(ORIGINAL_MODEL_KEY, original_model_path)
        download_from_s3(NEW_MODEL_KEY, new_model_path)

    bst_orig = load_booster(original_model_path)
    bst_new = load_booster(new_model_path)
    
    # 2. Load dữ liệu Client local để trích xuất Features của các ID đã xóa
    with open(client_data_path, "rb") as f:
        client_data = pickle.load(f)
        
    global_ids = np.asarray(client_data["sample_ids_train"])
    X_train_raw = np.asarray(client_data["X_train_raw"])
    y_train_raw = np.asarray(client_data["y_train_raw"])
    X_test = np.asarray(client_data.get("X_test", X_train_raw))

    forget_ints = [int(fid) for fid in forget_ids]
    forget_mask = np.isin(global_ids, forget_ints)
    retain_mask = ~forget_mask
    if not np.any(forget_mask):
        raise ValueError("Không tìm thấy Forget IDs trong tập dữ liệu này.")

    X_forget = X_train_raw[forget_mask]
    y_forget = y_train_raw[forget_mask]
    X_retain = X_train_raw[retain_mask]
    y_retain = y_train_raw[retain_mask]

    bst_ref = train_retrain_reference_model(X_retain, y_retain)
    bst_ref.save_model(reference_model_path)
    if upload_reference:
        upload_to_s3(reference_model_path, REFERENCE_MODEL_KEY)

    dmatrix_forget = xgb.DMatrix(X_forget)
    
    prob_orig = bst_orig.predict(dmatrix_forget)
    prob_new = bst_new.predict(dmatrix_forget)
    
    prob_ref = bst_ref.predict(dmatrix_forget)

    conf_orig = np.abs(prob_orig - 0.5)
    conf_new = np.abs(prob_new - 0.5)
    conf_ref = np.abs(prob_ref - 0.5)

    metrics = {
        "forget_count": int(len(X_forget)),
        "retain_count": int(len(X_retain)),
        "confidence": {
            "original_mean": float(np.mean(conf_orig)),
            "unlearned_mean": float(np.mean(conf_new)),
            "reference_mean": float(np.mean(conf_ref)),
            "unlearned_decreased_vs_original": bool(np.mean(conf_new) < np.mean(conf_orig)),
        },
        "forget_log_loss": {
            "original": _safe_log_loss(y_forget, prob_orig),
            "unlearned": _safe_log_loss(y_forget, prob_new),
            "reference": _safe_log_loss(y_forget, prob_ref),
        },
        "prediction_distance_to_reference": {
            "original": compare_model_predictions(bst_orig, bst_ref, X_forget),
            "unlearned": compare_model_predictions(bst_new, bst_ref, X_forget),
        },
        "membership_inference": {
            "original": compute_membership_inference_auc(bst_orig, X_forget, X_test),
            "unlearned": compute_membership_inference_auc(bst_new, X_forget, X_test),
            "reference": compute_membership_inference_auc(bst_ref, X_forget, X_test),
        },
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Verify federated unlearning against confidence, reference retrain, and MIA metrics.")
    parser.add_argument("--forget-ids", required=True, help="Danh sách ID cần verify, phân tách bởi dấu phẩy")
    parser.add_argument("--client-data-path", default="./data/client_0.pkl")
    parser.add_argument("--original-model-path", default="original_model.json")
    parser.add_argument("--new-model-path", default="new_model.json")
    parser.add_argument("--reference-model-path", default="retrain_reference_model.json")
    parser.add_argument("--no-s3", action="store_true", help="Không tải model từ S3; dùng file local")
    parser.add_argument("--upload-reference", action="store_true", help="Upload reference retrain model lên S3")
    args = parser.parse_args()

    verify_unlearning(
        forget_ids=[item.strip() for item in args.forget_ids.split(",") if item.strip()],
        client_data_path=args.client_data_path,
        original_model_path=args.original_model_path,
        new_model_path=args.new_model_path,
        reference_model_path=args.reference_model_path,
        use_s3=not args.no_s3,
        upload_reference=args.upload_reference,
    )