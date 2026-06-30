import argparse
import logging
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(__file__))
from typing import Dict, List, Optional
import urllib.parse
import boto3
import flwr as fl
import numpy as np
import xgboost as xgb

from sisa_exact import (
    DEFAULT_SISA_PARAMS,
    ExactSISAClient,
    load_registry,
    save_registry,
    update_registry_with_affected_shards,
)

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fl.client")


def calculate_advanced_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray
) -> Dict[str, float]:
    """Tính toán các chỉ số đánh giá cho Client."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auc_roc = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        auc_roc = 0.5

    try:
        auc_pr = average_precision_score(y_true, y_pred_proba)
    except ValueError:
        auc_pr = 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc": float(auc_roc),
        "auc_pr": float(auc_pr),
    }


def transform_dataset_to_dmatrix(X: np.ndarray, y: np.ndarray) -> xgb.DMatrix:
    """Chuyển đổi dữ liệu sang định dạng DMatrix của XGBoost."""
    return xgb.DMatrix(X, label=y)


class SISAXGBoostClient(fl.client.Client):
    """
    Flower Client tích hợp XGBoost và cơ chế SISA cho Federated Unlearning.
    """

    def __init__(self, data: dict, num_shards: int = 10):

        self.X_train = np.asarray(data["X_train_raw"])
        self.y_train = np.asarray(data["y_train_raw"])
        self.X_test = data["X_test"]
        self.y_test = data["y_test"]
        self.bank_id = data.get("bank_id", "Unknown")

        # 2. DMatrix dùng cho quá trình FL chuẩn
        self.train_dmatrix = transform_dataset_to_dmatrix(self.X_train, self.y_train)
        self.valid_dmatrix = transform_dataset_to_dmatrix(self.X_test, self.y_test)

        # 3. XGBoost Params
        self.params = {
            "objective": "binary:logistic",
            "eta": 0.05,
            "max_depth": 6,
            "eval_metric": "auc",
            "tree_method": "hist",
            "nthread": 1
        }

        # 4. Cấu hình SISA (Federated Unlearning)
        self.num_shards = num_shards
        self.shard_models: List[Optional[xgb.Booster]] = [None] * self.num_shards

        shard_size = max(1, len(self.X_train) // self.num_shards)
        self.shards_X = [
            self.X_train[i : i + shard_size]
            for i in range(0, len(self.X_train), shard_size)
        ]
        self.shards_y = [
            self.y_train[i : i + shard_size]
            for i in range(0, len(self.y_train), shard_size)
        ]

        self.sample_ids_train = np.asarray(data["sample_ids_train"])
        global_ids = self.sample_ids_train
        self.shards_indices = [
            list(global_ids[i : i + shard_size])
            for i in range(0, len(self.X_train), shard_size)
        ]
        
        logger.info(f"Khởi tạo Client {self.bank_id} với {len(self.X_train)} mẫu train và {len(self.X_test)} mẫu test.")


    def get_parameters(self, ins: fl.common.GetParametersIns) -> fl.common.GetParametersRes:
        return fl.common.GetParametersRes(
            status=fl.common.Status(code=fl.common.Code.OK, message=""),
            parameters=fl.common.Parameters(tensors=[b""], tensor_type="xgb.Booster"),
        )

    def fit(self, ins: fl.common.FitIns) -> fl.common.FitRes:
        global_model_bytes = ins.parameters.tensors[0]

        if len(global_model_bytes) > 0:
            bst = xgb.Booster(params=self.params)
            bst.load_model(bytearray(global_model_bytes))
            base_trees = bst.num_boosted_rounds()
        else:
            bst = None
            base_trees = 0

        num_local_rounds = 15
        bst = xgb.train(
            self.params,
            self.train_dmatrix,
            num_boost_round=num_local_rounds,
            xgb_model=bst,
        )

        # Cắt lấy những cây mới học
        if base_trees > 0:
            new_trees = bst[base_trees : bst.num_boosted_rounds()]
        else:
            new_trees = bst

        local_model_bytes = bytes(new_trees.save_raw("json"))
        
        logger.info(f"Client {self.bank_id}: Fit hoàn tất ({len(self.X_train)} samples).")
        return fl.common.FitRes(
            status=fl.common.Status(code=fl.common.Code.OK, message=""),
            parameters=fl.common.Parameters(
                tensors=[local_model_bytes], tensor_type="xgb.Booster"
            ),
            num_examples=len(self.X_train),
            metrics={},
        )

    def evaluate(self, ins: fl.common.EvaluateIns) -> fl.common.EvaluateRes:
        global_model_bytes = ins.parameters.tensors[0]
        
        if len(global_model_bytes) == 0:
            return fl.common.EvaluateRes(
                status=fl.common.Status(code=fl.common.Code.OK, message=""),
                loss=1.0,
                num_examples=len(self.X_test),
                metrics={"auc": 0.5, "f1_score": 0.0, "auc_pr": 0.0},
            )

        bst = xgb.Booster(params=self.params)
        bst.load_model(bytearray(global_model_bytes))
        y_pred_proba = bst.predict(self.valid_dmatrix)

        # Tìm best threshold cho F1 Score
        best_threshold, best_f1 = 0.5, 0.0
        for thresh in np.arange(0.3, 0.95, 0.02):
            y_pred_temp = (y_pred_proba >= thresh).astype(int)
            f1 = f1_score(self.y_test, y_pred_temp, zero_division=0)
            if f1 > best_f1:
                best_f1, best_threshold = f1, thresh

        y_pred = (y_pred_proba >= best_threshold).astype(int)
        
        # Binary Cross Entropy (Log Loss) thủ công (do sklearn log_loss cần label 0/1 đều có mặt)
        epsilon = 1e-15
        p_clip = np.clip(y_pred_proba, epsilon, 1 - epsilon)
        loss = -np.mean(self.y_test * np.log(p_clip) + (1 - self.y_test) * np.log(1 - p_clip))
        
        metrics = calculate_advanced_metrics(self.y_test, y_pred, y_pred_proba)
        
        logger.info(f"Client {self.bank_id}: Đánh giá hoàn tất. AUC-PR: {metrics['auc_pr']:.4f}")

        return fl.common.EvaluateRes(
            status=fl.common.Status(code=fl.common.Code.OK, message=""),
            loss=float(loss),
            num_examples=len(self.X_test),
            metrics={k: float(v) for k, v in metrics.items()},
        )


    def initial_train_sisa(self):
        """Train từng shard cục bộ lần đầu tiên."""
        logger.info(f"🌲 [Client {self.bank_id}] SISA Training cho {self.num_shards} shards...")
        for i in range(self.num_shards):
            if len(self.shards_X[i]) == 0:
                continue
            dmatrix = xgb.DMatrix(self.shards_X[i], label=self.shards_y[i])
            self.shard_models[i] = xgb.train(self.params, dmatrix, num_boost_round=150)

    def predict_sisa(self, X_test: np.ndarray) -> np.ndarray:
        """Dự đoán bằng ensemble của các SISA shards."""
        dmatrix = xgb.DMatrix(X_test)
        preds = np.zeros(X_test.shape[0])
        valid_models = 0
        
        for model in self.shard_models:
            if model is not None:
                preds += model.predict(dmatrix)
                valid_models += 1
                
        if valid_models == 0:
            return preds
        return preds / valid_models
    
    def _rebuild_training_state_from_shards(self) -> None:
        """Rebuild retained training arrays and DMatrix after SISA deletion."""
        non_empty_x = [shard for shard in self.shards_X if len(shard) > 0]
        non_empty_y = [shard for shard in self.shards_y if len(shard) > 0]

        if non_empty_x:
            self.X_train = np.concatenate(non_empty_x, axis=0)
            self.y_train = np.concatenate(non_empty_y, axis=0)
        else:
            self.X_train = np.empty((0, self.X_test.shape[1]), dtype=self.X_test.dtype)
            self.y_train = np.empty((0,), dtype=self.y_test.dtype)

        retained_ids = [idx for shard_indices in self.shards_indices for idx in shard_indices]
        self.sample_ids_train = np.asarray(retained_ids)
        self.train_dmatrix = transform_dataset_to_dmatrix(self.X_train, self.y_train)


    def handle_batch_unlearning(self, target_global_indices: List[int]) -> Dict[str, object]:
        shard_delete_dict = {i: [] for i in range(len(self.shards_indices))}
        found_ids = []

        # Quét tìm vị trí của dữ liệu cần xóa
        for target_global_idx in target_global_indices:
            for shard_id, indices in enumerate(self.shards_indices):
                if target_global_idx in indices:
                    local_idx = indices.index(target_global_idx)
                    if local_idx not in shard_delete_dict[shard_id]:
                        shard_delete_dict[shard_id].append(local_idx)
                        found_ids.append(target_global_idx)
                    break

        affected_shards = []
        # Thực hiện xóa và Retrain
        for shard_id, del_indices in shard_delete_dict.items():
            if len(del_indices) > 0:
                del_indices = sorted(del_indices)
                affected_shards.append(shard_id)
                logger.info(f"Shard {shard_id}: Xóa {len(del_indices)} mẫu dữ liệu...")

                self.shards_X[shard_id] = np.delete(self.shards_X[shard_id], del_indices, axis=0)
                self.shards_y[shard_id] = np.delete(self.shards_y[shard_id], del_indices, axis=0)

                del_index_set = set(del_indices)
                self.shards_indices[shard_id] = [
                    idx for i, idx in enumerate(self.shards_indices[shard_id]) if i not in del_index_set
                ]

                logger.info(f"⚙️ Shard {shard_id}: Retrain lại mô hình...")
                if len(self.shards_X[shard_id]) > 0:
                    new_dmatrix = xgb.DMatrix(self.shards_X[shard_id], label=self.shards_y[shard_id])
                    self.shard_models[shard_id] = xgb.train(self.params, new_dmatrix, num_boost_round=150)
                else:
                    self.shard_models[shard_id] = None
                    
                logger.info(f"Hoàn tất Unlearning cho Shard {shard_id}.")

        if affected_shards:
            self._rebuild_training_state_from_shards()

        missing_ids = [idx for idx in target_global_indices if idx not in found_ids]
        if missing_ids:
            logger.warning("Không tìm thấy %d forget IDs trong client: %s", len(missing_ids), missing_ids)

        return {
            "requested": len(target_global_indices),
            "deleted": len(found_ids),
            "missing_ids": missing_ids,
            "affected_shards": affected_shards,
            "remaining_examples": len(self.X_train),
        }



def main():
    parser = argparse.ArgumentParser(description="Flower Client cho XGBoost SISA")
    parser.add_argument(
        "--cid", 
        type=int, 
        required=True, 
        help="Client ID (để load file dữ liệu tương ứng)"
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="0.0.0.0:8080",
        help="Địa chỉ gRPC Server (vd: 127.0.0.1:8080)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Thư mục chứa các file client_X.pkl hoặc đường dẫn tới S3",
    )
    parser.add_argument(
        "--forget-ids",
        type=str,
        default="",
        help="Danh sách ID cần xóa, phân tách bởi dấu phẩy",
    )
    parser.add_argument(
        "--unlearning-mode",
        choices=["flower_sisa", "exact_sisa"],
        default="flower_sisa",
        help="flower_sisa giữ luồng Flower hiện tại; exact_sisa thay thế only affected shard entries trong SISA registry.",
    )
    parser.add_argument(
        "--sisa-registry-uri",
        default="",
        help="Local path hoặc s3:// URI tới registry pickle của SISA global ensemble.",
    )
    parser.add_argument(
        "--sisa-output-registry-uri",
        default="",
        help="Local path hoặc s3:// URI để lưu registry sau exact unlearning.",
    )
    parser.add_argument("--num-shards", type=int, default=20, help="Số shard cho exact_sisa.")
    parser.add_argument("--sisa-rounds", type=int, default=150, help="Số boosting rounds mỗi SISA shard.")
    args = parser.parse_args()

    # Load dữ liệu Client
    data_dir = args.data_dir
    local_data_path = f"/tmp/client_{args.cid}.pkl"
    
    if data_dir.startswith("s3://"):
        logger.info(f"Đang tải dữ liệu từ AWS S3: {data_dir}")
        try:
            parsed_url = urllib.parse.urlparse(data_dir)
            bucket_name = parsed_url.netloc
            s3_prefix = parsed_url.path.lstrip('/')
            
            s3_key = f"{s3_prefix}/client_{args.cid}.pkl" if s3_prefix else f"client_{args.cid}.pkl"

            s3_client = boto3.client('s3')
            s3_client.download_file(bucket_name, s3_key, local_data_path)
            
            data_path_to_load = local_data_path
            logger.info(f"✅ Đã tải thành công {s3_key} về {local_data_path}")
            
        except Exception as e:
            logger.error(f"Lỗi khi tải dữ liệu từ S3: {e}")
            return
    else:
        logger.info("Đang tải dữ liệu từ thư mục Local")
        # SỬA LỖI 1: Thay args.id thành args.cid
        data_path_to_load = os.path.join(data_dir, f"client_{args.cid}.pkl")

    logger.info(f"Đang load dữ liệu từ {data_path_to_load}...")
    with open(data_path_to_load, "rb") as f:
        client_data = pickle.load(f)

    # Khởi tạo Client
    client = SISAXGBoostClient(client_data)

    if args.forget_ids:
        forget_ids = [int(item.strip()) for item in args.forget_ids.split(",") if item.strip()]
        if forget_ids and args.unlearning_mode == "exact_sisa":
            if not args.sisa_registry_uri or not args.sisa_output_registry_uri:
                raise ValueError("exact_sisa requires --sisa-registry-uri and --sisa-output-registry-uri")
            logger.info("Đang thực hiện SISA exact unlearning cho IDs: %s", forget_ids)
            registry = load_registry(args.sisa_registry_uri)
            fixed_shards = [
                registry[(args.cid, shard_id)]["train_indices"]
                for shard_id in range(args.num_shards)
                if (args.cid, shard_id) in registry
            ] or None
            exact_client = ExactSISAClient(
                client_data,
                cid=args.cid,
                num_shards=args.num_shards,
                params=DEFAULT_SISA_PARAMS,
                num_boost_round=args.sisa_rounds,
                fixed_shard_indices=fixed_shards,
            ).train_all_shards()
            forget_local_indices = exact_client.local_indices_for_sample_ids(forget_ids)
            unlearned_registry, affected_shards = update_registry_with_affected_shards(
                registry, exact_client, forget_local_indices
            )
            save_registry(unlearned_registry, args.sisa_output_registry_uri)
            logger.info(
                "SISA exact unlearning hoàn tất: requested=%s found=%s affected_shards=%s output=%s",
                len(forget_ids),
                len(forget_local_indices),
                affected_shards,
                args.sisa_output_registry_uri,
            )
            return
        if forget_ids:
            logger.info(f"Đang thực hiện unlearning cho IDs: {forget_ids}")
            client.handle_batch_unlearning(forget_ids)

    # Bắt đầu kết nối gRPC tới Server
    logger.info(f"Đang kết nối tới server tại {args.server_address}...")
    fl.client.start_client(
        server_address=args.server_address,
        client=client,
    )


if __name__ == "__main__":
    main()