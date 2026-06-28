import argparse
import logging
import os
import time
from typing import Optional, Dict, List, Tuple, Union
import flwr as fl
import numpy as np
import xgboost as xgb
from flwr.common import Parameters, Scalar
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedXgbBagging
import boto3
import urllib.parse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fl.server")
DEFAULT_CONFIG = {
    "server_address": "0.0.0.0:8080",
    "num_rounds": 60,
    "num_clients": 10,
    "fraction_fit": 0.8,
    "fraction_evaluate": 0.8,
    "patience": 15,
    "monitor_metric": "auc_pr",
    "model_save_dir": "artifacts",
    "model_filename": "round_005_global_model.json",
    "num_cpus_per_client": 2,
    "num_gpus_per_client": 0,
}

def calculate_advanced_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray, 
) -> Dict[str, float]:
    accuracy  = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
 
    try:
        auc_roc = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        auc_roc = 0.5
 
    try:
        auc_pr = average_precision_score(y_true, y_pred_proba)
    except ValueError:
        auc_pr = 0.0
 
    return {
        "accuracy":  float(accuracy),
        "precision": float(precision),
        "recall":    float(recall),
        "f1_score":  float(f1),
        "auc":       float(auc_roc),
        "auc_pr":    float(auc_pr),
    }

def aggregate_metrics( 
        metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, float]:
    if not metrics:
        return {}
    
    total_examples = sum(n for n, _ in metrics)
    keys = ["auc", "auc_pr", "f1_score", "precision", "recall", "accuracy"]
    aggregated: Dict[str, float] = {}
    for k in keys:
        aggregated[k] = sum(n * m.get(k, 0.0) for n, m in metrics) / total_examples
    logger.info(
        "\n%s\nROUND EVALUATION (weighted avg across %d clients)\n"
        "  AUC-ROC   : %.4f\n  AUC-PR    : %.4f\n  F1        : %.4f\n"
        "  Precision : %.4f\n  Recall    : %.4f\n%s",
        "=" * 50,
        len(metrics),
        aggregated["auc"],
        aggregated["auc_pr"],
        aggregated["f1_score"],
        aggregated["precision"],
        aggregated["recall"],
        "=" * 50,
    )
    return aggregated

def save_model(model_bytes: bytes, save_dir: str, filename: str) -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "wb") as f:
        f.write(model_bytes)
    logger.info("Global model saved → %s (%d bytes)", path, len(model_bytes))
    bucket_name = "dacn-fraud-detection-data"
    s3_key = f"models/{filename}"

    try:
        s3_client = boto3.client('s3')
        s3_client.upload_file(path, bucket_name, s3_key)
        logger.info(f"Global model uploaded to S3: s3://{bucket_name}/{s3_key}")
    except Exception as e:
        logger.error(f"Upload model lên S3 thất bại: {e}")

    return path

def load_model(path: str)-> bytes:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    
    with open(path, "rb") as f:
        model_bytes = f.read()

    logger.info("📂 Global model loaded ← %s (%d bytes)", path, len(model_bytes))
    return model_bytes

def download_latest_model_from_s3(save_dir: str, filename: str) -> Optional[str]:
    """Tải global model mới nhất từ S3 về để tiếp tục quá trình FL"""
    bucket_name = "dacn-fraud-detection-data" # Thay bằng tên bucket của bạn
    s3_key = f"models/{filename}"
    
    os.makedirs(save_dir, exist_ok=True)
    local_path = os.path.join(save_dir, filename)
    
    s3_client = boto3.client('s3')
    try:
        s3_client.download_file(bucket_name, s3_key, local_path)
        logger.info(f"☁️ Đã tải thành công model mới nhất từ S3: s3://{bucket_name}/{s3_key}")
        return local_path
    except Exception as e:
        logger.warning(f"⚠️ Không tìm thấy model cũ trên S3 (hoặc lỗi tải). Sẽ bắt đầu huấn luyện từ đầu. Chi tiết: {e}")
        return None
 
def evaluate_global_model(
    model_bytes: bytes,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:

    if len(model_bytes) == 0 or len(X) == 0:
        logger.warning("evaluate_global_model: empty model or dataset — skipping.")
        return {}
 
    bst = xgb.Booster()
    bst.load_model(bytearray(model_bytes))
    proba = bst.predict(xgb.DMatrix(X))
    pred  = (proba >= threshold).astype(int)
    return calculate_advanced_metrics(y, pred, proba)

class EarlyStoppingFedXgbBagging(FedXgbBagging):
    """
    FedXgbBagging extended with:
      • Early stopping based on a monitored metric (default: auc_pr).
      • Per-round metric history for post-hoc analysis.
    """
 
    def __init__(
        self,
        patience: int = 15,
        monitor_metric: str = "auc_pr",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.patience        = patience
        self.monitor_metric  = monitor_metric
        self.best_score      = 0.0
        self.wait            = 0
        self.history: List[Dict] = []
 
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
 
        agg_loss, agg_metrics = super().aggregate_evaluate(server_round, results, failures)
 
        if agg_metrics and self.monitor_metric in agg_metrics:
            record = {"round": server_round, **agg_metrics}
            self.history.append(record)
            current = float(agg_metrics[self.monitor_metric])
 
            if current > self.best_score:
                self.best_score = current
                self.wait = 0
                logger.info(
                    "🌟 [EarlyStopping] Round %d — improved! Best %s = %.4f",
                    server_round, self.monitor_metric, self.best_score,
                )
            else:
                self.wait += 1
                logger.info(
                    "⚠️  [EarlyStopping] Round %d — no improvement (%d/%d). Best = %.4f",
                    server_round, self.wait, self.patience, self.best_score,
                )
 
            if self.wait >= self.patience:
                logger.info(
                    "🛑 [EarlyStopping] Triggered at round %d — stopping.", server_round
                )
                raise InterruptedError("Early stopping triggered.")
 
        return agg_loss, agg_metrics

class BenchmarkStrategy(EarlyStoppingFedXgbBagging):
    """
    Extends EarlyStoppingFedXgbBagging to:
      • Cache the latest aggregated model bytes in memory.
      • Optionally auto-save after each successful aggregation round.
    """
 
    def __init__(
        self,
        model_save_dir: str = "artifacts",
        model_filename: str = "round_005_global_model.json",
        auto_save: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.global_model_bytes = b""
        self.model_save_dir  = model_save_dir
        self.model_filename  = model_filename
        self.auto_save       = auto_save
 
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.FitRes]],
        failures: List[Union[Tuple[ClientProxy, fl.common.FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
 
        agg_params, agg_metrics = super().aggregate_fit(server_round, results, failures)
 
        if agg_params is not None and len(agg_params.tensors) > 0:
            self.global_model_bytes = agg_params.tensors[0]
            logger.info(
                "📦 Round %d — model aggregated (%d bytes from %d clients).",
                server_round, len(self.global_model_bytes), len(results),
            )
            if self.auto_save and self.global_model_bytes:
                save_model(
                    self.global_model_bytes,
                    self.model_save_dir,
                    f"round_{server_round:03d}_{self.model_filename}",
                )
 
        return agg_params, agg_metrics
 
 
def build_strategy(cfg: dict, initial_model: bytes = b"") -> BenchmarkStrategy:
    """
    Construct the BenchmarkStrategy from a configuration dict.
 
    Args:
        cfg:           Configuration dict (see DEFAULT_CONFIG).
        initial_model: Optional pre-trained model bytes to seed training.
 
    Returns:
        Configured BenchmarkStrategy instance.
    """
    num_clients   = cfg["num_clients"]
    min_fit       = max(2, int(cfg["fraction_fit"] * num_clients))
    min_eval      = max(2, int(cfg["fraction_evaluate"] * num_clients))
 
    initial_parameters = fl.common.Parameters(
        tensors=[initial_model],
        tensor_type="xgb.Booster",
    )
 
    strategy = BenchmarkStrategy(
        # Persistence
        model_save_dir=cfg["model_save_dir"],
        model_filename=cfg["model_filename"],
        auto_save=True,
        # Early stopping
        patience=cfg["patience"],
        monitor_metric=cfg["monitor_metric"],
        # FedXgbBagging
        fraction_fit=cfg["fraction_fit"],
        fraction_evaluate=cfg["fraction_evaluate"],
        min_fit_clients=min_fit,
        min_evaluate_clients=min_eval,
        min_available_clients=num_clients,
        evaluate_metrics_aggregation_fn=aggregate_metrics,
        initial_parameters=initial_parameters,
        on_fit_config_fn=lambda rnd: {"server_round": rnd},
    )
    return strategy
 
 
 
def run_simulation(
    client_fn,
    cfg: dict = None,
    initial_model: bytes = b"",
) -> bytes:
    """
    Run a Flower FL simulation (in-process, no gRPC).
 
    Args:
        client_fn:     Flower client factory ``(cid: str) -> fl.client.Client``.
        cfg:           Config dict. Falls back to DEFAULT_CONFIG if None.
        initial_model: Optional seed model bytes.
 
    Returns:
        Final global model bytes after training.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG.copy()
 
    strategy = build_strategy(cfg, initial_model)
 
    logger.info(
        "🚀 Starting FL simulation | clients=%d rounds=%d patience=%d",
        cfg["num_clients"], cfg["num_rounds"], cfg["patience"],
    )
    t0 = time.time()
 
    try:
        fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=cfg["num_clients"],
            config=fl.server.ServerConfig(num_rounds=cfg["num_rounds"]),
            strategy=strategy,
            client_resources={
                "num_cpus": cfg["num_cpus_per_client"],
                "num_gpus": cfg["num_gpus_per_client"],
            },
        )
    except (InterruptedError, Exception) as exc:
        if "Early" not in str(exc) and "early" not in str(exc):
            logger.error("Simulation ended with error: %s", exc)
 
    elapsed = time.time() - t0
    logger.info("⏱️  Simulation finished in %.1f s", elapsed)
 
    # Persist final model
    if strategy.global_model_bytes:
        save_model(
            strategy.global_model_bytes,
            cfg["model_save_dir"],
            cfg["model_filename"],
        )
 
    return strategy.global_model_bytes
 
 
 
def run_grpc_server(cfg: dict = None, initial_model: bytes = b"") -> None:
    """
    Start a real Flower gRPC server.
    Clients connect from separate processes / machines.
 
    Args:
        cfg:           Config dict.
        initial_model: Optional seed model bytes.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG.copy()
 
    strategy = build_strategy(cfg, initial_model)
 
    logger.info(
        "Starting gRPC FL server at %s | rounds=%d clients=%d",
        cfg["server_address"], cfg["num_rounds"], cfg["num_clients"],
    )
 
    fl.server.start_server(
        server_address=cfg["server_address"],
        config=fl.server.ServerConfig(num_rounds=cfg["num_rounds"]),
        strategy=strategy,
    )
 
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fraud Detection — Flower FL Server (XGBoost + SISA)"
    )
    parser.add_argument(
        "--mode",
        choices=["grpc", "simulate"],
        default="grpc",
        help="'grpc' = real distributed server; 'simulate' = in-process simulation",
    )
    parser.add_argument("--address",    default=DEFAULT_CONFIG["server_address"])
    parser.add_argument("--rounds",     type=int, default=DEFAULT_CONFIG["num_rounds"])
    parser.add_argument("--clients",    type=int, default=DEFAULT_CONFIG["num_clients"])
    parser.add_argument("--patience",   type=int, default=DEFAULT_CONFIG["patience"])
    parser.add_argument("--save-dir",   default=DEFAULT_CONFIG["model_save_dir"])
    parser.add_argument(
        "--resume",
        default=None,
        metavar="PATH",
        help="Path to a saved model to resume training from",
    )
    return parser.parse_args()
 
 
def main() -> None:
    args = _parse_args()
 
    cfg = DEFAULT_CONFIG.copy()
    cfg.update({
        "server_address": args.address,
        "num_rounds":     args.rounds,
        "num_clients":    args.clients,
        "patience":       args.patience,
        "model_save_dir": args.save_dir,
    })
 
    initial_model = b""
    
    logger.info("Đang kiểm tra xem có model cũ trên S3 để resume không...")
    latest_model_path = download_latest_model_from_s3(cfg["model_save_dir"], cfg["model_filename"])
    
    if latest_model_path:
        initial_model = load_model(latest_model_path)
    elif args.resume:
        initial_model = load_model(args.resume)

 
    if args.mode == "grpc":
        run_grpc_server(cfg, initial_model)
    else:
        import pickle
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "client"))
        from client import SISAXGBoostClient  # noqa: F401
 
        def client_fn(cid: str) -> SISAXGBoostClient:
            with open(f"data/client_{cid}.pkl", "rb") as f:
                data = pickle.load(f)
            return SISAXGBoostClient(data)
 
        run_simulation(client_fn, cfg, initial_model)
 
 
if __name__ == "__main__":
    main()