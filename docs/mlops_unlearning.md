# MLOps architecture for Federated Unlearning on AWS

This project deploys a fraud-detection federated learning system with:

- **Amazon ECR** for server/client/orchestrator container images.
- **Amazon ECS/Fargate** for the Flower server, Flower clients, and the unlearning orchestrator API.
- **Amazon S3** as the source of client datasets, global model artifacts, retrain-reference models, and verification reports.

## Runtime flow

1. The Flower server runs on ECS and saves aggregated global models after each round.
2. Saved global models are uploaded to S3 under `models/` by the server.
3. The FastAPI orchestrator exposes `POST /api/v1/unlearn` and starts an ECS client task with `--forget-ids`.
4. The client downloads its `client_<id>.pkl` data from S3, runs SISA unlearning locally, rebuilds the retained FL training matrix, and reconnects to the Flower server.
5. A post-unlearning verification job runs `verify_unlearning.py` to compare:
   - original model vs unlearned model confidence on forget samples,
   - unlearned model vs retrain-from-scratch reference model,
   - score-based membership inference attack AUC before/after unlearning.
6. Verification output should be persisted to S3 as an audit artifact together with the forget request ID, client ID, model version, and ECS task ARN.

## Recommended S3 layout

```text
s3://<bucket>/data/client_<cid>.pkl
s3://<bucket>/models/original_global_model.json
s3://<bucket>/models/round_<round>_global_model.json
s3://<bucket>/models/retrain_reference_model.json
s3://<bucket>/verification/unlearning/<request_id>/metrics.json
s3://<bucket>/verification/unlearning/<request_id>/manifest.json
```

## CI/CD checks before pushing images to ECR

Run the following checks before building and pushing the ECS images:

```bash
python -m pytest tests/test_client_unlearning.py tests/test_verify_unlearning.py
python -m py_compile client/client.py verify_unlearning.py orchestrator.py server/server.py
```

## Unlearning success gates

A production unlearning run should be marked successful only if all gates pass:

1. **Data gate**: every requested forget ID that belongs to the client is absent from `sample_ids_train`, SISA shard indices, and the rebuilt XGBoost `train_dmatrix`.
2. **Model gate**: the unlearned model is closer to the retrain-from-scratch reference model than the original model is on forget samples.
3. **Privacy gate**: membership inference AUC for forget samples decreases after unlearning or approaches the retrain-reference model's AUC.
4. **Utility gate**: retain/test AUC-PR and F1 stay within the agreed tolerance for fraud detection.
5. **Audit gate**: ECS task status, input forget IDs, source model version, output model version, and verification metrics are stored in S3.

## Practical AWS test run: choose valid `forget_ids` and trigger unlearning

Use this section when you want to test unlearning against the deployed ECS/ECR/S3 setup.
The orchestrator starts the ECS client task with `--cid`, `--server-address`, `--data-dir`, and `--forget-ids`; in this repo the API forwards data from `POST /api/v1/unlearn` to the `client-container` command and points the client at `s3://dacn-fraud-detection-data/data`.

### 1. Pick the target client first

A `forget_id` is only valid for the client whose `client_<cid>.pkl` contains that ID in `sample_ids_train`.
For example, if you call the orchestrator with `client_id=0`, choose IDs from:

```text
s3://dacn-fraud-detection-data/data/client_0.pkl
```

If you call it with `client_id=1`, choose IDs from:

```text
s3://dacn-fraud-detection-data/data/client_1.pkl
```

### 2. Download one client dataset from S3

```bash
export BUCKET=dacn-fraud-detection-data
export CID=0
aws s3 cp s3://${BUCKET}/data/client_${CID}.pkl /tmp/client_${CID}.pkl
```

### 3. List available `sample_ids_train` for that client

Run this locally after installing the project dependencies:

```bash
python - <<'PY'
import pickle
import numpy as np

CID = 0
path = f"/tmp/client_{CID}.pkl"
with open(path, "rb") as f:
    data = pickle.load(f)

sample_ids = np.asarray(data["sample_ids_train"])
y = np.asarray(data["y_train_raw"])
print(f"client={CID}")
print(f"train samples={len(sample_ids)}")
print(f"first 30 sample_ids_train={sample_ids[:30].tolist()}")
print(f"fraud label count={int((y == 1).sum())}")
print(f"non_fraud label count={int((y == 0).sum())}")
PY
```

### 4. Choose useful IDs for an unlearning test

For a better fraud-detection test, choose a mix of fraud and non-fraud examples, and make sure every ID comes from the same client file that you pass as `client_id`.
This snippet prints candidate IDs grouped by label:

```bash
python - <<'PY'
import pickle
import numpy as np

CID = 0
path = f"/tmp/client_{CID}.pkl"
with open(path, "rb") as f:
    data = pickle.load(f)

sample_ids = np.asarray(data["sample_ids_train"])
y = np.asarray(data["y_train_raw"])
fraud_ids = sample_ids[y == 1][:10].tolist()
non_fraud_ids = sample_ids[y == 0][:10].tolist()
print("fraud candidates:", fraud_ids)
print("non_fraud candidates:", non_fraud_ids)
print("example forget_ids:", (fraud_ids[:2] + non_fraud_ids[:2]))
PY
```

If an ID is not printed by the snippets above for that `CID`, do not use it for that client. It will be treated as missing and will not actually be removed from that client's retained training data.

### 5. Confirm an ID belongs to a specific client

Use this check before calling the API:

```bash
export CID=0
export FORGET_IDS="102,504,809"
python - <<'PY'
import os
import pickle
import numpy as np

cid = int(os.environ["CID"])
forget_ids = [int(x) for x in os.environ["FORGET_IDS"].split(",") if x]
with open(f"/tmp/client_{cid}.pkl", "rb") as f:
    data = pickle.load(f)

sample_ids = set(np.asarray(data["sample_ids_train"]).astype(int).tolist())
found = [x for x in forget_ids if x in sample_ids]
missing = [x for x in forget_ids if x not in sample_ids]
print({"client_id": cid, "found": found, "missing": missing})
if missing:
    raise SystemExit("Some forget_ids are not present in this client. Pick IDs from sample_ids_train for this CID.")
PY
```

### 6. Trigger unlearning through the deployed orchestrator

Replace `ORCH_URL` with the public URL or private reachable URL of the FastAPI orchestrator, and replace `SERVER_PUBLIC_IP` with the ECS Flower server IP reachable on port `8080`.
The orchestrator request body uses `client_id`, `server_ip`, and `forget_ids`.

```bash
export ORCH_URL="http://<orchestrator-host>:8000"
export SERVER_PUBLIC_IP="<flower-server-public-ip>"
export CID=0
export FORGET_IDS_JSON='["102", "504", "809"]'

curl -sS -X POST "${ORCH_URL}/api/v1/unlearn" \
  -H "Content-Type: application/json" \
  -d "{\"client_id\": ${CID}, \"server_ip\": \"${SERVER_PUBLIC_IP}\", \"forget_ids\": ${FORGET_IDS_JSON}}"
```

The response should include a `task_arn`. Save it for status polling and audit.

### 7. Poll the unlearning ECS task status

```bash
export TASK_ARN="<task-arn-from-post-response>"
curl -sS "${ORCH_URL}/api/v1/unlearn/status?task_arn=${TASK_ARN}"
```

You can also check ECS directly:

```bash
aws ecs describe-tasks \
  --cluster fraud-detection-fl-project-cluster \
  --tasks "${TASK_ARN}"
```

### 8. Inspect ECS/CloudWatch logs

The Terraform stack sends server and client logs to `/ecs/<project_name>`, and the container stream prefixes are `server` and `client`.
Use the exact project name that was applied in Terraform; the default naming in this repo is `fraud-detection-fl-project`.

```bash
aws logs tail /ecs/fraud-detection-fl-project --follow --since 30m
```

Look for client logs that show:

- `Đang thực hiện unlearning cho IDs: [...]`
- `Shard <n>: Xóa <k> mẫu dữ liệu...`
- `Hoàn tất Unlearning cho Shard <n>.`
- `Fit hoàn tất (<remaining> samples).`

The remaining sample count should be lower than the original client train count by the number of found forget IDs.

### 9. Verify the result with model-level and privacy metrics

After the server has produced a post-unlearning global model in S3, run:

```bash
export UNLEARN_BUCKET=dacn-fraud-detection-data
export ORIGINAL_MODEL_KEY=models/original_global_model.json
export NEW_MODEL_KEY=models/round_005_global_model.json
python verify_unlearning.py \
  --forget-ids "102,504,809" \
  --client-data-path /tmp/client_0.pkl \
  --upload-reference
```

The verification output is JSON. For a useful unlearning signal, inspect:

- `confidence.unlearned_decreased_vs_original`: whether the unlearned model is less confident on forget samples than the original model.
- `prediction_distance_to_reference`: the unlearned model should be closer to the retrain-from-scratch reference model than the original model.
- `membership_inference`: the unlearned model's MIA AUC should decrease or move closer to the reference model's MIA AUC.

### 10. Minimal pass/fail checklist

Mark the AWS unlearning test as passed only if all of these are true:

1. The chosen `forget_ids` are present in `sample_ids_train` for the exact `client_id` used in the request.
2. The orchestrator returns a `task_arn` for the ECS Fargate client task.
3. The ECS task reaches `STOPPED` with container `exitCode=0`.
4. CloudWatch logs show shard deletion and retraining for the requested IDs.
5. The next client `fit` log shows the reduced sample count.
6. `verify_unlearning.py` produces metrics for confidence, retrain-reference distance, and membership inference.
7. Verification metrics satisfy the agreed data/model/privacy/utility gates.

## SISA exact unlearning mode from the notebook

The Kaggle notebook's new method has been promoted into the MLOps code path as `client/sisa_exact.py` and can be invoked by the ECS client task with `--unlearning-mode exact_sisa`.

### What changes in exact mode

- The production artifact is a **SISA registry**: one serialized XGBoost booster per `(client_id, shard_id)` plus its retained sample IDs and sample count.
- The global predictor is a weighted ensemble over all non-empty shard boosters instead of a single fine-tuned global booster.
- An unlearning request maps `forget_ids` to local indices for the target client, retrains only affected shards, replaces those registry entries, and writes a new registry artifact.
- The old `flower_sisa` mode remains available for the current Flower/FedXgbBagging path.

### Orchestrator request for exact mode

```bash
curl -sS -X POST "${ORCH_URL}/api/v1/unlearn" \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": 0,
    "server_ip": "<flower-server-public-ip>",
    "forget_ids": ["102", "504", "809"],
    "unlearning_mode": "exact_sisa",
    "sisa_registry_uri": "s3://dacn-fraud-detection-data/models/sisa/original_registry.pkl",
    "sisa_output_registry_uri": "s3://dacn-fraud-detection-data/models/sisa/unlearn_requests/<request_id>/registry.pkl"
  }'
```

The ECS client will exit after writing `sisa_output_registry_uri`; it does not reconnect to the Flower server in `exact_sisa` mode because the exact method updates the ensemble registry directly.

### Direct local/S3 client command

```bash
python client/client.py \
  --cid 0 \
  --data-dir s3://dacn-fraud-detection-data/data \
  --forget-ids 102,504,809 \
  --unlearning-mode exact_sisa \
  --sisa-registry-uri s3://dacn-fraud-detection-data/models/sisa/original_registry.pkl \
  --sisa-output-registry-uri s3://dacn-fraud-detection-data/models/sisa/unlearn_requests/<request_id>/registry.pkl
```

### Artifact gate for production

For every `exact_sisa` request, store these fields in the audit manifest together with the verification metrics:

- `unlearning_mode=exact_sisa`
- source `sisa_registry_uri`
- output `sisa_output_registry_uri`
- target `client_id`
- requested/found/missing `forget_ids`
- affected shard IDs
- total retained samples per affected shard after retraining
