import boto3
import xgboost as xgb
import numpy as np
import pickle
import os

# Cấu hình
BUCKET_NAME = "dacn-fraud-detection-data" # Thay bằng tên bucket của bạn
ORIGINAL_MODEL_KEY = "models/original_global_model.json"
NEW_MODEL_KEY = "models/round_005_global_model.json" # Tên file model mới sinh ra sau khi unlearn

s3_client = boto3.client('s3')

def download_from_s3(key, local_path):
    print(f"📥 Đang tải {key} từ S3...")
    s3_client.download_file(BUCKET_NAME, key, local_path)

def verify_unlearning(forget_ids: list, client_data_path: str):
    # 1. Tải 2 phiên bản mô hình từ S3
    download_from_s3(ORIGINAL_MODEL_KEY, "original_model.json")
    download_from_s3(NEW_MODEL_KEY, "new_model.json")
    
    bst_orig = xgb.Booster()
    bst_orig.load_model("original_model.json")
    
    bst_new = xgb.Booster()
    bst_new.load_model("new_model.json")
    
    # 2. Load dữ liệu Client local để trích xuất Features của các ID đã xóa
    with open(client_data_path, "rb") as f:
        client_data = pickle.load(f)
        
    global_ids = list(client_data["sample_ids_train"])
    X_train_raw = client_data["X_train_raw"]
    y_train_raw = client_data["y_train_raw"]
    
    # Tìm index của các mẫu đã xóa
    forget_indices = [global_ids.index(int(fid)) for fid in forget_ids if int(fid) in global_ids]
    if not forget_indices:
        print("⚠️ Không tìm thấy Forget IDs trong tập dữ liệu này.")
        return
        
    X_forget = X_train_raw[forget_indices]
    y_forget = y_train_raw[forget_indices]
    dmatrix_forget = xgb.DMatrix(X_forget)
    
    # 3. Chạy dự đoán so sánh
    print(f"\n🔍 KẾT QUẢ KIỂM ĐỊNH UNLEARNING CHO {len(forget_indices)} MẪU DỮ LIỆU:")
    print("-" * 60)
    
    prob_orig = bst_orig.predict(dmatrix_forget)
    prob_new = bst_new.predict(dmatrix_forget)
    
    for i, true_label in enumerate(y_forget):
        # Tính độ tự tin (Confidence = khoảng cách từ xác suất đến 0.5)
        # Nếu model còn nhớ dữ liệu, nó sẽ rất tự tin (gần 1.0 hoặc gần 0.0)
        # Nếu đã quên, nó sẽ phân vân (gần 0.5)
        conf_orig = abs(prob_orig[i] - 0.5)
        conf_new = abs(prob_new[i] - 0.5)
        
        status = "✅ ĐÃ QUÊN (Confidence giảm)" if conf_new < conf_orig else "❌ CHƯA QUÊN"
        
        print(f"Mẫu {i+1} (True Label: {true_label}):")
        print(f"  - Original Model : Xác suất = {prob_orig[i]:.4f} | Độ tự tin = {conf_orig:.4f}")
        print(f"  - New Model      : Xác suất = {prob_new[i]:.4f} | Độ tự tin = {conf_new:.4f}")
        print(f"  -> {status}\n")

if __name__ == "__main__":
    # Test thử với các ID bạn đã dùng gọi API FastAPI
    test_forget_ids = ["102", "504", "809"] # Sửa thành ID thực tế của bạn
    verify_unlearning(
        forget_ids=test_forget_ids, 
        client_data_path="./data/client_0.pkl" # Trỏ đến file dữ liệu gốc trên máy bạn
    )