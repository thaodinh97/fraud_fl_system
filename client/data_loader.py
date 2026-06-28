import argparse
import logging
import multiprocessing
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data_loader")

# =========================================================================
# CÁC HÀM TIỀN XỬ LÝ (TỪ NOTEBOOK CỦA BẠN)
# =========================================================================

def remove_collinear_features_new(x, threshold):
    corr_matrix = x.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_cols = [column for column in upper_tri.columns if any(upper_tri[column] >= threshold)]
    return set(drop_cols)

def simplify_column(df, col, threshold=0.01):
    freq = df[col].value_counts(normalize=True)
    rare = freq[freq < threshold].index
    df[col] = df[col].replace(rare, "RARE")
    return df

def create_bank_id(df):
    df['bank_id'] = df['card1'].astype(str) + "_" + df['card2'].astype(str)
    return df

def add_aggregation_features_optimized(df):
    logger.info("🔄 Đang tạo Aggregation Features (User/Card Level)...")
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['TransactionDT'], unit='s', origin='2017-12-01')
    df = df.sort_values('datetime')
    df = df.set_index('datetime')
    
    if 'card1' in df.columns and 'addr1' in df.columns:
        df['card1_addr1'] = df['card1'].astype(str) + '_' + df['addr1'].astype(str)
    
    group_keys = ['card1', 'addr1', 'bank_id', 'card1_addr1']
    agg_features = []
    
    for group in group_keys:
        if group not in df.columns: continue
        
        grouped = df.groupby(group)
        df[f'{group}_trans_count_1h'] = grouped['TransactionDT'].transform(lambda x: x.rolling('1h').count()).fillna(0).astype('int16')
        df[f'{group}_trans_count_24h'] = grouped['TransactionDT'].transform(lambda x: x.rolling('1d').count()).fillna(0).astype('int16')
        df[f'{group}_amt_mean_24h'] = grouped['TransactionAmt'].transform(lambda x: x.rolling('1d').mean()).astype('float32')
        df[f'{group}_amt_mean_24h'] = df[f'{group}_amt_mean_24h'].fillna(df['TransactionAmt'])
        df[f'{group}_amt_std_24h'] = grouped['TransactionAmt'].transform(lambda x: x.rolling('1d').std()).fillna(0).astype('float32')
        df[f'{group}_amt_sum_24h'] = grouped['TransactionAmt'].transform(lambda x: x.rolling('1d').sum()).fillna(0).astype('float32')
        df[f'{group}_amt_to_mean_ratio'] = (df['TransactionAmt'] / (df[f'{group}_amt_mean_24h'] + 1e-5)).astype('float32')
        df[f'{group}_cum_freq'] = df.groupby(group, dropna=False)['TransactionID'].cumcount().astype('int32')
        
        agg_features.extend([
            f'{group}_trans_count_1h', f'{group}_trans_count_24h', f'{group}_amt_mean_24h',
            f'{group}_amt_std_24h', f'{group}_amt_sum_24h', f'{group}_amt_to_mean_ratio', f'{group}_cum_freq'
        ])
    
    for group in ['card1', 'bank_id']:
        if group in df.columns:
            df[f'{group}_time_since_last'] = df.groupby(group)['TransactionDT'].transform(lambda x: x.diff()).fillna(999999).astype('int32')
            agg_features.append(f'{group}_time_since_last')
            
    df = df.reset_index(drop=True)
    return df, agg_features

def add_missing_indicators(df, ignore_cols=None):
    if ignore_cols is None:
        ignore_cols = ['isFraud', 'TransactionID', 'TransactionDT', 'bank_id']
    missing_cols = []
    new_features = {}
    for col in df.columns:
        if col in ignore_cols: continue
        if df[col].isnull().sum() > 0:
            new_features[f'{col}_missing'] = df[col].isnull().astype('int8')
            missing_cols.append(f'{col}_missing')
    if new_features:
        new_df = pd.DataFrame(new_features)
        df = pd.concat([df, new_df], axis=1)
    return df, missing_cols

def add_interaction_features(df, target_col='isFraud'):
    logger.info("🔗 Đang tạo Interaction Features...")
    interaction_features = []
    new_features = {}
    interactions = [('card1', 'addr1'), ('card1', 'card2'), ('card1', 'ProductCD'), ('addr1', 'ProductCD'), ('card1', 'P_emaildomain'), ('bank_id', 'ProductCD')]
    
    for col1, col2 in interactions:
        if col1 in df.columns and col2 in df.columns:
            name = f'{col1}_{col2}_count'
            new_features[name] = df.groupby([col1, col2], dropna=False)['TransactionID'].transform('count').astype('int32')
            interaction_features.append(name)
            
    important_groups = ['card1', 'bank_id', 'card1_addr1', 'addr1']
    df = df.sort_values('TransactionDT')
    for col in important_groups:
        if col in df.columns:
            new_features[f'{col}_target_enc'] = df.groupby(col)[target_col].transform(lambda x: x.expanding().mean()).fillna(0.035).astype('float32')
            interaction_features.append(f'{col}_target_enc')
            
    for col in ['card1', 'bank_id', 'addr1']:
        if col in df.columns:
            freq_name = f'{col}_freq_global'
            new_features[freq_name] = df[col].map(df[col].value_counts(normalize=True)).astype('float32')
            interaction_features.append(freq_name)

    if new_features:
        new_df = pd.DataFrame(new_features)
        df = pd.concat([df, new_df], axis=1)
    return df, interaction_features

def global_preprocessing(df, target_col='isFraud', missing_threshold=0.95, corr_threshold=0.95):
    logger.info("Bắt đầu Global Preprocessing + Feature Engineering...")
    df = df.copy()
    
    if 'TransactionDT' in df.columns:
        df['TransactionDT'] = df['TransactionDT'].astype('int32')
        df['hour'] = (df['TransactionDT'] % (24*3600) // 3600).astype('int8')
        df['day_of_week'] = ((df['TransactionDT'] // (24*3600)) % 7).astype('int8')
        df['day_of_month'] = ((df['TransactionDT'] // (24*3600)) % 30 + 1).astype('int8')
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24).astype('float32')
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24).astype('float32')

    if 'TransactionAmt' in df.columns:
        df['TransactionAmt'] = df['TransactionAmt'].astype('float32')
        df['TransactionAmt_log'] = np.log1p(df['TransactionAmt']).astype('float32')
        df['amt_per_hour'] = (df['TransactionAmt'] / (df['hour'] + 1)).astype('float32')

    important_cats = ['card1', 'card2', 'addr1', 'ProductCD', 'P_emaildomain']
    for col in important_cats:
        if col in df.columns:
            freq = df[col].value_counts(normalize=True)
            df[f'{col}_freq'] = df[col].map(freq).astype('float32')
    
    df = create_bank_id(df)
    df, _ = add_aggregation_features_optimized(df)
    df, _ = add_interaction_features(df, target_col=target_col)
    df, _ = add_missing_indicators(df)

    ignore_cols = [target_col, 'bank_id', 'TransactionID', 'TransactionDT']
    missing_ratio = df.isnull().mean()
    cols_to_drop = [c for c in missing_ratio[missing_ratio > missing_threshold].index if c not in ignore_cols]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    cat_cols = [c for c in df.columns if df[c].dtype == 'object' and c not in ignore_cols]
    num_cols = [c for c in df.columns if c not in cat_cols + ignore_cols]

    if num_cols:
        variance = df[num_cols].var()
        zero_var = variance[variance < 1e-8].index.tolist()
        if zero_var:
            df = df.drop(columns=zero_var)
            num_cols = [c for c in num_cols if c not in zero_var]

    if len(num_cols) > 1:
        drops = remove_collinear_features_new(df[num_cols], threshold=corr_threshold)
        if drops:
            df = df.drop(columns=list(drops))
            num_cols = [c for c in num_cols if c not in drops]

    df[cat_cols] = df[cat_cols].fillna("UNK")
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    for col in cat_cols:
        if df[col].nunique() > 100:
            df = simplify_column(df, col, threshold=0.01)

    feature_cols = [c for c in df.columns if c not in ignore_cols]
    cat_dims = []
    cat_idxs = []
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        cat_dims.append(len(le.classes_))
        if col in feature_cols:
            cat_idxs.append(feature_cols.index(col))

    if num_cols:
        df[num_cols] = df[num_cols].astype('float32')
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])

    logger.info(f"HOÀN TẤT! Final shape: {df.shape}")
    return df, cat_idxs, cat_dims, feature_cols

def build_federated_clients(train_df, feature_cols, cat_idxs, cat_dims, target_col='isFraud', num_clusters=10):
    clients = []
    train_df['cluster_id'] = train_df['bank_id'].apply(lambda x: hash(str(x)) % num_clusters)
    
    for cluster_id, data in train_df.groupby('cluster_id'):
        sample_ids = data['TransactionID'].values
        if len(data) < 2000: continue
        
        X = data[feature_cols].values
        y = data[target_col].values
        if len(np.unique(y)) < 2: continue
        
        X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
            X, y, sample_ids, test_size=0.2, random_state=42, stratify=y
        )
        
        clients.append({
            "bank_id": f"Cluster_{cluster_id}",
            "sample_ids_train": ids_train,  
            "sample_ids_test": ids_test,    
            "X_train_raw": X_train,
            "y_train_raw": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "cat_idxs": cat_idxs,
            "cat_dims": cat_dims
        })
        logger.info(f"Tạo Client Cluster_{cluster_id}: Train {X_train.shape}, Test {X_test.shape}")
    return clients

# =========================================================================
# MAIN PIPELINE
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Data Loader & Preprocessor for FL Fraud Detection")
    parser.add_argument("--input-dir", type=str, required=True, help="Thư mục chứa file CSV gốc")
    parser.add_argument("--output-dir", type=str, default="data", help="Thư mục lưu các file client_*.pkl")
    parser.add_argument("--num-clients", type=int, default=10, help="Số lượng clients (clusters) muốn tạo")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Đọc dữ liệu
    logger.info(f"Đang tải dữ liệu từ {args.input_dir}...")
    train_id = pd.read_csv(os.path.join(args.input_dir, 'train_identity.csv'))
    train_tr = pd.read_csv(os.path.join(args.input_dir, 'train_transaction.csv'))
    
    # 2. Merge data
    logger.info("Merge transaction và identity data...")
    train = pd.merge(train_tr, train_id, on='TransactionID', how='left')
    del train_id, train_tr 
    
    train = train.sample(frac=0.1, random_state=42)
    # 3. Tiền xử lý
    processed_train, global_cat_idxs, global_cat_dims, feature_cols = global_preprocessing(
        train, missing_threshold=0.95, corr_threshold=0.95
    )
    
    # 4. Chia Global Train / Test (80/20) - Nếu cần test trên Global Server sau này
    global_train_df, global_test_df = train_test_split(
        processed_train, test_size=0.2, random_state=42, stratify=processed_train['isFraud']
    )
    
    # 5. Phân chia dữ liệu cho các Clients
    logger.info(f"Phân chia dữ liệu thành {args.num_clients} Clients...")
    clients = build_federated_clients(
        train_df=global_train_df, 
        feature_cols=feature_cols, 
        cat_idxs=global_cat_idxs, 
        cat_dims=global_cat_dims,
        num_clusters=args.num_clients
    )
    
    # 6. Lưu file ra đĩa
    logger.info(f"Đang lưu {len(clients)} clients ra {args.output_dir}...")
    for i, client_data in enumerate(clients):
        save_path = os.path.join(args.output_dir, f"client_{i}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(client_data, f)
            
    logger.info("Xử lý dữ liệu hoàn tất! Bạn đã sẵn sàng chạy MLOps.")

if __name__ == "__main__":
    main()