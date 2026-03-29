"""
====================================================================
  XEBIA — INSIDER THREAT DETECTION SYSTEM
  Dataset  : final_best_dataset.csv (707,926 rows, 994 users)
  Features : time_slot, day, logon, file, email, http, usb, downloads
  Split    : 70% train / 30% test (user-level)
  Models   : Isolation Forest + DBSCAN + Risk Composite (Ensemble)
  Output   : trained model saved to disk (joblib)
====================================================================
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
import warnings
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.metrics import classification_report, confusion_matrix
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATH — update if needed
# ─────────────────────────────────────────────
DATA_PATH = r"C:\Users\ujjwa\Desktop\insider threat detection\data\final_best_dataset.csv"
MODEL_DIR = "saved_model"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  1. LOAD & CLEAN
# ─────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print("  STEP 1 — Loading dataset")
    print(f"{'='*60}")
    df = pd.read_csv(path)
    before = len(df)
    df = df.dropna()
    print(f"  Loaded  : {before:,} rows")
    print(f"  After dropna : {len(df):,} rows")
    print(f"  Users   : {df['user'].nunique():,} unique users")
    print(f"  Columns : {list(df.columns)}")

    # Drop zero-variance columns
    zero_var = [c for c in df.select_dtypes(include=np.number).columns
                if df[c].std() == 0]
    if zero_var:
        print(f"  Dropped zero-variance: {zero_var}")
        df.drop(columns=zero_var, inplace=True)

    return df


# ─────────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse date
    df['date'] = pd.to_datetime(df['day'], format='%d-%m-%Y', dayfirst=True)
    df['dayofweek'] = df['date'].dt.dayofweek          # 0=Mon, 6=Sun
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

    # Time slot encoding
    slot_map = {'morning': 0, 'afternoon': 1, 'evening': 2, 'night': 3}
    df['time_slot_num'] = df['time_slot'].map(slot_map).fillna(0)

    # Off-hours flag: night or weekend
    df['off_hours_flag'] = ((df['time_slot'] == 'night') | (df['is_weekend'] == 1)).astype(int)

    # Ratios
    df['usb_file_ratio']      = df['usb_usage']  / (df['file_count'] + 1)
    df['download_file_ratio'] = df['downloads']  / (df['file_count'] + 1)
    df['email_logon_ratio']   = df['email_count']/ (df['logon_count'] + 1)
    df['http_logon_ratio']    = df['http_count'] / (df['logon_count'] + 1)

    # Total activity per record
    df['total_activity'] = (df['file_count'] + df['downloads'] +
                            df['email_count'] + df['http_count'] + df['usb_usage'])

    # Risk composite per record
    df['risk_composite'] = (
        df['off_hours_flag']                        * 3
        + (df['usb_usage'] > 0).astype(int)         * 4
        + (df['usb_usage'] > 10).astype(int)        * 6
        + (df['downloads'] > 10).astype(int)        * 3
        + (df['http_count'] > 5).astype(int)        * 2
        + (df['time_slot'] == 'night').astype(int)  * 5
        + df['is_weekend']                           * 2
    )
    return df


# ─────────────────────────────────────────────
#  3. USER-LEVEL AGGREGATION
# ─────────────────────────────────────────────

def aggregate_to_user_level(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print("  STEP 2 — Feature engineering + user aggregation")
    print(f"{'='*60}")

    df = engineer_features(df)

    agg = df.groupby('user').agg(
        # Logon
        logon_count_sum      = ('logon_count',      'sum'),
        logon_count_max      = ('logon_count',      'max'),
        logon_count_mean     = ('logon_count',      'mean'),
        # File
        file_count_sum       = ('file_count',       'sum'),
        file_count_max       = ('file_count',       'max'),
        # Email
        email_count_sum      = ('email_count',      'sum'),
        email_count_max      = ('email_count',      'max'),
        # HTTP
        http_count_sum       = ('http_count',       'sum'),
        http_count_max       = ('http_count',       'max'),
        # USB
        usb_usage_sum        = ('usb_usage',        'sum'),
        usb_usage_max        = ('usb_usage',        'max'),
        # Downloads
        downloads_sum        = ('downloads',        'sum'),
        downloads_max        = ('downloads',        'max'),
        # Time patterns
        night_sessions       = ('time_slot',  lambda x: (x == 'night').sum()),
        evening_sessions     = ('time_slot',  lambda x: (x == 'evening').sum()),
        weekend_sessions     = ('is_weekend',       'sum'),
        off_hours_pct        = ('off_hours_flag',   'mean'),
        # Ratios
        usb_file_ratio_max   = ('usb_file_ratio',   'max'),
        dl_file_ratio_max    = ('download_file_ratio','max'),
        email_logon_ratio    = ('email_logon_ratio', 'mean'),
        http_logon_ratio     = ('http_logon_ratio',  'mean'),
        # Activity
        total_activity_sum   = ('total_activity',   'sum'),
        total_activity_max   = ('total_activity',   'max'),
        # Risk
        risk_composite_sum   = ('risk_composite',   'sum'),
        risk_composite_max   = ('risk_composite',   'max'),
        # Record count
        record_count         = ('logon_count',      'count'),
        active_days          = ('day',              'nunique'),
    ).reset_index()

    print(f"  User profiles  : {len(agg):,}")
    print(f"  Features/user  : {len(agg.columns) - 1}")
    return agg


# ─────────────────────────────────────────────
#  4. 70/30 SPLIT
# ─────────────────────────────────────────────

def split_users(user_df: pd.DataFrame, test_size: float = 0.30, seed: int = 42):
    print(f"\n{'='*60}")
    print("  STEP 3 — Train / Test split (70% / 30%)")
    print(f"{'='*60}")

    users_sorted = user_df.sort_values('risk_composite_sum').reset_index(drop=True)
    n_test = int(len(users_sorted) * test_size)
    step   = int(1 / test_size)

    test_idx  = list(range(0, len(users_sorted), step))[:n_test]
    train_idx = [i for i in range(len(users_sorted)) if i not in set(test_idx)]

    train_df = users_sorted.iloc[train_idx].reset_index(drop=True)
    test_df  = users_sorted.iloc[test_idx].reset_index(drop=True)

    print(f"  Train users : {len(train_df):,}  ({len(train_df)/len(user_df)*100:.1f}%)")
    print(f"  Test users  : {len(test_df):,}  ({len(test_df)/len(user_df)*100:.1f}%)")
    return train_df, test_df


# ─────────────────────────────────────────────
#  5. FEATURE COLUMNS
# ─────────────────────────────────────────────

USER_FEATURE_COLS = [
    'logon_count_sum','logon_count_max','logon_count_mean',
    'file_count_sum','file_count_max',
    'email_count_sum','email_count_max',
    'http_count_sum','http_count_max',
    'usb_usage_sum','usb_usage_max',
    'downloads_sum','downloads_max',
    'night_sessions','evening_sessions','weekend_sessions',
    'off_hours_pct',
    'usb_file_ratio_max','dl_file_ratio_max',
    'email_logon_ratio','http_logon_ratio',
    'total_activity_sum','total_activity_max',
    'risk_composite_sum','risk_composite_max',
    'record_count','active_days'
]

RISK_TIERS = {
    (0.00, 0.30): 'LOW',
    (0.30, 0.55): 'MEDIUM',
    (0.55, 0.75): 'HIGH',
    (0.75, 1.01): 'CRITICAL',
}

def score_to_tier(score: float) -> str:
    for (lo, hi), tier in RISK_TIERS.items():
        if lo <= score < hi:
            return tier
    return 'CRITICAL'

def get_recommendations(row: pd.Series) -> list:
    recs = []
    if row.get('night_sessions', 0) > 10:
        recs.append('🌙 High night-time activity — investigate after-hours access.')
    if row.get('weekend_sessions', 0) > 20:
        recs.append('📅 Frequent weekend logins — unusual for normal employees.')
    if row.get('usb_usage_sum', 0) > 100:
        recs.append('💾 Excessive USB usage — potential physical data exfiltration.')
    if row.get('downloads_sum', 0) > 100:
        recs.append('📥 High download volume — possible data staging.')
    if row.get('off_hours_pct', 0) > 0.3:
        recs.append('⏰ High off-hours activity ratio — suspicious schedule.')
    if row.get('http_count_sum', 0) > 500:
        recs.append('🌐 Elevated HTTP traffic — review external web access.')
    if row.get('email_count_sum', 0) > 1000:
        recs.append('📧 Very high email volume — investigate communication patterns.')
    if row.get('risk_composite_sum', 0) > 200:
        recs.append('⚠️ Multiple risk signals active — immediate review recommended.')
    if not recs:
        recs.append('✅ Behaviour within normal baseline. Continue standard monitoring.')
    return recs


# ─────────────────────────────────────────────
#  6. MODEL
# ─────────────────────────────────────────────

class InsiderThreatDetector:
    """
    Hybrid unsupervised anomaly detection.
    Ensemble: Isolation Forest (50%) + DBSCAN (30%) + Risk Composite (20%)
    """
    def __init__(self, contamination=0.07, seed=42):
        self.contamination = contamination
        self.seed          = seed
        self.scaler        = StandardScaler()
        self.pca           = PCA(n_components=0.95, random_state=seed)
        self.iso_forest    = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            max_samples='auto',
            random_state=seed,
            n_jobs=-1
        )
        self.dbscan        = DBSCAN(eps=2.0, min_samples=5)
        self.is_fitted     = False
        self.train_meta    = {}

    def fit(self, train_df: pd.DataFrame):
        print(f"\n{'='*60}")
        print("  STEP 4 — Training anomaly detection model")
        print(f"{'='*60}")

        X        = train_df[USER_FEATURE_COLS].values
        X_scaled = self.scaler.fit_transform(X)
        X_pca    = self.pca.fit_transform(X_scaled)

        print(f"  PCA components : {self.pca.n_components_} "
              f"({self.pca.explained_variance_ratio_.sum()*100:.1f}% variance)")

        self.iso_forest.fit(X_pca)
        self.dbscan.fit(X_pca)
        self.is_fitted  = True

        self.train_meta = {
            'trained_at':     datetime.now().isoformat(),
            'train_users':    len(train_df),
            'features':       USER_FEATURE_COLS,
            'pca_components': int(self.pca.n_components_),
            'contamination':  self.contamination,
            'explained_var':  float(self.pca.explained_variance_ratio_.sum()),
            'dataset':        'final_best_dataset.csv'
        }
        print(f"  Training complete — {len(train_df):,} users")
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.is_fitted, "Call fit() first."
        X        = df[USER_FEATURE_COLS].values
        X_scaled = self.scaler.transform(X)
        X_pca    = self.pca.transform(X_scaled)

        # Isolation Forest score → [0,1]
        iso_raw  = -self.iso_forest.score_samples(X_pca)
        iso_norm = (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min() + 1e-9)

        # DBSCAN outlier flag
        db_labels    = self.dbscan.fit_predict(X_pca)
        dbscan_score = (db_labels == -1).astype(float)

        # Risk composite → [0,1]
        rc      = df['risk_composite_sum'].values
        rc_norm = (rc - rc.min()) / (rc.max() - rc.min() + 1e-9)

        # Weighted ensemble
        ensemble = 0.50 * iso_norm + 0.30 * dbscan_score + 0.20 * rc_norm

        out = df.copy()
        out['anomaly_score']   = np.round(ensemble, 4)
        out['iso_score']       = np.round(iso_norm, 4)
        out['dbscan_outlier']  = dbscan_score.astype(int)
        out['risk_tier']       = out['anomaly_score'].apply(score_to_tier)
        out['is_threat']       = out['risk_tier'].isin(['HIGH','CRITICAL']).astype(int)
        out['recommendations'] = out.apply(get_recommendations, axis=1)
        return out

    def evaluate(self, results: pd.DataFrame) -> dict:
        tier_counts = results['risk_tier'].value_counts().to_dict()
        threats     = int(results['is_threat'].sum())
        total       = len(results)
        avg_score   = float(results['anomaly_score'].mean())

        print(f"\n{'='*60}")
        print("  STEP 5 — Evaluation Results")
        print(f"{'='*60}")
        print(f"  Test users      : {total}")
        print(f"  Threats flagged : {threats} ({threats/total*100:.1f}%)")
        print(f"  Avg risk score  : {avg_score:.4f}")
        print(f"\n  Tier breakdown :")
        for tier in ['CRITICAL','HIGH','MEDIUM','LOW']:
            cnt = tier_counts.get(tier, 0)
            bar = '█' * int(cnt / total * 40)
            print(f"    {tier:10s} {cnt:4d}  {bar}")
        print(f"\n  Top 10 Highest-Risk Users:")
        top = results.nlargest(10, 'anomaly_score')[
            ['user','anomaly_score','risk_tier','usb_usage_sum',
             'downloads_sum','night_sessions','off_hours_pct','risk_composite_sum']
        ]
        print(top.to_string(index=False))
        return {
            'total_test_users':  total,
            'threats_flagged':   threats,
            'threat_rate_pct':   round(threats/total*100, 2),
            'avg_anomaly_score': round(avg_score, 4),
            'tier_distribution': tier_counts,
            'top_threats':       top.to_dict(orient='records'),
        }


# ─────────────────────────────────────────────
#  7. SAVE MODEL
# ─────────────────────────────────────────────

def save_model(detector, model_dir: str):
    print(f"\n{'='*60}")
    print("  STEP 6 — Saving model to disk")
    print(f"{'='*60}")
    joblib.dump(detector,            f'{model_dir}/insider_threat_model.joblib')
    joblib.dump(detector.scaler,     f'{model_dir}/scaler.joblib')
    joblib.dump(detector.pca,        f'{model_dir}/pca.joblib')
    joblib.dump(detector.iso_forest, f'{model_dir}/isolation_forest.joblib')
    with open(f'{model_dir}/model_meta.json', 'w') as f:
        json.dump(detector.train_meta, f, indent=2)
    print(f"  Saved to: {os.path.abspath(model_dir)}/")
    print(f"  Files   : insider_threat_model.joblib, scaler.joblib, pca.joblib")
    print(f"            isolation_forest.joblib, model_meta.json")


# ─────────────────────────────────────────────
#  8. MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    # Load
    df = load_data(DATA_PATH)

    # Aggregate to user profiles
    user_df = aggregate_to_user_level(df)

    # Split 70/30
    train_df, test_df = split_users(user_df, test_size=0.30)

    # Train
    detector = InsiderThreatDetector(contamination=0.07)
    detector.fit(train_df)

    # Test
    results  = detector.predict(test_df)
    metrics  = detector.evaluate(results)

    # Save model
    save_model(detector, MODEL_DIR)

    # Save test results
    results.drop(columns=['recommendations']).to_csv('data/test_results.csv', index=False)
    print(f"\n  Test results saved → data/test_results.csv")

    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE")
    print(f"  Model  → {MODEL_DIR}/insider_threat_model.joblib")
    print(f"  Results → data/test_results.csv")
    print(f"{'='*60}\n")
