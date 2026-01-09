import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

class DBSCANDetector:
    def __init__(self, min_samples=10):
        self.min_samples = min_samples
        self.scaler = StandardScaler()
        # eps will be determined dynamically
        pass

    def detect(self, df):
        """
        Runs DBSCAN in an expanding window or full-history manner.
        """
        df = df.copy()
        df['dbscan_anomaly'] = False
        
        # We need features
        X_raw = df[['ret_z', 'volz', 'range_pct']].values
        
        # Split into History (Train+Val) and Test handled outside or via walk-forward
        pass

    def tune_eps(self, X_train):
        """
        Heuristic to find eps using k-distance.
        """
        neighbors = NearestNeighbors(n_neighbors=self.min_samples)
        neighbors_fit = neighbors.fit(X_train)
        distances, indices = neighbors_fit.kneighbors(X_train)
        
        # Sort distances to kth nearest neighbor
        sorted_distances = np.sort(distances[:, self.min_samples-1])
        
        # Find Knee (95th percentile approximation)
        eps = np.percentile(sorted_distances, 95)
        print(f"DBSCAN auto-tuned eps: {eps:.3f}")
        return eps

def run_dbscan_walk_forward(df, train_end_date='2019-12-31'):
    """
    Runs DBSCAN Walk-forward.
    """
    df = df.copy()
    df['dbscan_anomaly'] = False
    
    # Identify split index
    if 'Date' in df.columns:
        test_start_mask = df['Date'] > train_end_date
        if not test_start_mask.any():
            return df # No test data
        first_test_idx = df[test_start_mask].index[0]
    else:
        return df
        
    # Prepare Data
    features = df[['ret_z', 'volz', 'range_pct']].values
    
    # 1. Tune parameters on History (Train + Val)
    X_history = features[:first_test_idx]
    scaler = StandardScaler()
    X_hist_scaled = scaler.fit_transform(X_history)
    
    detector = DBSCANDetector()
    eps = detector.tune_eps(X_hist_scaled)
    min_samples = 10
    
    # 2. Walk Forward
    print(f"Running DBSCAN Walk-forward on {len(features) - first_test_idx} days...")
    
    labels = []
    
    for i in range(first_test_idx, len(df)):
        # Window: 0 ... i
        current_data = features[:i+1]
        
        # Scale (using previous scaler to avoid drift leakage, or typically re-fit)
        # Here we use the history scaler for stability.
        X_curr_scaled = scaler.transform(current_data)
        
        # Fit DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples)
        db_labels = db.fit_predict(X_curr_scaled)
        
        # Label of the last point (index i) is the last element
        last_label = db_labels[-1]
        
        # -1 is anomaly
        is_anomaly = (last_label == -1)
        df.at[i, 'dbscan_anomaly'] = is_anomaly
        
    return df
