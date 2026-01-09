import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

class KMeansDetector:
    def __init__(self):
        self.scaler = StandardScaler()
        self.kmeans = None
        self.threshold = None
        self.k = None
        
    def fit(self, df_train):
        """
        Fits K-Means on training data.
        Selects K using Silhouette Score (simplified for automation).
        """
        features = df_train[['ret_z', 'volz', 'range_pct']].values
        
        # Standardize (fit on train)
        self.scaler.fit(features)
        X_scaled = self.scaler.transform(features)
        
        # Select K (2 to 10)
        best_score = -1
        best_k = 2
        
        print("Tuning K-Means K (2-10)...")
        for k in range(2, 11):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_score = score
                best_k = k
        
        print(f"Selected K={best_k} with Silhouette={best_score:.3f}")
        self.k = best_k
        self.kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        self.kmeans.fit(X_scaled)
        
        # Determine Threshold on Train (97.5th percentile of distances)
        distances = self._get_distances(X_scaled)
        self.threshold = np.percentile(distances, 97.5)
        print(f"K-Means Threshold (97.5%): {self.threshold:.3f}")
        
    def predict(self, df):
        """
        Predicts anomalies on new data.
        """
        df = df.copy()
        features = df[['ret_z', 'volz', 'range_pct']].values
        X_scaled = self.scaler.transform(features)
        
        distances = self._get_distances(X_scaled)
        
        df['kmeans_dist'] = distances
        df['kmeans_anomaly'] = distances > self.threshold
        
        return df

    def _get_distances(self, X):
        # Distance to assigned centroid
        clusters = self.kmeans.predict(X)
        centroids = self.kmeans.cluster_centers_
        
        # Calculate Euclidean distance to the assigned centroid
        dists = np.linalg.norm(X - centroids[clusters], axis=1)
        return dists
