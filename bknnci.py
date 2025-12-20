import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# --- 1. PyTorch Denoising Autoencoder (DAE) ---
class DAE(nn.Module):
    def __init__(self, input_dim):
        super(DAE, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        return self.layers(x)

def impute_denoising_autoencoder(data_with_missing, epochs=100, batch_size=32):
    """Imputes missing values using a Denoising Autoencoder implemented in PyTorch."""
    data_for_training = data_with_missing.copy()
    missing_mask = data_for_training.isnull()
    data_for_training.fillna(0, inplace=True)
    input_dim = data_for_training.shape[1]

    data_tensor = torch.tensor(data_for_training.values, dtype=torch.float32)
    dataset = TensorDataset(data_tensor, data_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = DAE(input_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters())

    model.train()
    for epoch in range(epochs):
        for inputs, targets in dataloader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        imputed_data_tensor = model(data_tensor)

    imputed_data = imputed_data_tensor.numpy()
    imputed_df = data_with_missing.copy()
    
    # Only replace values where they were originally missing
    for col in data_with_missing.columns:
        col_mask = missing_mask[col]
        imputed_df.loc[col_mask, col] = imputed_data[col_mask.values, list(data_with_missing.columns).index(col)]

    return imputed_df

# --- 2. GAIN (GAN-Based) Imputation Approximation ---
def impute_gan(data_with_missing):
    """Approximates GAN-based imputation using IterativeImputer."""
    imputer = IterativeImputer() 
    imputed_data = imputer.fit_transform(data_with_missing)
    return pd.DataFrame(imputed_data, columns=data_with_missing.columns)

# --- 3. Granular Ball Computing (GBC) Imputation ---
def gbc_imputation(data, n_clusters=5):
    """Imputes missing values using Granular Ball Computing."""
    data_imputed = data.copy()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    data_no_missing = data.dropna()

    # Check if enough samples for clustering
    if data_no_missing.shape[0] < n_clusters:
        kmeans = KMeans(n_clusters=max(1, min(n_clusters, data_no_missing.shape[0])), random_state=42)

    if data_no_missing.empty:
        return data_imputed

    kmeans.fit(data_no_missing)

    for col in data.columns:
        missing_idx = data[col][data[col].isnull()].index
        for idx in missing_idx:
            data_point = data.loc[[idx]].dropna(axis=1)
            if data_point.empty:
                data_imputed.at[idx,col]=data_no_missing[col].mean()
            else:
                data_point = data_point.reindex(columns=data_no_missing.columns, fill_value=0)
                closest_cluster = kmeans.predict(data_point)[0]
                cluster_centroid = kmeans.cluster_centers_[closest_cluster, data_no_missing.columns.get_loc(col)]
                data_imputed.at[idx, col] = cluster_centroid

    return data_imputed

# --- 4. MICE Imputation ---
def impute_mice(data_with_missing, max_iter=10, random_state=42):
    """Multiple Imputation by Chained Equations (MICE)"""
    try:
        imputer = IterativeImputer(max_iter=max_iter, random_state=random_state, sample_posterior=True)
        imputed_data = imputer.fit_transform(data_with_missing)
        return pd.DataFrame(imputed_data, columns=data_with_missing.columns)
    except Exception as e:
        print(f"Warning: MICE imputation failed - {str(e)}")
        return data_with_missing.fillna(data_with_missing.mean())

# --- 5. BKNNCI (Main Algorithm) ---
def impute_bayes_knn_confidence_interval(df, confidence=0.95, k_range=(5, 25)):
    """
    Imputes missing values using Bayesian KNN with confidence intervals and dynamic k selection.
    """
    df_imputed = df.copy()

    for col in df.columns:
        missing_idx = df[col][df[col].isnull()].index
        if not missing_idx.empty:
            for idx in missing_idx:
                data = df[col].values
                neighbors_idx = []
                i = idx - 1
                j = idx + 1
                count = 0
                max_k = k_range[1]
                
                # Find neighbors
                while count < max_k and (i >= 0 or j < len(data)):
                    if i >= 0 and not np.isnan(data[i]):
                        neighbors_idx.append(i)
                        count += 1
                    if j < len(data) and not np.isnan(data[j]):
                        neighbors_idx.append(j)
                        count += 1
                    i -= 1
                    j += 1

                # Dynamic k selection
                valid_idx = np.array(neighbors_idx)
                dynamic_k = min(len(valid_idx), max_k)
                dynamic_k = max(dynamic_k, k_range[0]) if len(valid_idx) >= k_range[0] else dynamic_k
                distances = np.abs(data[valid_idx] - data[idx])
                
                if len(valid_idx) == 0:
                     continue
                     
                sorted_neighbors = valid_idx[np.argsort(distances)][:dynamic_k]
                neighbor_values = data[sorted_neighbors]

                # Bayes' Rule for Centroid Estimate
                if neighbor_values.size > 0:
                    unique_values, counts = np.unique(neighbor_values.astype(int), return_counts=True)
                    prior_probs = counts / len(neighbor_values)
                    likelihoods = np.zeros_like(prior_probs, dtype=float)
                    for val in neighbor_values:
                        distances_likelihood = np.abs(val - unique_values)
                        likelihood_i = np.exp(-distances_likelihood)
                        likelihood_i /= likelihood_i.sum()
                        likelihoods += likelihood_i
                    posterior_probs = prior_probs * likelihoods
                    posterior_probs /= posterior_probs.sum()
                    
                    # Confidence Interval
                    mean = np.mean(neighbor_values)
                    std = np.std(neighbor_values)
                    n = len(neighbor_values)
                    
                    if n > 1:
                        t_critical = stats.t.ppf((1 + confidence) / 2, df=n - 1)
                        margin_of_error = t_critical * std / np.sqrt(n)
                        lower_bound = mean - margin_of_error
                        upper_bound = mean + margin_of_error
                    else:
                        lower_bound = mean
                        upper_bound = mean
                        
                    mean_ci = (lower_bound + upper_bound) / 2

                    # Impute
                    closest_value = data[np.argmin(np.abs(data - mean_ci))]

                    if lower_bound <= closest_value <= upper_bound:
                        df_imputed.at[idx, col] = closest_value
                    else:
                        df_imputed.at[idx, col] = mean_ci
    return df_imputed

# --- Helper: Outlier Detection ---
def detect_outliers(data, method='iqr', threshold=1.5):
    """Detect outliers in the data using IQR or Z-score."""
    if method == 'zscore':
        z_scores = np.abs(stats.zscore(data))
        return np.where(z_scores > threshold)[0]
    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - (threshold * iqr)
        upper_bound = q3 + (threshold * iqr)
        return np.where((data < lower_bound) | (data > upper_bound))[0]