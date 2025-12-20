import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.impute import KNNImputer
from memory_profiler import memory_usage

# Import your algorithms from the local file
from bknnci import (
    impute_bayes_knn_confidence_interval, 
    impute_denoising_autoencoder, 
    gbc_imputation, 
    impute_gan, 
    impute_mice, 
    detect_outliers
)

import warnings
warnings.filterwarnings('ignore')

def plot_imputation_results(data, data_with_missing, imputed_data, outlier_indices, title=""):
    """Helper to visualize a single method result."""
    data = np.array(data).flatten()
    data_with_missing = np.array(data_with_missing).flatten()
    imputed_data = np.array(imputed_data).flatten()
    
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    
    axs[0].plot(data, 'o-', color='black', markersize=3, alpha=0.5)
    axs[0].set_title("Original Data")
    
    axs[1].plot(data, 'o-', color='black', markersize=3, alpha=0.1)
    missing_idx = np.where(np.isnan(data_with_missing))[0]
    axs[1].plot(missing_idx, data[missing_idx], 'rx', markersize=6)
    axs[1].set_title("Missing Values (Red)")
    
    axs[2].plot(imputed_data, 'b-', alpha=0.5)
    axs[2].set_title("Imputed Data")
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def evaluate_imputation_with_outliers(data, missing_ratios, include_outliers=False, outlier_method='amplify', outlier_factor=3):
    results = []
    
    imputation_methods = {
        "Bayesian KNN CI": impute_bayes_knn_confidence_interval,
        "KNN Imputation": lambda x: pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(x), columns=x.columns),
        "GBC Imputation": gbc_imputation,
        "Denoising Autoencoder": impute_denoising_autoencoder,
        "GAIN (GAN-Based)": impute_gan,
        "MICE": impute_mice
    }

    for ratio in missing_ratios:
        # Create missing data
        data_with_missing = data.copy()
        mask = np.random.rand(data_with_missing.shape[0], data_with_missing.shape[1]) < ratio
        data_with_missing[mask] = np.nan
        col_data = data_with_missing.values.flatten()
        
        # Outlier Logic
        outlier_indices = []
        if include_outliers:
            outlier_indices = detect_outliers(col_data[~np.isnan(col_data)], method='iqr')
            if outlier_method == 'random':
                 num_outliers = len(outlier_indices)
                 # Safe random generation
                 if num_outliers > 0:
                     random_outliers = np.random.uniform(low=data.min().min() * outlier_factor,
                                                        high=data.max().max() * outlier_factor,
                                                        size=num_outliers)
                     valid_outlier_indices = [i for i in outlier_indices if i < len(col_data)]
                     col_data[valid_outlier_indices] = random_outliers[:len(valid_outlier_indices)]
        
        data_with_missing = pd.DataFrame(col_data.reshape(data.shape), columns=data.columns)
        
        print(f"\n--- Processing Missing Ratio: {ratio} ---")

        for method_name, imputation_func in imputation_methods.items():
            print(f"Running {method_name}...")
            start_time = time.time()
            
            # Run Imputation
            try:
                df_imputed = imputation_func(pd.DataFrame(data_with_missing))
            except Exception as e:
                print(f"Error in {method_name}: {e}")
                continue

            runtime = time.time() - start_time
            
            # Metrics
            y_true = data.values
            y_pred = df_imputed.values
            min_rows = min(y_true.shape[0], y_pred.shape[0])
            y_true, y_pred = y_true[:min_rows], y_pred[:min_rows]
            
            mask_valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
            if mask_valid.any():
                mse = mean_squared_error(y_true[mask_valid], y_pred[mask_valid])
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_true[mask_valid], y_pred[mask_valid])
            else:
                rmse = np.nan
                mae = np.nan

            results.append({
                'Missing Ratio': ratio,
                'Method': method_name,
                'RMSE': rmse,
                'MAE': mae,
                'Runtime (s)': runtime,
            })
            
    return pd.DataFrame(results)

if __name__ == "__main__":
    # --- Load Data ---
    # Try to load diabetes.csv, otherwise create dummy data
    csv_path = 'diabetes.csv' 
    
    if os.path.exists(csv_path):
        print(f"Loading {csv_path}...")
        df = pd.read_csv(csv_path)
        # Select numeric columns only
        df = df.select_dtypes(include=[np.number])
    else:
        print(f"File {csv_path} not found. Generating dummy data for demonstration.")
        df = pd.DataFrame(np.random.randn(200, 5), columns=['A','B','C','D','E'])

    # --- Run Simulation ---
    missing_ratios = [0.1, 0.3, 0.5,0.7,0.9]
    n_runs = 3 
    all_results = []

    for i in range(n_runs):
        print(f"\n=== Run {i+1}/{n_runs} ===")
        run_results = evaluate_imputation_with_outliers(df, missing_ratios, include_outliers=True, outlier_method='random')
        all_results.append(run_results)

    results_df = pd.concat(all_results, ignore_index=True)
    
    # Summary
    summary = results_df.groupby(['Missing Ratio', 'Method']).agg(
        RMSE_mean=('RMSE', 'mean'),
        MAE_mean=('MAE', 'mean'),
        Runtime_mean=('Runtime (s)', 'mean')
    ).reset_index()
    
    print("\n\n==============================================")
    print("=== Final Results Summary ===")
    print("==============================================")
    print(summary.to_string())
    
    # Save results
    summary.to_csv('bknnci_results.csv', index=False)
    print("\nResults saved to 'bknnci_results.csv'")