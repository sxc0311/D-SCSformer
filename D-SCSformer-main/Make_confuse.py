import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import os

warnings.filterwarnings('ignore')

def load_npy_data(pred_file='pred.npy', true_file='true.npy'):
    """
    Load .npy format prediction and ground truth data
    
    Parameters:
    -----------
    pred_file : str
        Prediction data file path
    true_file : str
        Ground truth data file path
    
    Returns:
    --------
    predictions : np.ndarray
        Prediction array
    true_values : np.ndarray
        Ground truth array
    """
    try:
        # Load prediction data
        predictions = np.load(pred_file)
        
        # Load ground truth data
        true_values = np.load(true_file)
        
        print(f"Data loaded successfully:")
        print(f"  Prediction data file: {pred_file}")
        print(f"  Ground truth data file: {true_file}")
        print(f"  Prediction data shape: {predictions.shape}")
        print(f"  Ground truth data shape: {true_values.shape}")
        
        # Check data dimensions
        if predictions.ndim > 2:
            print(f"Warning: Prediction data dimension is {predictions.ndim}, will flatten")
            predictions = predictions.flatten()
        
        if true_values.ndim > 2:
            print(f"Warning: Ground truth data dimension is {true_values.ndim}, will flatten")
            true_values = true_values.flatten()
        
        # Flatten to 1D array
        predictions = predictions.flatten()
        true_values = true_values.flatten()
        
        # Check data length
        if len(predictions) != len(true_values):
            min_len = min(len(predictions), len(true_values))
            print(f"Warning: Data length mismatch, predictions={len(predictions)}, ground truth={len(true_values)}")
            print(f"Truncating to minimum length: {min_len}")
            predictions = predictions[:min_len]
            true_values = true_values[:min_len]
        
        return predictions, true_values
        
    except FileNotFoundError as e:
        print(f"Error: File not found {e.filename}")
        print("Please ensure files exist in the current directory")
        print("Or specify the correct file path")
        exit(1)
    except Exception as e:
        print(f"Error loading data: {e}")
        exit(1)

def determine_clusters(data, max_clusters=10):
    """Determine optimal number of clusters using elbow method and silhouette score"""
    from sklearn.metrics import silhouette_score
    
    inertias = []
    silhouette_scores = []
    
    # Elbow method: calculate inertia for different k values
    for k in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data.reshape(-1, 1))
        inertias.append(kmeans.inertia_)
        
        # Calculate silhouette score (needs at least 2 clusters)
        if k > 1 and len(np.unique(labels)) > 1:
            silhouette_scores.append(silhouette_score(data.reshape(-1, 1), labels))
        else:
            silhouette_scores.append(0)
    
    # Elbow point: find point of maximum curvature change
    if len(inertias) > 1:
        # Calculate second derivative
        diff = np.diff(inertias)
        diff_diff = np.diff(diff)
        if len(diff_diff) > 0:
            elbow_point = np.argmin(diff_diff) + 3  # +3 because starting from k=2
        else:
            elbow_point = 3
    else:
        elbow_point = 3
    
    # Best k value from silhouette score
    if len(silhouette_scores) > 0:
        best_k_silhouette = np.argmax(silhouette_scores) + 2
    else:
        best_k_silhouette = 3
    
    # Choose optimal k value (balance between elbow point and silhouette score)
    best_k = min(elbow_point, best_k_silhouette)
    best_k = max(2, min(best_k, max_clusters))
    
    # Visualize elbow method and silhouette score
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Elbow method plot
    k_values = list(range(2, max_clusters + 1))
    ax1.plot(k_values, inertias, 'bo-', linewidth=2)
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method')
    ax1.axvline(x=best_k, color='r', linestyle='--', alpha=0.5)
    ax1.text(best_k + 0.1, max(inertias) * 0.9, f'Suggested k={best_k}', color='r')
    ax1.grid(True, alpha=0.3)
    
    # Silhouette score plot
    ax2.plot(k_values, silhouette_scores, 'ro-', linewidth=2)
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score')
    ax2.axvline(x=best_k, color='r', linestyle='--', alpha=0.5)
    ax2.text(best_k + 0.1, max(silhouette_scores) * 0.9, f'Suggested k={best_k}', color='r')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('elbow_and_silhouette.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Suggested number of clusters: {best_k}")
    return best_k

def perform_clustering(predictions, true_values, n_clusters=None):
    """Perform clustering on predictions and ground truth values"""
    
    # If number of clusters not specified, determine automatically
    if n_clusters is None:
        print("Automatically determining number of clusters...")
        n_clusters_pred = determine_clusters(predictions)
        n_clusters_true = determine_clusters(true_values)
        n_clusters = max(n_clusters_pred, n_clusters_true)
    
    print(f"Using number of clusters: {n_clusters}")
    
    # Cluster predictions
    print("Clustering predictions...")
    kmeans_pred = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    pred_labels = kmeans_pred.fit_predict(predictions.reshape(-1, 1))
    
    # Cluster ground truth
    print("Clustering ground truth...")
    kmeans_true = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    true_labels = kmeans_true.fit_predict(true_values.reshape(-1, 1))
    
    # Adjust label mapping (ensure cluster label correspondence)
    from scipy.optimize import linear_sum_assignment
    
    print("Adjusting cluster label mapping...")
    
    # Create cost matrix: negative matching count
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        for j in range(n_clusters):
            mask = (true_labels == i)
            if np.sum(mask) > 0:
                # Cost = -matching count
                cost_matrix[i, j] = -np.sum(pred_labels[mask] == j)
    
    # Use Hungarian algorithm to find optimal mapping
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Create mapping dictionary
    label_mapping = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
    
    # Remap prediction labels
    pred_labels_mapped = np.array([label_mapping[label] for label in pred_labels])
    
    # Print cluster statistics
    print("\nCluster statistics:")
    print("-" * 30)
    for i in range(n_clusters):
        pred_count = np.sum(pred_labels_mapped == i)
        true_count = np.sum(true_labels == i)
        print(f"Cluster {i}: Prediction samples={pred_count}, Ground truth samples={true_count}")
    
    return pred_labels_mapped, true_labels, n_clusters

def calculate_metrics(predictions, true_values, pred_labels, true_labels):
    """Calculate all evaluation metrics"""
    
    print("\n" + "=" * 60)
    print("Evaluation Metrics Calculation")
    print("=" * 60)
    
    # 1. Classification metrics
    print("\n1. Classification Evaluation Metrics:")
    print("-" * 30)
    
    # F1 scores (macro, micro, weighted)
    f1_macro = f1_score(true_labels, pred_labels, average='macro')
    f1_micro = f1_score(true_labels, pred_labels, average='micro')
    f1_weighted = f1_score(true_labels, pred_labels, average='weighted')
    
    print(f"F1 Score (macro): {f1_macro:.4f}")
    print(f"F1 Score (micro): {f1_micro:.4f}")
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    
    # Accuracy, precision, recall
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    accuracy = accuracy_score(true_labels, pred_labels)
    precision_macro = precision_score(true_labels, pred_labels, average='macro')
    recall_macro = recall_score(true_labels, pred_labels, average='macro')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro): {recall_macro:.4f}")
    
    # Detailed classification report
    print("\nDetailed Classification Report:")
    print(classification_report(true_labels, pred_labels))
    
    # 2. Regression metrics
    print("\n2. Regression Evaluation Metrics:")
    print("-" * 30)
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(true_values, predictions))
    print(f"RMSE: {rmse:.6f}")
    
    # R² (coefficient of determination)
    r2 = r2_score(true_values, predictions)
    print(f"R² Score: {r2:.6f}")
    
    # MAE
    mae = np.mean(np.abs(true_values - predictions))
    print(f"MAE: {mae:.6f}")
    
    # MSE
    mse = mean_squared_error(true_values, predictions)
    print(f"MSE: {mse:.6f}")
    
    # MAPE (if ground truth doesn't contain zeros)
    if np.all(true_values != 0):
        mape = np.mean(np.abs((true_values - predictions) / true_values)) * 100
        print(f"MAPE: {mape:.4f}%")
    
    # Correlation coefficient
    correlation = np.corrcoef(true_values, predictions)[0, 1]
    print(f"Correlation Coefficient: {correlation:.6f}")
    
    # 3. Statistical metrics
    print("\n3. Statistical Metrics:")
    print("-" * 30)
    
    pred_mean = np.mean(predictions)
    true_mean = np.mean(true_values)
    pred_std = np.std(predictions)
    true_std = np.std(true_values)
    
    print(f"Prediction mean: {pred_mean:.6f}")
    print(f"Ground truth mean: {true_mean:.6f}")
    print(f"Prediction std: {pred_std:.6f}")
    print(f"Ground truth std: {true_std:.6f}")
    
    return {
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'f1_weighted': f1_weighted,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'rmse': rmse,
        'r2': r2,
        'mae': mae,
        'mse': mse,
        'correlation': correlation,
        'pred_mean': pred_mean,
        'true_mean': true_mean,
        'pred_std': pred_std,
        'true_std': true_std
    }

def plot_confusion_matrix(true_labels, pred_labels, n_clusters):
    """Plot confusion matrix"""
    
    # Calculate confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    
    # Original confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[f'Pred {i}' for i in range(n_clusters)],
                yticklabels=[f'True {i}' for i in range(n_clusters)])
    plt.title('Confusion Matrix')
    plt.ylabel('Ground Truth Labels')
    plt.xlabel('Predicted Labels')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=[f'Pred {i}' for i in range(n_clusters)],
                yticklabels=[f'True {i}' for i in range(n_clusters)])
    plt.title('Normalized Confusion Matrix')
    plt.ylabel('Ground Truth Labels')
    plt.xlabel('Predicted Labels')
    plt.tight_layout()
    plt.savefig('confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_time_series_analysis(predictions, true_values, pred_labels, true_labels):
    """Plot time series analysis"""
    
    # Create time index
    time_idx = np.arange(len(predictions))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Original time series comparison
    axes[0, 0].plot(time_idx, true_values, label='Ground Truth', alpha=0.7, linewidth=1.5)
    axes[0, 0].plot(time_idx, predictions, label='Predictions', alpha=0.7, linewidth=1.5)
    axes[0, 0].fill_between(time_idx, true_values, predictions, alpha=0.2, color='gray')
    axes[0, 0].set_title('Time Series Comparison')
    axes[0, 0].set_xlabel('Time Step')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Predictions vs Ground Truth scatter plot
    axes[0, 1].scatter(true_values, predictions, alpha=0.5, s=10, c=pred_labels, cmap='tab10')
    
    # Add regression line
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(true_values, predictions)
    line_x = np.array([true_values.min(), true_values.max()])
    line_y = intercept + slope * line_x
    axes[0, 1].plot(line_x, line_y, 'r-', linewidth=2, label=f'Regression Line (R={r_value:.3f})')
    
    # Ideal line
    axes[0, 1].plot([true_values.min(), true_values.max()], 
                   [true_values.min(), true_values.max()], 
                   'k--', alpha=0.8, label='Ideal Line (y=x)')
    
    axes[0, 1].set_title('Predictions vs Ground Truth')
    axes[0, 1].set_xlabel('Ground Truth')
    axes[0, 1].set_ylabel('Predictions')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Error distribution
    errors = predictions - true_values
    axes[1, 0].hist(errors, bins=50, alpha=0.7, edgecolor='black', density=True)
    axes[1, 0].axvline(x=0, color='r', linestyle='--', alpha=0.8, linewidth=2)
    
    # Add error statistics
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    axes[1, 0].axvline(x=mean_error, color='g', linestyle=':', linewidth=2, label=f'Mean={mean_error:.4f}')
    axes[1, 0].axvline(x=mean_error - std_error, color='orange', linestyle=':', linewidth=1)
    axes[1, 0].axvline(x=mean_error + std_error, color='orange', linestyle=':', linewidth=1)
    
    # Fit normal distribution
    from scipy.stats import norm
    x = np.linspace(errors.min(), errors.max(), 100)
    p = norm.pdf(x, mean_error, std_error)
    axes[1, 0].plot(x, p, 'r-', linewidth=2, label=f'Normal Distribution Fit')
    
    axes[1, 0].set_title('Prediction Error Distribution')
    axes[1, 0].set_xlabel('Error (Prediction - Ground Truth)')
    axes[1, 0].set_ylabel('Probability Density')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Error over time
    axes[1, 1].plot(time_idx, errors, alpha=0.7, linewidth=1)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.8, linewidth=2)
    axes[1, 1].axhline(y=mean_error, color='g', linestyle=':', linewidth=2, label=f'Mean={mean_error:.4f}')
    axes[1, 1].fill_between(time_idx, mean_error - std_error, mean_error + std_error, 
                           alpha=0.2, color='orange', label='±1 Std Dev')
    
    axes[1, 1].set_title('Error Over Time')
    axes[1, 1].set_xlabel('Time Step')
    axes[1, 1].set_ylabel('Error')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('time_series_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_cluster_distributions(predictions, true_values, pred_labels, true_labels, n_clusters):
    """Plot cluster distributions"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Cluster centers comparison
    unique_labels = np.arange(n_clusters)
    pred_centers = []
    true_centers = []
    pred_stds = []
    true_stds = []
    
    for label in unique_labels:
        pred_centers.append(np.mean(predictions[pred_labels == label]))
        true_centers.append(np.mean(true_values[true_labels == label]))
        pred_stds.append(np.std(predictions[pred_labels == label]))
        true_stds.append(np.std(true_values[true_labels == label]))
    
    x = np.arange(len(unique_labels))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, pred_centers, width, yerr=pred_stds, 
                   label='Prediction Clusters', alpha=0.8, capsize=5)
    axes[0, 0].bar(x + width/2, true_centers, width, yerr=true_stds, 
                   label='Ground Truth Clusters', alpha=0.8, capsize=5)
    axes[0, 0].set_xlabel('Cluster Label')
    axes[0, 0].set_ylabel('Mean ± Std Dev')
    axes[0, 0].set_title('Cluster Centers Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([f'C{i}' for i in unique_labels])
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Cluster size distribution
    pred_cluster_sizes = [np.sum(pred_labels == label) for label in unique_labels]
    true_cluster_sizes = [np.sum(true_labels == label) for label in unique_labels]
    
    axes[0, 1].bar(x - width/2, pred_cluster_sizes, width, label='Prediction Clusters', alpha=0.8)
    axes[0, 1].bar(x + width/2, true_cluster_sizes, width, label='Ground Truth Clusters', alpha=0.8)
    axes[0, 1].set_xlabel('Cluster Label')
    axes[0, 1].set_ylabel('Sample Count')
    axes[0, 1].set_title('Cluster Size Distribution')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([f'C{i}' for i in unique_labels])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add values on bars
    for i, v in enumerate(pred_cluster_sizes):
        axes[0, 1].text(i - width/2, v + max(pred_cluster_sizes) * 0.01, f'{v}', 
                       ha='center', va='bottom', fontsize=9)
    for i, v in enumerate(true_cluster_sizes):
        axes[0, 1].text(i + width/2, v + max(true_cluster_sizes) * 0.01, f'{v}', 
                       ha='center', va='bottom', fontsize=9)
    
    # 3. Error distribution within clusters
    error_data = []
    positions = []
    
    for label in unique_labels:
        mask = pred_labels == label
        if np.sum(mask) > 0:
            cluster_errors = predictions[mask] - true_values[mask]
            error_data.append(cluster_errors)
            positions.append(label)
    
    if error_data:
        bp = axes[1, 0].boxplot(error_data, positions=positions, widths=0.6, patch_artist=True)
        
        # Set boxplot colors
        colors = plt.cm.tab10(np.linspace(0, 1, len(error_data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    
    axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5, linewidth=2)
    axes[1, 0].set_xlabel('Cluster Label')
    axes[1, 0].set_ylabel('Prediction Error')
    axes[1, 0].set_title('Error Distribution Within Clusters')
    axes[1, 0].set_xticks(positions)
    axes[1, 0].set_xticklabels([f'C{i}' for i in positions])
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Cluster purity
    purity_scores = []
    for label in unique_labels:
        mask = pred_labels == label
        if np.sum(mask) > 0:
            # Find most common ground truth label in this prediction cluster
            true_labels_in_cluster = true_labels[mask]
            if len(true_labels_in_cluster) > 0:
                most_common = np.bincount(true_labels_in_cluster).argmax()
                purity = np.sum(true_labels_in_cluster == most_common) / len(true_labels_in_cluster)
                purity_scores.append(purity)
            else:
                purity_scores.append(0)
        else:
            purity_scores.append(0)
    
    bars = axes[1, 1].bar(unique_labels, purity_scores, alpha=0.8, color='skyblue')
    axes[1, 1].set_xlabel('Cluster Label')
    axes[1, 1].set_ylabel('Purity')
    axes[1, 1].set_title('Cluster Purity (Proportion of Most Common Ground Truth Label)')
    axes[1, 1].set_ylim([0, 1.1])
    axes[1, 1].set_xticks(unique_labels)
    axes[1, 1].set_xticklabels([f'C{i}' for i in unique_labels])
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add values on bars
    for i, v in enumerate(purity_scores):
        axes[1, 1].text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('cluster_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_cluster_time_series(predictions, true_values, pred_labels, true_labels):
    """Plot time series by cluster"""
    
    # Get unique labels
    unique_labels = np.unique(pred_labels)
    n_clusters = len(unique_labels)
    
    # Calculate subplot layout
    n_cols = min(3, n_clusters)
    n_rows = (n_clusters + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    time_idx = np.arange(len(predictions))
    
    for idx, label in enumerate(unique_labels):
        row = idx // n_cols
        col = idx % n_cols
        
        # Get data for this cluster
        mask = pred_labels == label
        cluster_true = true_values[mask]
        cluster_pred = predictions[mask]
        cluster_time = time_idx[mask]
        
        # Sort by time
        sort_idx = np.argsort(cluster_time)
        cluster_time = cluster_time[sort_idx]
        cluster_true = cluster_true[sort_idx]
        cluster_pred = cluster_pred[sort_idx]
        
        axes[row, col].plot(cluster_time, cluster_true, 'b-', alpha=0.7, label='Ground Truth', linewidth=1.5)
        axes[row, col].plot(cluster_time, cluster_pred, 'r-', alpha=0.7, label='Predictions', linewidth=1.5)
        axes[row, col].fill_between(cluster_time, cluster_true, cluster_pred, alpha=0.2, color='gray')
        
        axes[row, col].set_title(f'Cluster {label} (Samples: {len(cluster_true)})')
        axes[row, col].set_xlabel('Time Step')
        axes[row, col].set_ylabel('Value')
        axes[row, col].legend(loc='best')
        axes[row, col].grid(True, alpha=0.3)
        
        # Calculate RMSE for this cluster
        cluster_rmse = np.sqrt(mean_squared_error(cluster_true, cluster_pred))
        axes[row, col].text(0.05, 0.95, f'RMSE: {cluster_rmse:.4f}', 
                           transform=axes[row, col].transAxes, 
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Hide unused subplots
    for idx in range(len(unique_labels), n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('cluster_time_series.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_results(metrics, predictions, true_values, pred_labels, true_labels):
    """Save results to files"""
    
    print("\n" + "=" * 60)
    print("Saving Results")
    print("=" * 60)
    
    # 1. Create results DataFrame
    results_df = pd.DataFrame({
        'Time_Index': np.arange(len(predictions)),
        'True_Value': true_values,
        'Prediction': predictions,
        'True_Cluster': true_labels,
        'Pred_Cluster': pred_labels,
        'Error': predictions - true_values,
        'Absolute_Error': np.abs(predictions - true_values),
        'Squared_Error': (predictions - true_values) ** 2
    })
    
    # Save detailed prediction results
    results_df.to_csv('prediction_results.csv', index=False)
    print("✓ Detailed prediction results saved to: prediction_results.csv")
    
    # 2. Save evaluation metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv('evaluation_metrics.csv', index=False)
    print("✓ Evaluation metrics saved to: evaluation_metrics.csv")
    
    # 3. Save cluster statistics
    cluster_stats = []
    unique_labels = np.unique(pred_labels)
    
    for label in unique_labels:
        mask = pred_labels == label
        cluster_stats.append({
            'Cluster': label,
            'Samples': np.sum(mask),
            'Pred_Mean': np.mean(predictions[mask]),
            'True_Mean': np.mean(true_values[mask]),
            'Pred_Std': np.std(predictions[mask]),
            'True_Std': np.std(true_values[mask]),
            'RMSE': np.sqrt(mean_squared_error(true_values[mask], predictions[mask])),
            'MAE': np.mean(np.abs(true_values[mask] - predictions[mask]))
        })
    
    cluster_stats_df = pd.DataFrame(cluster_stats)
    cluster_stats_df.to_csv('cluster_statistics.csv', index=False)
    print("✓ Cluster statistics saved to: cluster_statistics.csv")
    
    # 4. Save evaluation report
    with open('evaluation_report.txt', 'w') as f:
        f.write("Time Series Prediction Evaluation Report\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Dataset Information:\n")
        f.write(f"  Sample Count: {len(predictions)}\n")
        f.write(f"  Number of Clusters: {len(unique_labels)}\n")
        f.write(f"  Prediction Range: [{predictions.min():.6f}, {predictions.max():.6f}]\n")
        f.write(f"  Ground Truth Range: [{true_values.min():.6f}, {true_values.max():.6f}]\n\n")
        
        f.write("Classification Evaluation Metrics:\n")
        f.write(f"  F1 Score (macro): {metrics['f1_macro']:.6f}\n")
        f.write(f"  F1 Score (micro): {metrics['f1_micro']:.6f}\n")
        f.write(f"  F1 Score (weighted): {metrics['f1_weighted']:.6f}\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.6f}\n")
        f.write(f"  Precision (macro): {metrics['precision_macro']:.6f}\n")
        f.write(f"  Recall (macro): {metrics['recall_macro']:.6f}\n\n")
        
        f.write("Regression Evaluation Metrics:\n")
        f.write(f"  RMSE: {metrics['rmse']:.6f}\n")
        f.write(f"  R² Score: {metrics['r2']:.6f}\n")
        f.write(f"  MAE: {metrics['mae']:.6f}\n")
        f.write(f"  MSE: {metrics['mse']:.6f}\n")
        f.write(f"  Correlation Coefficient: {metrics['correlation']:.6f}\n\n")
        
        f.write("Statistical Metrics:\n")
        f.write(f"  Prediction Mean: {metrics['pred_mean']:.6f}\n")
        f.write(f"  Ground Truth Mean: {metrics['true_mean']:.6f}\n")
        f.write(f"  Prediction Std Dev: {metrics['pred_std']:.6f}\n")
        f.write(f"  Ground Truth Std Dev: {metrics['true_std']:.6f}\n\n")
        
        f.write("Cluster Statistics:\n")
        for i, row in cluster_stats_df.iterrows():
            f.write(f"  Cluster {int(row['Cluster'])}: {int(row['Samples'])} samples, "
                   f"RMSE={row['RMSE']:.4f}, MAE={row['MAE']:.4f}\n")
    
    print("✓ Evaluation report saved to: evaluation_report.txt")
    
    # 5. Print generated files list
    print("\nGenerated Files:")
    print("-" * 30)
    print("  1. confusion_matrix.png - Confusion matrix")
    print("  2. confusion_matrix_normalized.png - Normalized confusion matrix")
    print("  3. elbow_and_silhouette.png - Cluster number selection")
    print("  4. time_series_analysis.png - Time series analysis")
    print("  5. cluster_distributions.png - Cluster distributions")
    print("  6. cluster_time_series.png - Time series by cluster")
    print("  7. prediction_results.csv - Detailed prediction results")
    print("  8. evaluation_metrics.csv - Evaluation metrics")
    print("  9. cluster_statistics.csv - Cluster statistics")
    print("  10. evaluation_report.txt - Evaluation report")

def main():
    """Main function"""
    
    print("=" * 70)
    print("Time Series Prediction Evaluation System")
    print("=" * 70)
    
    # 1. Load data
    print("\nStep 1/6: Loading data...")
    
    # Update these paths to match your actual file locations
    root_path = r"/root/autodl-tmp/SCSformer-main/results/long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp"
    pred_path = os.path.join(root_path, 'pred.npy')
    true_path = os.path.join(root_path, 'true.npy')
    
    # Check if files exist at the specified path, fallback to current directory
    if os.path.exists(pred_path) and os.path.exists(true_path):
        predictions, true_values = load_npy_data(pred_path, true_path)
    else:
        print(f"Warning: Files not found at specified path: {root_path}")
        print("Looking for files in current directory...")
        predictions, true_values = load_npy_data('pred.npy', 'true.npy')
    
    # 2. Clustering analysis
    print("\nStep 2/6: Performing clustering analysis...")
    pred_labels, true_labels, n_clusters = perform_clustering(predictions, true_values,n_clusters=5)
    
    # 3. Calculate evaluation metrics
    print("\nStep 3/6: Calculating evaluation metrics...")
    metrics = calculate_metrics(predictions, true_values, pred_labels, true_labels)
    
    # 4. Visualization
    print("\nStep 4/6: Generating visualizations...")
    
    # Plot confusion matrix
    plot_confusion_matrix(true_labels, pred_labels, n_clusters)
    
    # Plot time series analysis
    plot_time_series_analysis(predictions, true_values, pred_labels, true_labels)
    
    # Plot cluster distributions
    plot_cluster_distributions(predictions, true_values, pred_labels, true_labels, n_clusters)
    
    # Plot time series by cluster
    plot_cluster_time_series(predictions, true_values, pred_labels, true_labels)
    
    # 5. Save results
    print("\nStep 5/6: Saving results...")
    save_results(metrics, predictions, true_values, pred_labels, true_labels)
    
    # 6. Complete
    print("\nStep 6/6: Evaluation completed!")
    print("=" * 70)

if __name__ == "__main__":
    main()