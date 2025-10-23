#!/usr/bin/env python3
"""
Script per valutazione completa del modello Siamese con metriche di similarità
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model.metric import (
    similarity_from_distance, mean_squared_error, mean_absolute_error_metric
)

from data_loader.data_loaders import SiameseDataLoader

def load_model_and_config(checkpoint_path):
    """Carica il modello e la configurazione dal checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Carica il modello
    config = checkpoint['config']
    model_class = getattr(__import__('model.model', fromlist=[config['arch']['type']]), 
                         config['arch']['type'])
    model = model_class(**config['arch']['args'])
    model.load_state_dict(checkpoint['state_dict'])
    
    return model, config


def evaluate_comprehensive(model, data_loader, device='cpu', save_plots=True, output_dir=None):
    """
    Valutazione completa del modello con tutte le metriche implementate
    
    Returns:
        dict: Dizionario con tutte le metriche calcolate
    """
    model.eval()
    model.to(device)
    
    all_similarities_pred = []
    all_labels = []
    all_distances = []
    
    metrics_accumulator = {
        'pearson_corr': [],
        'spearman_corr': [],
        'mse': [],
        'mae': [],
        'tolerance_acc_01': [],
        'tolerance_acc_05': [],
        'tolerance_acc_02': [],
        'r2': [],
        'ranking_acc_top5': [],
        'ranking_acc_top10': []
    }
    
    print("Evaluating model...")
    with torch.no_grad():
        for batch_idx, (img1, img2, labels) in enumerate(tqdm(data_loader)):
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            # Forward pass
            out1, out2 = model(img1, img2)
            distances = F.pairwise_distance(out1, out2)
            similarities = similarity_from_distance(distances, method='inverse')
            
            # Accumula per analisi globale
            all_similarities_pred.extend(similarities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_distances.extend(distances.cpu().numpy())
            
            # Calcola metriche per batch
            if len(labels) > 1:  # Skip batch con un solo elemento
                metrics_accumulator['mse'].append(mean_squared_error(out1, out2, labels))
                metrics_accumulator['mae'].append(mean_absolute_error_metric(out1, out2, labels))
    
    # Converti in numpy per analisi finale
    all_similarities_pred = np.array(all_similarities_pred)
    all_labels = np.array(all_labels)
    all_distances = np.array(all_distances)
    
    # Calcola metriche finali
    final_metrics = {}
    for key, values in metrics_accumulator.items():
        if values:
            final_metrics[f'{key}_mean'] = np.mean(values)
            final_metrics[f'{key}_std'] = np.std(values)
    
    # Metriche globali
    #from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import r2_score, mean_squared_error as sklearn_mse, mean_absolute_error as sklearn_mae
    
    final_metrics['global_mse'] = sklearn_mse(all_labels, all_similarities_pred)
    final_metrics['global_mae'] = sklearn_mae(all_labels, all_similarities_pred)
    
    # Analisi della distribuzione
    final_metrics['pred_similarities_mean'] = np.mean(all_similarities_pred)
    final_metrics['pred_similarities_std'] = np.std(all_similarities_pred)
    final_metrics['true_labels_mean'] = np.mean(all_labels)
    final_metrics['true_labels_std'] = np.std(all_labels)
    final_metrics['distances_mean'] = np.mean(all_distances)
    final_metrics['distances_std'] = np.std(all_distances)
    
    if save_plots and output_dir:
        create_evaluation_plots(all_similarities_pred, all_labels, all_distances, output_dir)
    
    return final_metrics, all_similarities_pred, all_labels, all_distances


def create_evaluation_plots(similarities_pred, labels_true, distances, output_dir):
    """Crea grafici per l'analisi delle performance"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.style.use('seaborn-v0_8')
    
    # 1. Scatter plot: Predizioni vs Etichette reali
    plt.figure(figsize=(10, 8))
    plt.scatter(labels_true, similarities_pred, alpha=0.6, s=20)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect correlation')
    plt.xlabel('True Similarity Labels')
    plt.ylabel('Predicted Similarities')
    plt.title('Predicted vs True Similarities')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'similarity_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Distribuzione delle distanze per diversi livelli di similarità
    plt.figure(figsize=(12, 8))
    
    # Dividi in gruppi
    high_sim = distances[labels_true > 0.7]
    med_sim = distances[(labels_true >= 0.3) & (labels_true <= 0.7)]
    low_sim = distances[labels_true < 0.3]
    
    plt.hist(high_sim, bins=50, alpha=0.7, label=f'High similarity (>0.7) - n={len(high_sim)}', color='green')
    plt.hist(med_sim, bins=50, alpha=0.7, label=f'Medium similarity (0.3-0.7) - n={len(med_sim)}', color='orange')
    plt.hist(low_sim, bins=50, alpha=0.7, label=f'Low similarity (<0.3) - n={len(low_sim)}', color='red')
    
    plt.xlabel('Euclidean Distance')
    plt.ylabel('Frequency')
    plt.title('Distance Distribution by Similarity Level')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'distance_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Heatmap di correlazione
    plt.figure(figsize=(8, 6))
    
    # Crea bins per heatmap
    bins_true = np.linspace(0, 1, 11)
    bins_pred = np.linspace(0, 1, 11)
    
    hist_2d, _, _ = np.histogram2d(labels_true, similarities_pred, bins=[bins_true, bins_pred])
    
    sns.heatmap(hist_2d.T, xticklabels=[f'{x:.1f}' for x in bins_true[:-1]], 
                yticklabels=[f'{x:.1f}' for x in bins_pred[:-1]], 
                annot=True, fmt='g', cmap='Blues')
    plt.xlabel('True Similarity')
    plt.ylabel('Predicted Similarity')
    plt.title('2D Histogram: Predicted vs True Similarities')
    plt.savefig(output_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Box plot errori per diversi range di similarità
    plt.figure(figsize=(10, 6))
    
    errors = np.abs(similarities_pred - labels_true)
    
    # Raggruppa errori per livello di similarità vera
    error_groups = {
        'Very Low (0-0.2)': errors[labels_true <= 0.2],
        'Low (0.2-0.4)': errors[(labels_true > 0.2) & (labels_true <= 0.4)],
        'Medium (0.4-0.6)': errors[(labels_true > 0.4) & (labels_true <= 0.6)],
        'High (0.6-0.8)': errors[(labels_true > 0.6) & (labels_true <= 0.8)],
        'Very High (0.8-1.0)': errors[labels_true > 0.8]
    }
    
    # Rimuovi gruppi vuoti
    error_groups = {k: v for k, v in error_groups.items() if len(v) > 0}
    
    plt.boxplot([errors for errors in error_groups.values()], 
                labels=list(error_groups.keys()))
    plt.ylabel('Absolute Error')
    plt.xlabel('True Similarity Range')
    plt.title('Error Distribution by True Similarity Level')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'error_by_similarity.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Siamese Network')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--config', help='Path to config file (if not in checkpoint)')
    parser.add_argument('--output', default='evaluation_results', help='Output directory')
    parser.add_argument('--device', default='cpu', help='Device to use')
    
    args = parser.parse_args()
    
    print("Loading model...")
    model, config = load_model_and_config(args.checkpoint)
    
    print("Loading test data...")
    # Qui dovresti caricare il tuo test dataloader
    hum_perc = config['data_loader']['args']['hum_perc']
    test_loader = SiameseDataLoader(
        json_path=config['data_loader']['args']['json_path'],
        orig_dir=config['data_loader']['args']['orig_dir_val'],
        recon_dir=config['data_loader']['args']['recon_dir_val'],
        batch_size=config['data_loader']['args']['batch_size'],
        hum_perc=hum_perc,
        training=True
        
    )
    
    print("Running evaluation...")
    metrics, pred_sim, true_labels, distances = evaluate_comprehensive(
        model, test_loader, device=args.device, 
        save_plots=True, output_dir=args.output
    )
    
    # Salva i risultati
    # Conversione sicura per JSON
    metrics = {k: float(v) if isinstance(v, (np.generic, np.ndarray)) else v for k, v in metrics.items()}
    output_path = Path(args.output)
    with open(output_path / 'evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("Evaluation completed!")


if __name__ == '__main__':
    main()