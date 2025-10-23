#!/usr/bin/env python3
"""
Script per plottare loss, accuracy e Pearson correlation durante il training.
Legge dal file metrics.json salvato dal trainer.
Uso: python plot_metrics.py --metrics_file path/to/metrics.json
"""

import json
import matplotlib.pyplot as plt
import os
import argparse
from pathlib import Path

def plot_training_metrics(metrics_file, save_plot=False):
    """
    Plotta loss, tol_acc_siamese e pearson_siamese per train e validation.
    Se save_plot=True, salva su file invece di mostrare.
    """
    if not os.path.exists(metrics_file):
        print(f"File {metrics_file} non trovato.")
        return

    with open(metrics_file, 'r') as f:
        data = json.load(f)

    # data è un dict con chiavi come 'train_loss', 'val_loss', etc., valori liste
    epochs = list(range(1, len(data.get('train_loss', [])) + 1))

    # Estrai metriche
    train_loss = data.get('train_loss', [])
    val_loss = data.get('val_loss', [])
    train_tol_acc = data.get('train_tol_acc_siamese', [])
    val_tol_acc = data.get('val_tol_acc_siamese', [])
    train_pearson = data.get('train_pearson_siamese', [])
    val_pearson = data.get('val_pearson_siamese', [])
    train_mse = data.get('train_mse_siamese', [])
    val_mse = data.get('val_mse_siamese', [])
    train_mae = data.get('train_mae_siamese', [])
    val_mae = data.get('val_mae_siamese', [])
    train_rmse = data.get('train_rmse_siamese', [])
    val_rmse = data.get('val_rmse_siamese', [])
    train_spearman = data.get('train_spearman_siamese', [])
    val_spearman = data.get('val_spearman_siamese', [])
    train_r2 = data.get('train_r2_siamese', [])
    val_r2 = data.get('val_r2_siamese', [])

    # Assicurati che abbiano la stessa lunghezza
    lengths = [len(train_loss), len(val_loss), len(train_tol_acc), len(val_tol_acc), len(train_pearson), len(val_pearson),
               len(train_mse), len(val_mse), len(train_mae), len(val_mae), len(train_rmse), len(val_rmse),
               len(train_spearman), len(val_spearman), len(train_r2), len(val_r2)]
    min_len = min(lengths) if lengths else 0
    epochs = list(range(1, min_len + 1))
    train_loss = train_loss[:min_len]
    val_loss = val_loss[:min_len]
    train_tol_acc = train_tol_acc[:min_len]
    val_tol_acc = val_tol_acc[:min_len]
    train_pearson = train_pearson[:min_len]
    val_pearson = val_pearson[:min_len]
    train_mse = train_mse[:min_len]
    val_mse = val_mse[:min_len]
    train_mae = train_mae[:min_len]
    val_mae = val_mae[:min_len]
    train_rmse = train_rmse[:min_len]
    val_rmse = val_rmse[:min_len]
    train_spearman = train_spearman[:min_len]
    val_spearman = val_spearman[:min_len]
    train_r2 = train_r2[:min_len]
    val_r2 = val_r2[:min_len]

    # Plot
    plt.figure(figsize=(20, 16))

    plt.subplot(4, 4, 1)
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 2)
    plt.plot(epochs, train_mse, label='Train MSE')
    plt.plot(epochs, val_mse, label='Val MSE')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.title('MSE')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 3)
    plt.plot(epochs, train_mae, label='Train MAE')
    plt.plot(epochs, val_mae, label='Val MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('MAE')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 4)
    plt.plot(epochs, train_rmse, label='Train RMSE')
    plt.plot(epochs, val_rmse, label='Val RMSE')
    plt.xlabel('Epoch')
    plt.ylabel('RMSE')
    plt.title('RMSE')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 5)
    plt.plot(epochs, train_tol_acc, label='Train TolAcc')
    plt.plot(epochs, val_tol_acc, label='Val TolAcc')
    plt.xlabel('Epoch')
    plt.ylabel('TolAcc')
    plt.title('Tolerance Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 6)
    plt.plot(epochs, train_pearson, label='Train Pearson')
    plt.plot(epochs, val_pearson, label='Val Pearson')
    plt.xlabel('Epoch')
    plt.ylabel('Pearson')
    plt.title('Pearson Correlation')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 7)
    plt.plot(epochs, train_spearman, label='Train Spearman')
    plt.plot(epochs, val_spearman, label='Val Spearman')
    plt.xlabel('Epoch')
    plt.ylabel('Spearman')
    plt.title('Spearman Correlation')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 4, 8)
    plt.plot(epochs, train_r2, label='Train R²')
    plt.plot(epochs, val_r2, label='Val R²')
    plt.xlabel('Epoch')
    plt.ylabel('R²')
    plt.title('R² Coefficient')
    plt.legend()
    plt.grid(True)

    # Placeholder per summary
    plt.subplot(4, 4, 9)
    plt.text(0.1, 0.5, f'Final Train Pearson: {train_pearson[-1]:.3f}\nFinal Val Pearson: {val_pearson[-1]:.3f}', fontsize=10)
    plt.title('Summary')
    plt.axis('off')

    plt.tight_layout()
    if save_plot:
        output_file = metrics_file.replace('.json', '_plots.png')
        plt.savefig(output_file)
        print(f"Plot salvato in {output_file}")
    else:
        plt.show()

    plt.tight_layout()
    if save_plot:
        output_file = metrics_file.replace('.json', '_plots.png')
        plt.savefig(output_file)
        print(f"Plot salvato in {output_file}")
    else:
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training metrics from metrics.json")
    parser.add_argument('--metrics_file', type=str, required=True, help='Path to metrics.json file')
    parser.add_argument('--save_plot', action='store_true', help='Save plot to file instead of showing')
    args = parser.parse_args()

    plot_training_metrics(args.metrics_file, save_plot=args.save_plot)