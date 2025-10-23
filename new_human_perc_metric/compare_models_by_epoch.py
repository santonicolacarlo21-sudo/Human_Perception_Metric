#!/usr/bin/env python3
# si danno in input solo le epoche migliore per ogni modello
# si estraggono le metriche sul val,
# si normalizzano per avere tutte la stessa scala
# si invertono le metriche dove i valori più bassi sono i migliori
#  si Per ogni modello, lo script somma tutti i punteggi normalizzati 
#       (inclusi quelli invertiti). Questo produce uno score totale che rappresenta la qualità complessiva del modello
# Il modello con lo score aggregato più alto viene considerato il migliore.
# e l'occhio umano controlla che sia il migliore
"""
Confronta modelli usando metriche di validazione a epoche specificate.
Uso: python compare_models_by_epoch.py --metrics_dir path/to/jsons --epoch_map path/to/epoch_map.json
"""

import os
import json
import argparse
import pandas as pd

VALID_METRICS = [
    'val_loss', 'val_tol_acc_siamese', 'val_pearson_siamese', 'val_spearman_siamese',
    'val_r2_siamese', 'val_mse_siamese', 'val_mae_siamese', 'val_rmse_siamese'
]

MAXIMIZE = {'val_tol_acc_siamese', 'val_pearson_siamese', 'val_spearman_siamese', 'val_r2_siamese'}

def load_metrics_at_epoch(metrics_path, epoch):
    with open(metrics_path, 'r') as f:
        data = json.load(f)
    result = {}
    for key in VALID_METRICS:
        values = data.get(key, [])
        if epoch < len(values):
            result[key] = values[epoch]
        else:
            result[key] = None
    return result

def normalize(df):
    norm_df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            continue
        min_val, max_val = df[col].min(), df[col].max()
        if min_val == max_val:
            norm_df[col] = 1.0
        else:
            norm_df[col] = (df[col] - min_val) / (max_val - min_val)
        if col not in MAXIMIZE:
            norm_df[col] = 1.0 - norm_df[col]
    return norm_df

def compute_model_metric_means(metrics_dir):
    model_means = {}
    for fname in os.listdir(metrics_dir):
        if not fname.endswith('.json'):
            continue
        path = os.path.join(metrics_dir, fname)
        with open(path, 'r') as f:
            data = json.load(f)

        model_name = fname.replace('.json', '')
        metric_means = {}
        for key in VALID_METRICS:
            values = data.get(key, [])
            if values:
                metric_means[key] = sum(values) / len(values)
            else:
                metric_means[key] = None
        model_means[model_name] = metric_means

    df = pd.DataFrame.from_dict(model_means, orient='index')
    print("\n Media per ogni metrica per ciascun modello:")
    print(df.round(4))
    return df


def main(metrics_dir, epoch_map_path):
    with open(epoch_map_path, 'r') as f:
        epoch_map = json.load(f)

    models = []
    rows = []
    for fname, epoch in epoch_map.items():
        path = os.path.join(metrics_dir, fname)
        if not os.path.exists(path):
            print(f" File {fname} non trovato in {metrics_dir}")
            continue
        metrics = load_metrics_at_epoch(path, epoch)
        models.append(fname.replace('.json', ''))
        rows.append(metrics)

    df = pd.DataFrame(rows, index=models)
    norm_df = normalize(df)
    df['score'] = norm_df.sum(axis=1)
    best_model = df['score'].idxmax()

    print("\n Confronto modelli (epoche personalizzate):")
    print(df.round(4))
    print(f"\n Modello migliore: {best_model} (score aggregato: {df.loc[best_model, 'score']:.4f})")

    compute_model_metric_means(metrics_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Confronta modelli usando metriche a epoche specificate")
    parser.add_argument('--metrics_dir', type=str, required=True, help='Cartella con i file metrics.json')
    parser.add_argument('--epoch_map', type=str, required=True, help='File JSON con mappatura filename → epoca')
    args = parser.parse_args()
    main(args.metrics_dir, args.epoch_map)
