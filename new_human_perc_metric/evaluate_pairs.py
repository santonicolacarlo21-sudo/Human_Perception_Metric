#!/usr/bin/env python3
"""
Script per valutare il modello siamese su coppie di immagini originali e ricostruite.
Calcola MSE, Pearson e TolAcc per un numero specificato di coppie.
"""

import torch
import torch.nn.functional as F
import json
import argparse
import os
from PIL import Image
import torchvision.transforms as transforms
from model.metric import compute_metrics
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def load_model_and_config(checkpoint_path):
    """Carica modello e config da checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Importa dinamicamente il modello
    model_class = getattr(__import__('model.model', fromlist=[config['arch']['type']]), config['arch']['type'])
    model = model_class(**config['arch']['args'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    return model, config

def evaluate_pairs(model, orig_dir, recon_dir, labels_json, num_pairs, device='cpu'):
    """Valuta num_pairs coppie e calcola metriche"""
    model.to(device)
    
    # Carica labels
    with open(labels_json, 'r') as f:
        labels_data = json.load(f)
    
    # Trasform per immagini (come nel dataset)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Adatta se necessario
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    all_preds = []
    all_labels = []
    evaluated_pairs = []
    
    # Filtra chiavi con immagini esistenti
    valid_keys = []
    for key in labels_data.keys():
        img1_path = os.path.join(orig_dir, key)
        img2_path = os.path.join(recon_dir, key)
        if os.path.exists(img1_path) and os.path.exists(img2_path):
            valid_keys.append(key)
        if len(valid_keys) >= num_pairs:
            break
    
    keys = valid_keys[:num_pairs]
    
    with torch.no_grad():
        for key in keys:
            entry = labels_data[key]
            
            # Calcola label come nel data_loader
            votes = [entry[f"vote_human_{i}"] for i in range(1, 8)]
            mean_val = sum(votes) / len(votes)
            label = torch.tensor(mean_val / 4.0, dtype=torch.float32)
            
            # Carica immagini
            img1_path = os.path.join(orig_dir, key)
            img2_path = os.path.join(recon_dir, key)
            
            img1 = Image.open(img1_path).convert("RGB")
            img2 = Image.open(img2_path).convert("RGB")
            
            img1_tensor = transform(img1).unsqueeze(0).to(device)
            img2_tensor = transform(img2).unsqueeze(0).to(device)
            
            # Predizione
            out1, out2 = model(img1_tensor, img2_tensor)
            pred = F.pairwise_distance(out1, out2).item()
            
            all_preds.append(pred)
            all_labels.append(label.item())
            evaluated_pairs.append((img1, img2, pred, label.item()))
    
    # Calcola metriche
    if all_preds and all_labels:
        from model.metric import compute_all_metrics
        
        metrics = compute_all_metrics(torch.tensor(all_preds), torch.tensor(all_labels))
        print(f"Valutato {len(all_preds)} coppie:")
        print(f"MSE: {metrics['mse']:.4f}")
        print(f"MAE: {metrics['mae']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"TolAcc: {metrics['tol_acc']:.4f}")
        print(f"Pearson: {metrics['pearson']:.4f}")
        print(f"Spearman: {metrics['spearman']:.4f}")
        print(f"R²: {metrics['r2']:.4f}")
        
        # Mostra subplot delle immagini
        show_image_subplots(evaluated_pairs)
    else:
        print("Nessuna coppia valida trovata.")

def show_image_subplots(evaluated_pairs):
    """Mostra subplot delle immagini con predizioni e labels"""
    num_pairs = len(evaluated_pairs)
    if num_pairs == 0:
        return
    
    fig, axes = plt.subplots(num_pairs, 2, figsize=(8, 4 * num_pairs))
    if num_pairs == 1:
        axes = [axes]  # Per gestire il caso singolo
    
    for i, (img1, img2, pred, label) in enumerate(evaluated_pairs):
        axes[i][0].imshow(img1)
        axes[i][0].set_title(f'Original\nPred: {pred:.2f}, Label: {label:.2f}')
        axes[i][0].axis('off')
        
        axes[i][1].imshow(img2)
        axes[i][1].set_title(f'Reconstructed\nDiff: {abs(pred - label):.2f}')
        axes[i][1].axis('off')
    
    plt.tight_layout()
    plt.savefig("evaluated_pairs.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valuta modello siamese su coppie di immagini")
    parser.add_argument('--model_checkpoint', type=str, required=True, help='Path al checkpoint del modello')
    parser.add_argument('--orig_dir', type=str, required=True, help='Cartella immagini originali')
    parser.add_argument('--recon_dir', type=str, required=True, help='Cartella immagini ricostruite')
    parser.add_argument('--labels_json', type=str, required=True, help='Path al file labels.json')
    parser.add_argument('--num_pairs', type=int, default=10, help='Numero di coppie da valutare')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    
    args = parser.parse_args()
    
    model, config = load_model_and_config(args.model_checkpoint)
    evaluate_pairs(model, args.orig_dir, args.recon_dir, args.labels_json, args.num_pairs, args.device)