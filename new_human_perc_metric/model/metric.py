import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import pearsonr, spearmanr

def accuracy_siamese(out1, out2, label, threshold=0.7848):
    with torch.no_grad():
        dist = F.pairwise_distance(out1, out2)
        pred = (dist > threshold).float()
        correct = (pred == label).float().sum()
    return correct.item() / label.size(0)

def compute_metrics(preds, labels, epsilon=0.1):
    """
    Calcola tutte le metriche per label continue [0,1]:
    - MSE indica quanto le distanze predette si avvicinano alle label continue.
    - Pearson correlation ti dice se la rete riesce a catturare la tendenza generale dei valori umani.
    - Tolerance Accuracy ti dà una misura pratica “entro quanto la rete predice valori abbastanza vicini a quelli umani”.
    """
    mse = torch.mean((preds - labels) ** 2).item()
    
    preds_np = preds.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    if np.std(preds_np) == 0 or np.std(labels_np) == 0:
        pearson = 0.0
    else:
        pearson = pearsonr(preds_np, labels_np)[0]
    
    tol_acc = (torch.abs(preds - labels) < epsilon).float().mean().item()
    
    return {"mse": mse, "pearson": pearson, "tol_acc": tol_acc}

def similarity_from_distance(distance, method="inverse"):
    if method == "inverse":
        return 1 / (1 + distance)
    elif method == "exp":
        return torch.exp(-distance)
    elif method == "linear":
        max_dist = torch.max(distance)
        return 1 - (distance / max_dist)


def mean_squared_error(out1, out2, labels):
    distances = F.pairwise_distance(out1, out2)
    # prendo il max valore osservato tra la distanza degli embeddind e normalizzo perche pure le label sono normalizzate
    max_val = distances.max().item() if distances.numel() > 0 else 1.0
    preds_norm = distances / max_val
    return torch.mean((labels - preds_norm) ** 2)

def mean_absolute_error_metric(out1, out2, labels):
    distances = F.pairwise_distance(out1, out2)
    # prendo il max valore osservato tra la distanza degli embedding e normalizzo perchè le albel sono normalizzate
    max_val = distances.max().item() if distances.numel() > 0 else 1.0
    preds_norm = distances / max_val
    return torch.mean(torch.abs(labels - preds_norm))


def mse_siamese(out1, out2, labels):
    """MSE tra distanze predette (raw) e labels continue [0,1]"""
    distances = F.pairwise_distance(out1, out2)
    return torch.mean((distances - labels) ** 2).item()

def tol_acc_siamese(out1, out2, labels, epsilon=0.5):
    """Percentuale di predizioni entro epsilon dalle labels (epsilon ridotto per più severità)"""
    distances = F.pairwise_distance(out1, out2)
    return (torch.abs(distances - labels) < epsilon).float().mean().item()

def pearson_siamese(out1, out2, labels):
    """Pearson correlation tra distanze predette (raw) e labels"""
    distances = F.pairwise_distance(out1, out2)
    
    preds_np = distances.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    if np.std(preds_np) == 0 or np.std(labels_np) == 0:
        return 0.0
    corr = pearsonr(preds_np, labels_np)[0]
    # Debug: print solo per primo batch o occasionalmente
    if torch.rand(1) < 0.01:  # 1% probabilità
        print(f"Debug Pearson: corr={corr:.4f}, sample dist={preds_np[0]:.2f}, label={labels_np[0]:.2f}")
    return corr

def mae_siamese(out1, out2, labels):
    """MAE tra distanze predette e labels"""
    distances = F.pairwise_distance(out1, out2)
    return torch.mean(torch.abs(distances - labels)).item()

def rmse_siamese(out1, out2, labels):
    """RMSE tra distanze predette e labels"""
    distances = F.pairwise_distance(out1, out2)
    return torch.sqrt(torch.mean((distances - labels) ** 2)).item()

def spearman_siamese(out1, out2, labels):
    """Spearman correlation tra distanze predette e labels"""
    distances = F.pairwise_distance(out1, out2)
    
    preds_np = distances.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    if np.std(preds_np) == 0 or np.std(labels_np) == 0:
        return 0.0
    return spearmanr(preds_np, labels_np)[0]

def r2_siamese(out1, out2, labels):
    """R² coefficient tra distanze predette e labels"""
    distances = F.pairwise_distance(out1, out2)
    
    preds_np = distances.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    
    ss_res = np.sum((labels_np - preds_np) ** 2)
    ss_tot = np.sum((labels_np - np.mean(labels_np)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)

def compute_all_metrics(preds, labels):
    """Calcola tutte le metriche standard + TolAcc per preds e labels diretti"""
    preds_np = preds.detach().cpu().numpy() if torch.is_tensor(preds) else preds
    labels_np = labels.detach().cpu().numpy() if torch.is_tensor(labels) else labels
    
    mse = np.mean((preds_np - labels_np) ** 2)
    mae = np.mean(np.abs(preds_np - labels_np))
    rmse = np.sqrt(mse)
    
    tol_acc = np.mean(np.abs(preds_np - labels_np) < 0.5)  # epsilon=0.5
    
    from scipy.stats import pearsonr, spearmanr
    if np.std(preds_np) == 0 or np.std(labels_np) == 0:
        pearson = 0.0
        spearman = 0.0
    else:
        pearson = pearsonr(preds_np, labels_np)[0]
        spearman = spearmanr(preds_np, labels_np)[0]
    
    ss_res = np.sum((labels_np - preds_np) ** 2)
    ss_tot = np.sum((labels_np - np.mean(labels_np)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'tol_acc': tol_acc,
        'pearson': pearson,
        'spearman': spearman,
        'r2': r2
    }
