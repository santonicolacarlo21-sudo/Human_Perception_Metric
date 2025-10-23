import argparse
import torch
from tqdm import tqdm
import torch.nn.functional as F
#import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
from parse_config import ConfigParser
from model.metric import compute_metrics  
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path
import data_loader.dataLoader4json as module_data

def normalize_preds(preds):
    # Assicuriamoci che sia tensore PyTorch
    if not torch.is_tensor(preds):
        preds = torch.tensor(preds)

    min_val = preds.min()
    max_val = preds.max()
    
    # Evita divisione per zero
    if max_val == min_val:
        return torch.zeros_like(preds)

    return (preds - min_val) / (max_val - min_val)


def main(config):
    logger = config.get_logger('test')

    hum_perc = config['data_loader']['args']['hum_perc']

    # setup data_loader instances
    data_loader = getattr(module_data, config['data_loader']['type'])(
        json_path=config['data_loader']['args']['json_test'],
        orig_dir=config['data_loader']['args']['orig_test_dir'],
        recon_dir=config['data_loader']['args']['recon_test_dir'],
        batch_size=config['data_loader']['args']['batch_size'],
        shuffle=False,
        validation_split=0.0,
        num_workers=config['data_loader']['args']['num_workers'],
        training=False,
        json_test= config['data_loader']['args']['json_test'],
        orig_test_dir= config['data_loader']['args']['orig_test_dir'],
        recon_test_dir= config['data_loader']['args']['recon_test_dir'],
        hum_perc=hum_perc

    )

    # build model architecture
    model = config.init_obj('arch', module_arch)

    # load checkpoint
    logger.info('Loading checkpoint: {} ...'.format(config.resume))
    # Scegli il device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    checkpoint = torch.load(config.resume, map_location=device)
    state_dict = checkpoint['state_dict']
    #print(state_dict.keys())

    if device == "cuda" and config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)

    
    model.load_state_dict(state_dict)

    # prepare model for testing
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []
    results_dict = {}
    
    # loss
    if hum_perc:
        from model.loss import ContrastiveLoss
        loss_fn = ContrastiveLoss(margin=0.5)
        metric_fns = []  # le metriche continue calcolate dopo
    else:
        from model.loss import contrastive_loss
        loss_fn = contrastive_loss
        metric_fns = [getattr(module_metric, met) for met in config['metrics']]
        metric_totals = {met.__name__: 0.0 for met in metric_fns}

    with torch.no_grad():
        for img1, img2, label, key in tqdm(data_loader):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            out1, out2 = model(img1, img2)

            loss = loss_fn(out1, out2, label)
            batch_size = label.size(0)
            total_loss += loss.item() * batch_size

            if hum_perc:
                preds = F.pairwise_distance(out1, out2).squeeze()
                all_preds.append(preds)
                all_labels.append(label)
                 # Itera su ogni elemento del batch
                for i in range(batch_size):
                    image_name = key[i]  # key è una lista di nomi
                    results_dict[image_name] = {
                        "metrics": {
                            "metric_human_perc_V2": float(preds[i].item()),
                            "label": float(label[i].item())
                        }
                    }
            else:
                for met in metric_fns:
                    metric_totals[met.__name__] += met(out1, out2, label) * batch_size

    n_samples = len(data_loader.sampler)
    log = {'loss': total_loss / n_samples}

    if hum_perc:
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        metrics_test = compute_metrics(all_preds, all_labels, epsilon=0.1)
        log.update({
            'mse': metrics_test['mse'],
            'pearson': metrics_test['pearson'],
            'tol_acc': metrics_test['tol_acc']
        })
    else:
        log.update({name: total / n_samples for name, total in metric_totals.items()})
    # Salva su file JSON
    save_dir = config.save_dir / 'test_outputs'
    save_dir.mkdir(parents=True, exist_ok=True)
    json_path = save_dir / 'predictions.json'

    with open(json_path, 'w') as f:
        json.dump(results_dict, f, indent=4)


    logger.info(log)

    save_dir = config.save_dir / 'test_plots'
    save_dir.mkdir(parents=True, exist_ok=True)

    if hum_perc:
        # Calcola tutte le metriche
        from model.metric import compute_all_metrics

        all_preds_norm = normalize_preds(all_preds)
        metrics_test = compute_all_metrics(all_preds_norm, all_labels)
        log.update(metrics_test)

        # Istogramma delle metriche
        metric_names = ['loss', 'mse', 'mae', 'rmse', 'pearson', 'spearman']
        values = [log['loss']] + [metrics_test[m] for m in metric_names[1:]]


        plt.figure(figsize=(10, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(values)))
        bars = plt.bar(metric_names, values, color=colors, edgecolor='black')
        plt.title("Test Metrics", fontsize=20)
        plt.ylabel("Value", fontsize=18)
        plt.ylim(0, 1)
        #plt.ylim(0, max(values)*1.2)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        for i, val in enumerate(values):
            plt.text(i, val + 0.02, f"{val:.3f}", ha='center', fontsize=16)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_dir / "test_metrics_bar.png")
        plt.close()

        # Scatter plot: distanza vs label
        #preds_np = all_preds_norm.detach().cpu().numpy()
        preds_np = all_preds.detach().cpu().numpy()
        labels_np = all_labels.detach().cpu().numpy()

        plt.figure(figsize=(8, 6))
        plt.scatter(labels_np, preds_np, alpha=0.6, edgecolors='k')
        plt.xlabel("Human Label", fontsize=16)
        plt.ylabel("Predicted Distance", fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.title("Distance vs Human Label", fontsize=18)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_dir / "scatter_distance_vs_label.png")
        plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Template')
    parser.add_argument('-c', '--config', default=None, type=str,
                        help='config file path (default: None)')
    parser.add_argument('-r', '--resume', default=None, type=str,
                        help='path to latest checkpoint (default: None)')
    parser.add_argument('-d', '--device', default=None, type=str,
                        help='indices of GPUs to enable (default: all)')

    config = ConfigParser.from_args(parser)
    main(config)
