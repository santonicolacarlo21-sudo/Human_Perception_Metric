import argparse
import collections
import torch
import numpy as np
import data_loader.data_loaders as module_data
from data_loader.data_loaders import SiameseDataLoader
from data_loader.data_loaders import SiameseDataset
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
from parse_config import ConfigParser
from trainer import Trainer
from utils import prepare_device
from sklearn.model_selection import KFold
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy.interpolate import make_interp_spline
from model.metric import compute_metrics
from torchvision import transforms
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# fix random seeds for reproducibility
SEED = 123
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)

def main(config):
    logger = config.get_logger('train')
    hum_perc = config['data_loader']['args']['hum_perc']

    # setup data_loader instances
    #data_loader = config.init_obj('data_loader', module_data) # istanzia e crea il dataloader
    #valid_data_loader = data_loader.split_validation() 
    data_loader = SiameseDataLoader(
        json_path=config['data_loader']['args']['json_path'],
        orig_dir=config['data_loader']['args']['orig_dir_train'],
        recon_dir=config['data_loader']['args']['recon_dir_train'],
        batch_size=config['data_loader']['args']['batch_size'],
        hum_perc=hum_perc,
        training=True
        
    )

    valid_data_loader = SiameseDataLoader(
        json_path=config['data_loader']['args']['json_path'],
        orig_dir=config['data_loader']['args']['orig_dir_val'],
        recon_dir=config['data_loader']['args']['recon_dir_val'],
        batch_size=config['data_loader']['args']['batch_size'],
        hum_perc=hum_perc,
        training=True
        
    )

    # build model architecture
    model = config.init_obj('arch', module_arch)
    logger.info(model)

    # prepare device
    device, device_ids = prepare_device(config['n_gpu'])
    model = model.to(device)
    if len(device_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=device_ids)

    # build optimizer, scheduler
    trainable_params = filter(lambda p: p.requires_grad, model.parameters()) # filtrriamo per non aggiornare i parametri congelati
    optimizer = config.init_obj('optimizer', torch.optim, trainable_params) #adam ottimo per aggiornare i pesi riducendo la loss per Siamese
    lr_scheduler = config.init_obj('lr_scheduler', torch.optim.lr_scheduler, optimizer) # riduce ogni 50 epoche la velocità di apprendimento

    if hum_perc:
        # generalized contrastive loss
        from model.loss import ContrastiveLoss
        criterion = ContrastiveLoss(margin=0.5)
        metrics = []

        trainer = Trainer(model, criterion, metrics, optimizer,
                      config=config,
                      device=device,
                      data_loader=data_loader,
                      valid_data_loader=valid_data_loader,
                      lr_scheduler=lr_scheduler)

        trainer.train()
        # Train validation metrics
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for img1, img2, label in data_loader:
                img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                out1, out2 = model(img1, img2)
                preds = F.pairwise_distance(out1, out2).squeeze()
                all_preds.append(preds)
                all_labels.append(label)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        metrics_train = compute_metrics(all_preds, all_labels, epsilon=0.1)
        logger.info(f"Train metrics: MSE={metrics_train['mse']:.4f}, Pearson={metrics_train['pearson']:.4f}, TolAcc={metrics_train['tol_acc']:.4f}")
        # MSE vicine a  le distanze predette rispettano bene le label continue.
        #           indica quanto le distanze predette si avvicinano alle label continue.
        # Pearson Correlazione lineare tra le distanze predette e le label normalizzate, vicine a 1 le predizioni sono buone
        #         serve per dire se la rete riesce a catturare la tendenza generale dei valori umani.
        #  TolAcc percentuale di predizioni entro epsilon dalla label, più è vicino a 1 e meglio è
        #         dà una misura pratica “entro quanto la rete predice valori abbastanza vicini a quelli umani”.
        # Validation metrics
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for img1, img2, label in valid_data_loader:
                img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                out1, out2 = model(img1, img2)
                # pairwise distance come predizione
                preds = F.pairwise_distance(out1, out2).squeeze()
                all_preds.append(preds)
                all_labels.append(label)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        metrics_val = compute_metrics(all_preds, all_labels, epsilon=0.1)
        logger.info(f"Validation metrics: MSE={metrics_val['mse']:.4f}, Pearson={metrics_val['pearson']:.4f}, TolAcc={metrics_val['tol_acc']:.4f}")

    else:
        # contrastive loss classica
        from model.loss import contrastive_loss
        criterion = contrastive_loss
        metrics = [getattr(module_metric, met) for met in config['metrics']]

        trainer = Trainer(model, criterion, metrics, optimizer,
                        config=config,
                        device=device,
                        data_loader=data_loader,
                        valid_data_loader=valid_data_loader,
                        lr_scheduler=lr_scheduler)

        trainer.train()
        # ROC curve
        best_thresh = evaluate_thresholds(model, valid_data_loader, device)
        #evaluate_metrics(model, valid_data_loader, device, best_thresh)



def main_kfold(config, k_folds):
    logger = config.get_logger('train')
    logger.info(f"Starting {k_folds}-Fold Cross Validation...")

    hum_perc = config['data_loader']['args']['hum_perc']


    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    # Istanzia direttamente il dataset
    dataset = SiameseDataset(
        json_path=config['data_loader']['args']['json_path'],
        orig_dir=config['data_loader']['args']['orig_dir_train'],
        recon_dir=config['data_loader']['args']['recon_dir_train'],
        json_test=config['data_loader']['args']['json_test'],
        orig_test_dir=config['data_loader']['args']['orig_dir_val'],
        recon_test_dir=config['data_loader']['args']['recon_dir_val'],
        transform=transform,
        training=True,
        hum_perc=hum_perc
        
    )

    logger.info(f"Numero di campioni nel dataset: {len(dataset)}")
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=SEED)
    all_fold_metrics = []
    all_fold_metrics_not_human = []


    for fold, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(dataset)))):
        logger.info(f"\n===== FOLD {fold+1}/{k_folds} =====")

        train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)

        train_loader = torch.utils.data.DataLoader(
            dataset, batch_size=config['data_loader']['args']['batch_size'],
            sampler=train_sampler, num_workers=config['data_loader']['args']['num_workers']
        )

        val_loader = torch.utils.data.DataLoader(
            dataset, batch_size=config['data_loader']['args']['batch_size'],
            sampler=val_sampler, num_workers=config['data_loader']['args']['num_workers']
        )

        # build model
        model = config.init_obj('arch', module_arch)
        device, device_ids = prepare_device(config['n_gpu'])
        model = model.to(device)
        if len(device_ids) > 1:
            model = torch.nn.DataParallel(model, device_ids=device_ids)

        # loss, optimizer, scheduler
        if hum_perc:
            from model.loss import ContrastiveLoss
            criterion = ContrastiveLoss(margin=0.5)
            metrics = [getattr(module_metric, met) for met in ['mse_siamese', 'mae_siamese', 'rmse_siamese', 'tol_acc_siamese', 'pearson_siamese', 'spearman_siamese', 'r2_siamese']]
        else:
            from model.loss import contrastive_loss
            criterion = contrastive_loss
            metrics = [getattr(module_metric, met) for met in config['metrics']]

        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = config.init_obj('optimizer', torch.optim, trainable_params)
        lr_scheduler = config.init_obj('lr_scheduler', torch.optim.lr_scheduler, optimizer)

        # trainer
        trainer = Trainer(model, criterion, metrics, optimizer,
                          config=config,
                          device=device,
                          data_loader=train_loader,
                          valid_data_loader=val_loader,
                          lr_scheduler=lr_scheduler)

        log = trainer.train()
        all_fold_metrics.append(log)

        # ROC curve (solo se classificazione)
        if not hum_perc:
            #evaluate_thresholds(model, val_loader, device)
            final_train_loss = trainer.epoch_metrics["train_loss"][-1]
            final_val_loss = trainer.epoch_metrics["val_loss"][-1]
            final_train_acc = trainer.epoch_metrics["train_accuracy"][-1]
            final_val_acc = trainer.epoch_metrics["val_accuracy"][-1]

            all_fold_metrics_not_human.append({
                "fold": fold + 1,
                "train_loss": final_train_loss,
                "val_loss": final_val_loss,
                "train_accuracy": final_train_acc,
                "val_accuracy": final_val_acc
            })

    # Dopo il ciclo dei fold
    logger.info("\n===== K-FOLD SUMMARY =====")
    metric_names = ['loss'] + [met.__name__ for met in metrics]
    fold_results = {name: [] for name in metric_names}

    for fold_log in all_fold_metrics:
        for name in metric_names:
            val_key = f'val_{name}' if f'val_{name}' in fold_log else name
            val = fold_log.get(val_key, 0)

            # Normalizzazione Min-Max dei valori
            if isinstance(val, (list, np.ndarray, torch.Tensor)):
                val_arr = torch.tensor(val).float() if torch.is_tensor(val) else torch.tensor(np.array(val)).float()
                min_val = val_arr.min()
                max_val = val_arr.max()
                if max_val > min_val:
                    val_arr = (val_arr - min_val) / (max_val - min_val)
                else:
                    val_arr = torch.zeros_like(val_arr)
                val = val_arr.mean().item()  # riduco a scalare
            fold_results[name].append(val)

    # Calcolo media e std
    summary = {}
    for name in metric_names:
        values = fold_results[name]
        logger.info(f"\n{name.upper():<15} per Fold:")
        for i, val in enumerate(values):
            logger.info(f"  Fold {i+1}: {val:.4f}")
        
        mean = np.mean(values)
        std = np.std(values)
        summary[name] = {'mean': mean, 'std': std}
        logger.info(f"{name.upper():<15} Mean: {mean:.4f} | Std: {std:.4f}")


    # Salva istogramma
    save_dir = config.save_dir / 'kfold_plots'
    save_dir.mkdir(parents=True, exist_ok=True)

    def plot_metric_bar(metric_name, values):
        plt.figure(figsize=(8, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(values)))
        bars = plt.bar(range(1, len(values)+1), values, color=colors, edgecolor='black')
        plt.title(f"{metric_name} per Fold", fontsize=16)
        plt.xlabel("Fold", fontsize=14)
        plt.ylabel(metric_name, fontsize=14)
        plt.xticks(range(1, len(values)+1))
        plt.ylim(0, 1 if metric_name != 'loss' else max(values)*1.2)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.legend([f"{metric_name}"], loc='upper left')
        for i, val in enumerate(values):
            plt.text(i+1, val + 0.01, f"{val:.2f}", ha='center', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_dir / f"{metric_name}_per_fold.png")
        plt.close()

    for name in metric_names:
        plot_metric_bar(name, fold_results[name])


    if not hum_perc and all_fold_metrics_not_human:
        folds = [m['fold'] for m in all_fold_metrics_not_human]
        val_losses = [m['val_loss'] for m in all_fold_metrics_not_human]
        val_accuracies = [m['val_accuracy'] for m in all_fold_metrics_not_human]

        loss_mean = np.mean(val_losses)
        loss_std = np.std(val_losses)
        acc_mean = np.mean(val_accuracies)
        acc_std = np.std(val_accuracies)

        logger.info(f"\n===== Risultati K-Fold =====")
        for i, m in enumerate(all_fold_metrics_not_human):
            logger.info(f"Fold {m['fold']}: Loss={m['val_loss']:.4f}, Accuracy={m['val_accuracy']:.4f}")
        logger.info(f"\nLoss medio: {loss_mean:.4f} ± {loss_std:.4f}")
        logger.info(f"Accuracy media: {acc_mean:.4f} ± {acc_std:.4f}")

        # Salvataggio grafici
        save_dir = Path("plot/kfold_plots")
        save_dir.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.bar(folds, val_losses, color='tomato')
        plt.title("Validation Loss per Fold")
        plt.xlabel("Fold")
        plt.ylabel("Loss")
        plt.xticks(folds)
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.bar(folds, val_accuracies, color='mediumseagreen')
        plt.title("Validation Accuracy per Fold")
        plt.xlabel("Fold")
        plt.ylabel("Accuracy")
        plt.xticks(folds)
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(save_dir / 'kfold_loss_accuracy.png')
        plt.close()

        logger.info(f"Grafico salvato in: {save_dir / 'kfold_loss_accuracy.png'}")






def evaluate_thresholds(model, dataloader, device):
    model.eval()
    all_labels, all_dists = [], []

    with torch.no_grad():
        for img1, img2, label in dataloader:
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            out1, out2 = model(img1, img2)
            dist = F.pairwise_distance(out1, out2)
            all_labels.extend(label.cpu().numpy())
            all_dists.extend(dist.cpu().numpy())

    # Calcolo ROC
    fpr, tpr, thresholds = roc_curve(all_labels, all_dists)
    roc_auc = auc(fpr, tpr)

    # Rimuovi duplicati da false positive rate e true positive rate per spline
    fpr_unique, idx = np.unique(fpr, return_index=True)
    tpr_unique = tpr[idx]

    # Interpolazione per curva smooth
    fpr_new = np.linspace(fpr_unique.min(), fpr_unique.max(), 300)
    tpr_smooth = make_interp_spline(fpr_unique, tpr_unique)(fpr_new)

    # Plot ROC smooth
    plt.figure()
    plt.plot(fpr_new, tpr_smooth, label=f'ROC curve (area = {roc_auc:.2f})', color='blue')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig("roc_curve_smooth.png", dpi=300, facecolor='white')
    #plt.show()

    # Trova threshold ottimale (Youden’s J statistic)
    J = tpr - fpr
    ix = J.argmax()
    best_thresh = thresholds[ix]
    print(f"Best threshold = {best_thresh:.4f}")

    return best_thresh

def evaluate_metrics(model, dataloader, device, threshold):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for img1, img2, label in dataloader:
            img1, img2 = img1.to(device), img2.to(device)
            label = label.to(device)

            out1, out2 = model(img1, img2)
            distance = F.pairwise_distance(out1, out2)

            prediction = (distance < threshold).int()
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(prediction.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds) #percentuale di predizioni corrette sul totale TP+TN/TP+TN+FP+FN
    prec = precision_score(all_labels, all_preds) #quando il modello dice "simili" quanto spesso ha ragioene TP/TP+FP
    rec = recall_score(all_labels, all_preds) # quante coppie simili riesce a trovate il modello TP/TP+FN
    f1 = f1_score(all_labels, all_preds) # quanto è bilanciato il modello tra precision e recall

    print(f"\nValutazione con threshold ottimale = {threshold:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Template')
    parser.add_argument('-c', '--config', default=None, type=str,
                        help='config file path (default: None)')
    parser.add_argument('-r', '--resume', default=None, type=str,
                        help='path to latest checkpoint (default: None)')
    parser.add_argument('-d', '--device', default=None, type=str,
                        help='indices of GPUs to enable (default: all)')
    parser.add_argument('--k_fold', default=0, type=int,
                        help='Number of folds for K-Fold CV (default: 0, disabled)')

    # custom cli options
    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--lr', '--learning_rate'], type=float, target='optimizer;args;lr'),
        CustomArgs(['--bs', '--batch_size'], type=int, target='data_loader;args;batch_size')
    ]

    # qui passo il parser, non gli args
    config = ConfigParser.from_args(parser, options)

    # poi faccio il parse degli args veri
    args = parser.parse_args()

    if args.k_fold > 0:
        main_kfold(config, args.k_fold)
    else:
        main(config)
