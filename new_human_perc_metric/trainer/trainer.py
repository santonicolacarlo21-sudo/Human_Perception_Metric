import numpy as np
import torch
from torchvision.utils import make_grid
from base import BaseTrainer
from utils import inf_loop, MetricTracker
import json
from pathlib import Path
import torch.nn.functional as F
import logging


class Trainer(BaseTrainer):
    """
    Trainer class
    """
    def __init__(self, model, criterion, metric_ftns, optimizer, config, device,
                 data_loader, valid_data_loader=None, lr_scheduler=None, len_epoch=None):
        super().__init__(model, criterion, metric_ftns, optimizer, config)
        self.config = config
        self.device = device
        self.data_loader = data_loader
        if len_epoch is None:
            # epoch-based training
            self.len_epoch = len(self.data_loader)
        else:
            # iteration-based training
            self.data_loader = inf_loop(data_loader)
            self.len_epoch = len_epoch
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.lr_scheduler = lr_scheduler
        self.log_step = int(np.sqrt(data_loader.batch_size))

        self.train_metrics = MetricTracker('loss', *[m.__name__ for m in self.metric_ftns], writer=self.writer)
        self.valid_metrics = MetricTracker('loss', *[m.__name__ for m in self.metric_ftns], writer=self.writer)

        self.epoch_metrics = {
            "train_accuracy": [],
            "val_accuracy": [],
            "train_loss": [],
            "val_loss": []
        }

        # Path per salvare il file JSON
        self.metrics_path = config.save_dir / 'metrics'
        self.metrics_path.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.metrics_path / 'metrics.json'



    def _train_epoch(self, epoch):
        self.model.train()
        self.train_metrics.reset()

        for batch_idx, (img1, img2, label) in enumerate(self.data_loader):
            img1, img2, label = img1.to(self.device), img2.to(self.device), label.to(self.device)

            self.optimizer.zero_grad()
            out1, out2 = self.model(img1, img2)
            loss = self.criterion(out1, out2, label)
            loss.backward()
            self.optimizer.step()

            #self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            self.writer.set_step(epoch)
            self.train_metrics.update('loss', loss.item())

            # Calcolo metriche
            for met in self.metric_ftns:
                self.train_metrics.update(met.__name__, met(out1, out2, label))

            if batch_idx % self.log_step == 0:
                self.logger.debug(f'Train Epoch: {epoch} {self._progress(batch_idx)} Loss: {loss.item():.6f}')
                self.writer.add_image('img1', make_grid(img1.cpu(), nrow=8, normalize=True))
                self.writer.add_image('img2', make_grid(img2.cpu(), nrow=8, normalize=True))

            if batch_idx == self.len_epoch:
                break

            # calcoliamo la distanza tra gli embedding
            #self.log_distance_stats(out1, out2, label, self.logger, prefix="train")
            #self.log_pair_distances(logging.getLogger(), out1, out2, label, step=epoch*len(self.data_loader)+batch_idx)


        log = self.train_metrics.result()
        
        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log.update(**{f'val_{k}': v for k, v in val_log.items()})
        print("Log keys:", log.keys())
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        # Estrai le metriche
        train_loss = log.get('loss', 0)
        train_acc = log.get('accuracy_siamese', 0) 
        for met in self.metric_ftns:
            met_name = met.__name__
            if f"train_{met_name}" not in self.epoch_metrics:
                self.epoch_metrics[f"train_{met_name}"] = []
            self.epoch_metrics[f"train_{met_name}"].append(log.get(met_name, 0))

        self.epoch_metrics["train_loss"].append(train_loss)
        self.epoch_metrics["train_accuracy"].append(train_acc)

        if self.do_validation:
            val_loss = log.get('val_loss', 0)
            val_acc = log.get('val_accuracy_siamese', 0)
            for met in self.metric_ftns:
                met_name = met.__name__
                if f"val_{met_name}" not in self.epoch_metrics:
                    self.epoch_metrics[f"val_{met_name}"] = []
                self.epoch_metrics[f"val_{met_name}"].append(log.get(f'val_{met_name}', 0))
            self.epoch_metrics["val_loss"].append(val_loss)
            self.epoch_metrics["val_accuracy"].append(val_acc)

        # Salva su file JSON
        # Converti numpy types a float per JSON
        metrics_to_save = {k: [float(v) for v in vals] for k, vals in self.epoch_metrics.items()}
        with open(self.metrics_file, 'w') as f:
            json.dump(metrics_to_save, f, indent=4)


        return log

    def _valid_epoch(self, epoch):
        self.model.eval()
        self.valid_metrics.reset()

        with torch.no_grad():
            for batch_idx, (img1, img2, label) in enumerate(self.valid_data_loader):
                img1, img2, label = img1.to(self.device), img2.to(self.device), label.to(self.device)

                out1, out2 = self.model(img1, img2)
                loss = self.criterion(out1, out2, label)

                #self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
                self.writer.set_step(epoch, 'valid')
                self.valid_metrics.update('loss', loss.item())

                for met in self.metric_ftns:
                    self.valid_metrics.update(met.__name__, met(out1, out2, label))

                self.writer.add_image('val_img1', make_grid(img1.cpu(), nrow=8, normalize=True))
                self.writer.add_image('val_img2', make_grid(img2.cpu(), nrow=8, normalize=True))

                # calcoliamo la distanza tra gli embedding
                #self.log_distance_stats(out1, out2, label, self.logger, prefix="val")
                #self.log_pair_distances(logging.getLogger(), out1, out2, label, step=epoch*len(self.data_loader)+batch_idx)


        for name, p in self.model.named_parameters():
            if p.requires_grad and torch.isfinite(p).all() and p.numel() > 0:
                self.writer.add_histogram(name, p.detach().cpu().view(-1), bins=30)
            #else:
            #    self.logger.warning(f"Skipping histogram for {name}: invalid or non-finite tensor")
        
        return self.valid_metrics.result()


    def _progress(self, batch_idx):
        base = '[{}/{} ({:.0f}%)]'
        if hasattr(self.data_loader, 'n_samples'):
            current = batch_idx * self.data_loader.batch_size
            total = self.data_loader.n_samples
        else:
            current = batch_idx
            total = self.len_epoch
        return base.format(current, total, 100.0 * current / total)

    # una vale l'altra. Una è puntuale e l'altra mediata
    def log_distance_stats(self, out1, out2, label, logger, prefix="train"):
        dist = F.pairwise_distance(out1, out2)

        same_mask = (label == 0)
        diff_mask = (label == 1)

        if same_mask.any():
            mean_same = dist[same_mask].mean().item()
        else:
            mean_same = float('nan')

        if diff_mask.any():
            mean_diff = dist[diff_mask].mean().item()
        else:
            mean_diff = float('nan')

        logger.info(f"{prefix} avg dist (same=0): {mean_same:.4f}, (diff=1): {mean_diff:.4f}")

    def log_pair_distances(self, logger, out1, out2, labels, step):
        distances = torch.norm(out1 - out2, p=2, dim=1)
        similar_dist = distances[labels == 0]  # coppie simili
        dissimilar_dist = distances[labels == 1]  # coppie diverse

        mean_similar = similar_dist.mean().item() if len(similar_dist) > 0 else 0
        mean_dissimilar = dissimilar_dist.mean().item() if len(dissimilar_dist) > 0 else 0

        logger.info(f"Step {step}: Mean Similar Distance = {mean_similar:.4f}, "
                    f"Mean Dissimilar Distance = {mean_dissimilar:.4f}")

