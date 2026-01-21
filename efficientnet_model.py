import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import timm


class StegoGiantEfficientNet(pl.LightningModule):
    def __init__(self, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.last_batch = None

        self.preprocessing = nn.Conv2d(1, 30, kernel_size=5, padding=2, bias=False)
        self._initialize_srm_weights()

        self.backbone = timm.create_model('efficientnet_b3', pretrained=True, in_chans=30, num_classes=0)
        self.classifier = nn.Linear(1536, 1)

        metrics = torchmetrics.MetricCollection([
            torchmetrics.Accuracy(task="binary"),
            torchmetrics.AUROC(task="binary"),
            torchmetrics.Precision(task="binary"),
            torchmetrics.Recall(task="binary")
        ])
        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")

    def _initialize_srm_weights(self):
        kernels = [[[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
                   [[0, 1, 0], [1, -4, 1], [0, 1, 0]]]
        with torch.no_grad():
            for i in range(30):
                k = torch.tensor(kernels[i % len(kernels)]).float()
                self.preprocessing.weight[i, 0] = F.pad(k, (1, 1, 1, 1))
        self.preprocessing.weight.requires_grad = False

    def forward(self, x):
        x = self.preprocessing(x)
        x = torch.abs(x)
        x = self.backbone(x)
        return self.classifier(x).squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)

        y_smoothed = y.float() * 0.9 + 0.05
        loss = F.binary_cross_entropy_with_logits(y_hat, y_smoothed)

        self.train_metrics.update(torch.sigmoid(y_hat), y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), prog_bar=True)
        self.train_metrics.reset()
        if self.current_epoch == 5:
            self.preprocessing.weight.requires_grad = True

    def validation_step(self, batch, batch_idx):
        x, y = batch
        if batch_idx == 0: self.last_batch = batch
        y_hat = self(x)
        loss = F.binary_cross_entropy_with_logits(y_hat, y.float())

        self.val_metrics.update(torch.sigmoid(y_hat), y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute(), prog_bar=True)
        self.val_metrics.reset()

        if self.last_batch is not None:
            x, y = self.last_batch
            self.eval()
            with torch.no_grad():
                feat = self.preprocessing(x[0:1].to(self.device))
                noise_map = torch.mean(torch.abs(feat), dim=1).squeeze().cpu().numpy()

            plt.figure(figsize=(6, 6))
            plt.imshow(noise_map, cmap='magma')
            plt.title(f"Epoch {self.current_epoch} Noise Map")
            plt.axis('off')
            os.makedirs("logs/visualizations", exist_ok=True)
            plt.savefig(f"logs/visualizations/epoch_{self.current_epoch:03d}.png")
            plt.close()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return [optimizer], [scheduler]