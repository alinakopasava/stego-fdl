import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
import pytorch_lightning as pl


class XuNet(pl.LightningModule):
    def __init__(self, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr

        self.hpf = nn.Conv2d(1, 1, kernel_size=5, padding=2, bias=False)
        self._set_kv_filter()

        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(8)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

        self.conv3 = nn.Conv2d(16, 32, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(32)

        self.conv4 = nn.Conv2d(32, 64, kernel_size=1, bias=False)
        self.bn4 = nn.BatchNorm2d(64)

        self.conv5 = nn.Conv2d(64, 128, kernel_size=1, bias=False)
        self.bn5 = nn.BatchNorm2d(128)

        self.fc = nn.Linear(128, 1)


        metrics = torchmetrics.MetricCollection([
            torchmetrics.Accuracy(task="binary"),
            torchmetrics.AUROC(task="binary"),
            torchmetrics.Precision(task="binary"),
            torchmetrics.Recall(task="binary")
        ])
        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")

    def _set_kv_filter(self):
        kv_filter = torch.tensor([
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1]
        ], dtype=torch.float32) / 12.0
        self.hpf.weight.data[0, 0] = kv_filter
        self.hpf.weight.requires_grad = False

    def forward(self, x):
        x = self.hpf(x)
        x = torch.abs(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.tanh(x)
        x = F.avg_pool2d(x, kernel_size=5, stride=2, padding=2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, kernel_size=5, stride=2, padding=2)

        for conv, bn in zip([self.conv3, self.conv4, self.conv5],
                            [self.bn3, self.bn4, self.bn5]):
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = F.avg_pool2d(x, kernel_size=5, stride=2, padding=2)

        # Global Average Pooling
        x = F.avg_pool2d(x, kernel_size=x.shape[2:])
        x = x.view(x.size(0), -1)
        return self.fc(x).squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)

        loss = F.binary_cross_entropy_with_logits(y_hat, y.float() * 0.9 + 0.05)

        preds = torch.sigmoid(y_hat)
        self.train_metrics.update(preds, y)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        output = self.train_metrics.compute()
        self.log_dict(output, prog_bar=True)
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.binary_cross_entropy_with_logits(y_hat, y.float())

        preds = torch.sigmoid(y_hat)
        self.val_metrics.update(preds, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        output = self.val_metrics.compute()
        self.log_dict(output, prog_bar=True)
        self.val_metrics.reset()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)