import os
import torch
import pytorch_lightning as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import confusion_matrix
from huggingface_hub import HfApi

from data.datamodule import StegoDataModule
from models.efficientnet_model import StegoGiantEfficientNet



def create_plots(csv_path):


    try:
        df = pd.read_csv(csv_path).groupby('epoch').last().reset_index()

        plt.figure(figsize=(8, 5))
        plt.plot(df['epoch'], df['train_loss_epoch'], label='Train Loss', marker='o')
        if 'val_loss' in df.columns:
            plt.plot(df['epoch'], df['val_loss'], label='Val Loss', marker='s')
        plt.title('Krzywa Straty (Loss) - Stabilność matematyczna')
        plt.xlabel('Epoka');
        plt.ylabel('Loss')
        plt.legend();
        plt.grid(True)
        plt.savefig('logs/curve_loss.png')
        plt.close()

        plt.figure(figsize=(8, 5))
        if 'train_BinaryAccuracy' in df.columns:
            plt.plot(df['epoch'], df['train_BinaryAccuracy'], label='Train Acc', color='green', marker='o')
        if 'val_BinaryAccuracy' in df.columns:
            plt.plot(df['epoch'], df['val_BinaryAccuracy'], label='Val Acc', color='blue', marker='s')
        plt.axhline(y=0.9, color='r', linestyle='--', label='Cel: 90%')
        plt.title('Krzywa Dokładności (Accuracy) - Postęp detekcji')
        plt.xlabel('Epoka');
        plt.ylabel('Accuracy')
        plt.legend();
        plt.grid(True)
        plt.savefig('logs/curve_accuracy.png')
        plt.close()
    except Exception as e:
        print(f"Błąd podczas generowania wykresów: {e}")


def save_confusion_matrix(model, dm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in dm.val_dataloader():
            y_hat = model(x.to(device))
            y_true.extend(y.cpu().numpy())
            y_pred.extend((torch.sigmoid(y_hat) > 0.5).int().cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cover', 'Stego'], yticklabels=['Cover', 'Stego'])
    plt.title('Macierz Pomyłek (Confusion Matrix)')
    plt.savefig('logs/confusion_matrix_final.png')
    plt.close()


def train():
    torch.set_float32_matmul_precision('high')
    os.makedirs("logs", exist_ok=True)

    dm = StegoDataModule(
        data_dir=r"C:\Studies\steganalysis-fdl\data\my_dataset",
        batch_size=2
    )

    model = StegoGiantEfficientNet(lr=5e-6)

    logger = CSVLogger("logs", name="lsb_final_precision_32")

    callbacks = [
        ModelCheckpoint(monitor='val_BinaryAccuracy', mode='max', save_top_k=1, filename='best-lsb-model'),
        EarlyStopping(monitor='val_BinaryAccuracy', patience=7, mode='max'),
        LearningRateMonitor(logging_interval='epoch')
    ]

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="gpu",
        devices=1,
        precision="32",
        accumulate_grad_batches=32,
        gradient_clip_val=0.5,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10
    )

    trainer.fit(model, dm)


    create_plots(os.path.join(logger.log_dir, "metrics.csv"))


    if trainer.checkpoint_callback.best_model_path:
        best_model = StegoGiantEfficientNet.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
        save_confusion_matrix(best_model, dm)

        final_weights_path = "stego_lsb_model.pt"
        torch.save(best_model.state_dict(), final_weights_path)

        api = HfApi()
        try:
            api.upload_file(
                path_or_fileobj=final_weights_path,
                path_in_repo="stego_lsb_model.pt",
                repo_id="alinakopasava/steganalysis-cnn-alaska-model",
                repo_type="model"
            )
        except Exception as e:
            print(f"HF Error: {e}")


if __name__ == '__main__':
    train()