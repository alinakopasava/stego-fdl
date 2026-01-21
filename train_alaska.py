import os
import torch
import pytorch_lightning as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import confusion_matrix
from huggingface_hub import HfApi

from data.datamodule_alaska import StegoDataModule
from models.model_alaska import XuNet



def create_separate_plots(csv_path, output_dir="logs"):


    df = pd.read_csv(csv_path)
    df_epoch = df.groupby('epoch').mean().reset_index()


    plt.figure(figsize=(10, 6))
    if 'train_BinaryAccuracy' in df_epoch.columns:
        plt.plot(df_epoch['epoch'], df_epoch['train_BinaryAccuracy'], 'o-', label='Uczenie (Train)', color='#2ecc71')
    if 'val_BinaryAccuracy' in df_epoch.columns:
        plt.plot(df_epoch['epoch'], df_epoch['val_BinaryAccuracy'], 's-', label='Walidacja (Val)', color='#3498db')

    plt.title('Krzywa Accuracy', fontsize=14)
    plt.xlabel('Epoka');
    plt.ylabel('Dokładność')
    plt.legend();
    plt.grid(True, alpha=0.3)
    acc_path = os.path.join(output_dir, "xu_accuracy_curve.png")
    plt.savefig(acc_path, dpi=300);
    plt.close()

    plt.figure(figsize=(10, 6))
    if 'train_loss' in df_epoch.columns:
        plt.plot(df_epoch['epoch'], df_epoch['train_loss'], 'o-', label='Strata Treningowa', color='#e67e22')
    if 'val_loss' in df_epoch.columns:
        plt.plot(df_epoch['epoch'], df_epoch['val_loss'], 's-', label='Strata Walidacyjna', color='#e74c3c')

    plt.title('Krzywa Straty (BCE Loss)', fontsize=14)
    plt.xlabel('Epoka');
    plt.ylabel('Wartość straty')
    plt.legend();
    plt.grid(True, alpha=0.3)
    loss_path = os.path.join(output_dir, "xu_loss_curve.png")
    plt.savefig(loss_path, dpi=300);
    plt.close()

    return acc_path, loss_path


def generate_confusion_matrix(model, dm, output_path="logs/xu_confusion_matrix.png"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dm.val_dataloader():
            y_hat = model(x.to(device))
            y_true.extend(y.cpu().numpy())
            y_pred.extend((torch.sigmoid(y_hat) > 0.5).int().cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=['Cover', 'Stego'], yticklabels=['Cover', 'Stego'])
    plt.title('Macierz Pomyłek')
    plt.ylabel('Klasa prawdziwa');
    plt.xlabel('Predykcja modelu')
    plt.savefig(output_path, dpi=300);
    plt.close()
    return output_path



def run_training():
    torch.set_float32_matmul_precision('high')

    dm = StegoDataModule(
        data_dir=r"C:\Studies\steganalysis-fdl\data\small_dataset",
        batch_size=16
    )

    model = XuNet(lr=1e-3)

    logger = CSVLogger("logs", name="xu_net_experiment")

    callbacks = [
        ModelCheckpoint(monitor='val_BinaryAccuracy', mode='max', save_top_k=1, filename='best-xu-model'),
        LearningRateMonitor(logging_interval='epoch')
    ]

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="gpu",
        devices=1,
        precision="32",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10
    )

    trainer.fit(model, dm)


    csv_file = os.path.join(logger.log_dir, "metrics.csv")

    acc_img, loss_img = create_separate_plots(csv_file, output_dir=logger.log_dir)
    best_model = XuNet.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    cm_img = generate_confusion_matrix(best_model, dm, output_path=os.path.join(logger.log_dir, "xu_cm.png"))

    weights_path = "xu_net_final_weights.pt"
    torch.save(best_model.state_dict(), weights_path)

    api = HfApi()
    repo_id = "alinakopasava/steganalysis-alaska-model"

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

        files_to_send = {
            weights_path: "xu_net_model.pt",
            acc_img: "xu_accuracy.png",
            loss_img: "xu_loss.png",
            cm_img: "xu_confusion_matrix.png"
        }

        for local, remote in files_to_send.items():
            api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo_id)


    except Exception as e:
        print(f" HF Error: {e}")


if __name__ == "__main__":
    run_training()