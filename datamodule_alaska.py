import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
from PIL import Image
import torchvision.transforms as T


class StegoDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        cover_dir = self._find_dir(['cover', 'Cover', 'COVER'])
        stego_dir = self._find_dir(['juniward', 'stego', 'Stego', 'JUNIWARD'])

        self.cover_paths = sorted(glob.glob(os.path.join(cover_dir, "*.[pj][np][g]")))
        self.stego_paths = sorted(glob.glob(os.path.join(stego_dir, "*.[pj][np][g]")))

        min_len = min(len(self.cover_paths), len(self.stego_paths))
        self.cover_paths = self.cover_paths[:min_len]
        self.stego_paths = self.stego_paths[:min_len]

        self.all_paths = self.cover_paths + self.stego_paths
        self.labels = [0] * len(self.cover_paths) + [1] * len(self.stego_paths)

    def _find_dir(self, names):
        for name in names:
            full_path = os.path.join(self.data_dir, name)
            if os.path.exists(full_path):
                return full_path
        return None

    def __len__(self):
        return len(self.all_paths)

    def __getitem__(self, idx):
        img_path = self.all_paths[idx]
        label = self.labels[idx]
        img = Image.open(img_path).convert('L')  # Skala szarości dla Xu-Net
        if self.transform:
            img = self.transform(img)
        return img, label


class StegoDataModule(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size=16, num_workers=0):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = T.Compose([
            T.ToTensor(),
        ])

    def setup(self, stage=None):
        full_dataset = StegoDataset(self.data_dir, transform=self.transform)

        train_size = int(0.8 * len(full_dataset))
        val_size = int(0.1 * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size

        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, num_workers=self.num_workers)