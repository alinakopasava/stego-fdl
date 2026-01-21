import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import pytorch_lightning as pl


class StegoDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, label


class StegoDataModule(pl.LightningDataModule):
    def __init__(self, data_dir=r"C:\Studies\steganalysis-fdl\data\my_dataset", batch_size=2, num_workers=4):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def setup(self, stage=None):
        cover_dir = os.path.join(self.data_dir, "cover")
        # Folder z Twojego nowego skryptu LSB 0.5
        stego_dir = os.path.join(self.data_dir, "stego")

        data = []
        image_names = sorted([f for f in os.listdir(cover_dir) if f.endswith('.jpg')])

        for img_name in image_names:
            cover_path = os.path.join(cover_dir, img_name)

            stego_name = img_name.replace('.jpg', '.png')
            stego_path = os.path.join(stego_dir, stego_name)

            if os.path.exists(cover_path) and os.path.exists(stego_path):
                data.append((cover_path, 0))
                data.append((stego_path, 1))

        full_dataset = StegoDataset(data, transform=self.transform)
        total_len = len(full_dataset)

        train_len = int(0.8 * total_len)
        val_len = int(0.1 * total_len)
        test_len = total_len - train_len - val_len

        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset,
            [train_len, val_len, test_len],
            generator=torch.Generator().manual_seed(42)
        )

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, num_workers=self.num_workers)