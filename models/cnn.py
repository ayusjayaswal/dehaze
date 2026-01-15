import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
from losses import l1_plus_sam


class HSIDataset(Dataset):
    def __init__(self, train_dir, clear_dir):
        self.train_dir = Path(train_dir)
        self.clear_dir = Path(clear_dir)
        self.hazy_files = sorted(list(self.train_dir.glob("*.npy")))

    def __len__(self):
        return len(self.hazy_files)

    def __getitem__(self, idx):
        hazy_path = self.hazy_files[idx]
        image_id = hazy_path.stem.split("_")[0]
        clear_path = self.clear_dir / f"{image_id}.npy"

        hazy = np.load(hazy_path).astype(np.float32)
        clear = np.load(clear_path).astype(np.float32)

        hazy = torch.from_numpy(hazy).permute(2, 0, 1)  # (182, 256, 256)
        clear = torch.from_numpy(clear).permute(2, 0, 1)

        return hazy, clear


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class CNNDehazer(nn.Module):
    def __init__(
        self, in_channels=182, out_channels=182, base_channels=64, num_blocks=8
    ):
        super().__init__()

        # Initial feature extraction
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1), nn.ReLU(inplace=True)
        )

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(base_channels * 4) for _ in range(num_blocks)]
        )

        # Decoder
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(
                base_channels * 4, base_channels * 2, 4, stride=2, padding=1
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )

        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(
                base_channels * 2, base_channels, 4, stride=2, padding=1
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # Output layer
        self.output = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, out_channels, 3, padding=1),
        )

    def forward(self, x):
        # Feature extraction
        feat = self.initial(x)

        # Encoder
        enc1 = self.enc1(feat)
        enc2 = self.enc2(enc1)

        # Residual blocks
        res = self.res_blocks(enc2)

        # Decoder
        dec1 = self.dec1(res)
        dec2 = self.dec2(dec1)

        # Output
        out = self.output(dec2)

        return out


def train():
    # Force CUDA
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")

    device = torch.device("cuda")
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Dataset and DataLoader with pin_memory for faster GPU transfer
    dataset = HSIDataset("../data/train", "../data/clear")
    dataloader = DataLoader(
        dataset, batch_size=4, shuffle=True, num_workers=4, pin_memory=True
    )

    # Model
    model = CNNDehazer().to(device)
    criterion = l1_plus_sam()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler()

    # Training loop
    num_epochs = 10
    best_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for hazy, clear in pbar:
            hazy, clear = (
                hazy.to(device, non_blocking=True),
                clear.to(device, non_blocking=True),
            )

            optimizer.zero_grad()

            # Mixed precision forward pass
            with torch.cuda.amp.autocast():
                output = model(hazy)
                loss = criterion(output, clear)

            # Mixed precision backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"sam_loss": loss.item()})

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}, Avg SAM Loss: {avg_loss:.6f}")
        scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "cnn_dehazer.pth")
            print(f"Model saved with SAM loss: {best_loss:.6f}")

        # Clear GPU cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train()
