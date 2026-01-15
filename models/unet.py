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


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=182, out_channels=182):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)

        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)

        self.outc = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.outc(x)

        return x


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
    model = UNet().to(device)
    criterion = l1_plus_sam()  # Using SAM loss instead of L1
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
            torch.save(model.state_dict(), "unet_dehazer.pth")
            print(f"Model saved with SAM loss: {best_loss:.6f}")

        # Clear GPU cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train()
