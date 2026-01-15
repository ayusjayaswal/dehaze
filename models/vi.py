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


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=182, patch_size=16, embed_dim=512):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ViTDehazer(nn.Module):
    def __init__(
        self,
        in_channels=182,
        out_channels=182,
        patch_size=16,
        embed_dim=512,
        depth=6,
        num_heads=8,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim)
        num_patches = (256 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, out_channels * patch_size * patch_size)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = self.head(x)

        # Reshape to image
        h = w = 256 // self.patch_size
        x = x.reshape(B, h, w, self.patch_size, self.patch_size, 182)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, 182, 256, 256)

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
    model = ViTDehazer().to(device)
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
            torch.save(model.state_dict(), "vit_dehazer.pth")
            print(f"Model saved with SAM loss: {best_loss:.6f}")

        # Clear GPU cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train()
