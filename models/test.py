import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

# Import model architectures (same as in training scripts)
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=182, patch_size=16, embed_dim=512):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x

class ViTDehazer(nn.Module):
    def __init__(self, in_channels=182, out_channels=182, patch_size=16, embed_dim=512, depth=6, num_heads=8):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim)
        num_patches = (256 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        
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
        
        h = w = 256 // self.patch_size
        x = x.reshape(B, h, w, self.patch_size, self.patch_size, 182)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, 182, 256, 256)
        
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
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
    def __init__(self, in_channels=182, out_channels=182, base_channels=64, num_blocks=8):
        super().__init__()
        
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(base_channels * 4) for _ in range(num_blocks)]
        )
        
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.output = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, out_channels, 3, padding=1)
        )
        
    def forward(self, x):
        feat = self.initial(x)
        enc1 = self.enc1(feat)
        enc2 = self.enc2(enc1)
        res = self.res_blocks(enc2)
        dec1 = self.dec1(res)
        dec2 = self.dec2(dec1)
        out = self.output(dec2)
        return out

def calculate_sam(pred, target, eps=1e-8):
    """
    Calculate Spectral Angle Mapper (SAM) score.
    Lower is better. Returns angle in radians
    """
    # Reshape to (H*W, C)
    pred_flat = pred.reshape(-1, pred.shape[0])
    target_flat = target.reshape(-1, target.shape[0])
    
    # Normalize
    pred_norm = np.linalg.norm(pred_flat, axis=1, keepdims=True) + eps
    target_norm = np.linalg.norm(target_flat, axis=1, keepdims=True) + eps
    
    pred_normalized = pred_flat / pred_norm
    target_normalized = target_flat / target_norm
    
    # Calculate cosine similarity
    cos_sim = np.sum(pred_normalized * target_normalized, axis=1)
    cos_sim = np.clip(cos_sim, -1, 1)
    
    # Calculate angle in radians
    angles = np.arccos(cos_sim)
    sam_score = np.mean(angles)
    
    return sam_score

def calculate_metrics(pred, target):
    """Calculate multiple metrics"""
    # SAM
    sam = calculate_sam(pred, target)
    
    # PSNR
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        psnr = 100
    else:
        psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    
    # RMSE
    rmse = np.sqrt(mse)
    
    return {
        'sam': sam,
        'psnr': psnr,
        'rmse': rmse
    }

def test_model(model, model_name, test_dir, clear_dir, device):
    """Test a single model on test set"""
    model.eval()
    
    test_path = Path(test_dir)
    clear_path = Path(clear_dir)
    test_files = sorted(list(test_path.glob('*.npy')))
    
    results = []
    all_sam = []
    all_psnr = []
    all_rmse = []
    
    print(f"\n{'='*60}")
    print(f"Testing {model_name}")
    print(f"{'='*60}")
    
    with torch.no_grad():
        for test_file in tqdm(test_files, desc=f'{model_name} Testing'):
            # Load test image
            image_id = test_file.stem.split('_')[0]
            clear_file = clear_path / f'{image_id}.npy'
            
            if not clear_file.exists():
                print(f"Warning: Clear reference not found for {test_file.name}")
                continue
            
            # Load data
            hazy = np.load(test_file).astype(np.float32)
            clear = np.load(clear_file).astype(np.float32)
            
            # Prepare input
            hazy_tensor = torch.from_numpy(hazy).permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Predict
            with torch.cuda.amp.autocast():
                output = model(hazy_tensor)
            
            # Convert back to numpy
            output_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
            
            # Calculate metrics
            metrics = calculate_metrics(output_np, clear)
            
            results.append({
                'file': test_file.name,
                'image_id': image_id,
                **metrics
            })
            
            all_sam.append(metrics['sam'])
            all_psnr.append(metrics['psnr'])
            all_rmse.append(metrics['rmse'])
    
    # Calculate statistics (convert to native Python types for JSON serialization)
    stats = {
        'model': model_name,
        'num_samples': len(results),
        'sam': {
            'mean': float(np.mean(all_sam)),
            'std': float(np.std(all_sam)),
            'min': float(np.min(all_sam)),
            'max': float(np.max(all_sam))
        },
        'psnr': {
            'mean': float(np.mean(all_psnr)),
            'std': float(np.std(all_psnr)),
            'min': float(np.min(all_psnr)),
            'max': float(np.max(all_psnr))
        },
        'rmse': {
            'mean': float(np.mean(all_rmse)),
            'std': float(np.std(all_rmse)),
            'min': float(np.min(all_rmse)),
            'max': float(np.max(all_rmse))
        },
        'per_sample_results': [{k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                                for k, v in r.items()} for r in results]
    }
    
    return stats

def main():
    # Force CUDA
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")
    
    device = torch.device('cuda')
    print(f'Using device: {device}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    
    # Paths
    test_dir = '../data/test'
    clear_dir = '../data/clear'
    
    # Models to test
    models_info = [
        ('vit_dehazer.pth', 'Vision Transformer', ViTDehazer),
        ('unet_dehazer.pth', 'U-Net', UNet),
        ('cnn_dehazer.pth', 'CNN', CNNDehazer)
    ]
    
    all_results = {}
    
    for model_path, model_name, ModelClass in models_info:
        if not Path(model_path).exists():
            print(f"\nWarning: {model_path} not found. Skipping {model_name}.")
            continue
        
        # Load model
        model = ModelClass().to(device)
        model.load_state_dict(torch.load(model_path))
        
        # Test model
        stats = test_model(model, model_name, test_dir, clear_dir, device)
        all_results[model_name] = stats
        
        # Print results
        print(f"\n{model_name} Results:")
        print(f"  SAM:  {stats['sam']['mean']:.4f} ± {stats['sam']['std']:.4f} rad")
        print(f"  PSNR: {stats['psnr']['mean']:.2f} ± {stats['psnr']['std']:.2f} dB")
        print(f"  RMSE: {stats['rmse']['mean']:.6f} ± {stats['rmse']['std']:.6f}")
    
    # Save results to JSON
    with open('test_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("SUMMARY - Model Comparison")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'SAM (rad)':<15} {'PSNR (dB)':<15} {'RMSE':<15}")
    print(f"{'-'*60}")
    
    for model_name, stats in all_results.items():
        print(f"{model_name:<20} {stats['sam']['mean']:>6.4f} ± {stats['sam']['std']:<5.4f} "
              f"{stats['psnr']['mean']:>6.2f} ± {stats['psnr']['std']:<5.2f} "
              f"{stats['rmse']['mean']:>8.6f} ± {stats['rmse']['std']:<8.6f}")
    
    print(f"\nDetailed results saved to 'test_results.json'")

if __name__ == '__main__':
    main()
