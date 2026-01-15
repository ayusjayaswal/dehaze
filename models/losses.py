import torch
import torch.nn as nn
import torch.nn.functional as F


class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, output, target):
        return self.l1(output, target)


class SAMLoss(nn.Module):
    """Spectral Angle Mapper Loss for hyperspectral images"""

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        # pred and target shape: (B, C, H, W)
        # Reshape to (B, C, H*W)
        pred = pred.reshape(pred.shape[0], pred.shape[1], -1)
        target = target.reshape(target.shape[0], target.shape[1], -1)

        # Normalize along spectral dimension (C)
        pred_norm = torch.norm(pred, dim=1, keepdim=True) + self.eps
        target_norm = torch.norm(target, dim=1, keepdim=True) + self.eps

        pred_normalized = pred / pred_norm
        target_normalized = target / target_norm

        # Calculate cosine similarity
        cos_sim = torch.sum(pred_normalized * target_normalized, dim=1)
        cos_sim = torch.clamp(cos_sim, -1 + self.eps, 1 - self.eps)

        # Calculate angle in radians
        angles = torch.acos(cos_sim)

        # Return mean angle (in radians)
        return torch.mean(angles)

class l1_plus_sam(nn.Module):
    """
    Combined Spectral (SAM) + Spatial (L1) Loss
    Used for hyperspectral image restoration
    """

    def __init__(self, w_sam=1.0, w_l1=0.1):
        super().__init__()
        self.sam = SAMLoss()
        self.l1 = L1Loss()
        self.w_sam = w_sam
        self.w_l1 = w_l1

    def forward(self, pred, target):
        sam_loss = self.sam(pred, target)
        l1_loss = self.l1(pred, target)
        return self.w_sam * sam_loss + self.w_l1 * l1_loss
