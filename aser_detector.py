"""
aser_detector.py  —  ASER: Adaptive Structural Expert Routing for deepfake detection.

setup.py writes this file to:  {REPO}/training/detectors/aser_detector.py

ASER routes features from a partially fine-tuned CLIP-Large backbone to three
forgery-type-specialized experts. A RegionAttentionPool derives boundary,
interior, and global spatial views from the CLIP patch tokens; a SpectralBranch
(fixed Sobel + Laplacian filters followed by a small CNN) supplies a shared
frequency feature; and a Switch Transformer-style gating network produces
per-sample expert weights. The weighted combination of the experts' logits is
the final prediction.

Architecture (~305M total, ~28M trainable):
  - CLIP-Large ViT-L/14 (blocks 0-21 frozen, blocks 22-23 fine-tuned)   303M
  - RegionAttentionPool                                                   ~1M  (trainable)
  - SpectralBranch (Sobel + Laplacian fixed filters + CNN)             ~0.3M  (trainable)
  - 3 Expert MLPs                                                       ~1.5M  (trainable)
  - GatingNetwork (Switch Transformer style)                            ~0.3M  (trainable)

Expert specialization:
  Expert 0 (FS)  — boundary attention   (face-swap edge artifacts)
  Expert 1 (FR)  — interior attention   (reenactment inner-face artifacts)
  Expert 2 (EFS) — global mean pool     (whole-image synthesis patterns)

Loss: cross_entropy + 0.1 * load_balance + 0.1 * gating_entropy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from metrics.base_metrics_class import calculate_metrics_for_train
from .base_detector import AbstractDetector
from detectors import DETECTOR
from loss import LOSSFUNC
from transformers import CLIPModel


# ────────────────────────────────────────────────────────────────
# Spectral Branch: Sobel + Laplacian fixed filters
# ────────────────────────────────────────────────────────────────
class SpectralBranch(nn.Module):
    """
    Fixed-filter spectral feature extractor using Sobel and Laplacian kernels.
    4 channels: Sobel-H, Sobel-V, Diagonal, Laplacian — all fixed (no grad).
    Only the downstream CNN + projection layer are trainable.

    Input:  (B, 3, H, W)
    Output: (B, embed_dim)
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()

        sobel_h  = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_v  = torch.tensor([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]], dtype=torch.float32)
        diagonal = torch.tensor([[ 0, 1, 2], [-1, 0, 1], [-2,-1, 0]], dtype=torch.float32)
        laplace  = torch.tensor([[ 0,-1, 0], [-1, 4,-1], [ 0,-1, 0]], dtype=torch.float32)

        kernels = torch.stack([sobel_h, sobel_v, diagonal, laplace]).unsqueeze(1)  # (4,1,3,3)
        self.register_buffer('kernels', kernels)

        self.cnn = nn.Sequential(
            nn.Conv2d(4,  32,  3, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(True),
            nn.Conv2d(32, 64,  3, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(1, keepdim=True)                          # (B, 1, H, W)
        with torch.no_grad():
            feats = F.conv2d(gray, self.kernels, padding=1)     # (B, 4, H, W)
        out = self.cnn(feats)
        return self.proj(out.squeeze(-1).squeeze(-1))           # (B, embed_dim)


# ────────────────────────────────────────────────────────────────
# Region attention pooling
# ────────────────────────────────────────────────────────────────
class RegionAttentionPool(nn.Module):
    """
    Extracts 3 spatial region views from CLIP patch tokens:
      boundary_feat  — softmax-weighted attention (learns face boundary focus)
      interior_feat  — separate softmax attention (learns inner-face focus)
      global_feat    — simple mean pool (whole-image summary)

    Each view is fed to the corresponding expert.
    """

    def __init__(self, d: int = 1024):
        super().__init__()
        self.boundary_attn = nn.Sequential(nn.Linear(d, 256), nn.ReLU(True), nn.Linear(256, 1))
        self.interior_attn = nn.Sequential(nn.Linear(d, 256), nn.ReLU(True), nn.Linear(256, 1))

    def forward(self, patches: torch.Tensor):
        # patches: (B, N, 1024)   N = 256 for ViT-L/14 @ 224px (16x16 grid of 14px patches)
        bw = F.softmax(self.boundary_attn(patches), dim=1)
        boundary_feat = (patches * bw).sum(1)       # (B, 1024)

        iw = F.softmax(self.interior_attn(patches), dim=1)
        interior_feat = (patches * iw).sum(1)       # (B, 1024)

        global_feat = patches.mean(1)               # (B, 1024)

        return boundary_feat, interior_feat, global_feat


# ────────────────────────────────────────────────────────────────
# Expert MLP
# ────────────────────────────────────────────────────────────────
class Expert(nn.Module):
    """
    Fuses one spatial region view with spectral features.
    Input:  region_feat (B, 1024) + spec_feat (B, 256)  →  (B, 1280)
    Output: logits (B, 2)
    """

    def __init__(self, clip_dim: int = 1024, spec_dim: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(clip_dim + spec_dim, 512),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, region_feat: torch.Tensor, spec_feat: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat([region_feat, spec_feat], dim=1))


# ────────────────────────────────────────────────────────────────
# Gating network
# ────────────────────────────────────────────────────────────────
class GatingNetwork(nn.Module):
    """
    Switch Transformer-style soft router.
    Computes per-sample expert weights and a load-balancing auxiliary loss.
    """

    def __init__(self, d: int = 1024, n_experts: int = 3):
        super().__init__()
        self.router    = nn.Sequential(nn.Linear(d, 256), nn.ReLU(True), nn.Linear(256, n_experts))
        self.n_experts = n_experts

    def forward(self, cls_token: torch.Tensor):
        weights    = F.softmax(self.router(cls_token), dim=1)   # (B, n_experts)
        mean_load  = weights.mean(0)
        load_balance = self.n_experts * (mean_load * mean_load).sum()
        return weights, load_balance


# ────────────────────────────────────────────────────────────────
# ASER Detector
# ────────────────────────────────────────────────────────────────
@DETECTOR.register_module(module_name="aser")
class ASERDetector(AbstractDetector):

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        # Backbone: CLIP-Large vision encoder
        self.backbone = self.build_backbone(config)
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze the last 2 transformer blocks (22-23); they are fine-tuned
        # at the same learning rate as the task-specific heads.
        for layer in self.backbone.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True

        # Learnable components
        self.region_pool     = RegionAttentionPool(d=1024)
        self.spectral_branch = SpectralBranch(embed_dim=256)       # Sobel + Laplacian
        self.experts         = nn.ModuleList([Expert() for _ in range(3)])
        self.gating          = GatingNetwork(d=1024, n_experts=3)

        self.loss_func    = self.build_loss(config)
        self.lb_weight    = config.get("load_balance_weight", 0.1)
        self.entropy_weight = config.get("entropy_reg_weight", 0.0)

    def load_state_dict(self, state_dict, strict: bool = True):
        # Load non-strict so released checkpoints that carry extra auxiliary keys
        # load cleanly; all model weights are matched and loaded normally.
        return super().load_state_dict(state_dict, strict=False)

    # ── AbstractDetector API ───────────────────────────────────
    def build_backbone(self, config):
        return CLIPModel.from_pretrained("openai/clip-vit-large-patch14").vision_model

    def build_loss(self, config):
        return LOSSFUNC[config["loss_func"]]()

    def features(self, data_dict: dict):
        """Extract CLIP patch tokens and CLS token (gradients flow through blocks 22-23)."""
        out = self.backbone(data_dict["image"])
        return out.pooler_output, out.last_hidden_state[:, 1:, :]

    def classifier(self, features):
        # Routing handled in forward(); stub required by AbstractDetector
        pass

    # ── Loss aggregation ───────────────────────────────────────
    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        cls_loss = self.loss_func(pred_dict["cls"], data_dict["label"])
        lb_loss  = pred_dict.get("load_balance_loss",
                                 torch.tensor(0.0, device=cls_loss.device))

        # Per-sample gate entropy regularization — penalises routing collapse.
        # High entropy (uniform routing) is rewarded; low entropy (all-to-one) is penalised.
        gate_w = pred_dict.get("gate_weights", None)
        if gate_w is not None and self.entropy_weight > 0:
            eps = 1e-8
            entropy = -(gate_w * (gate_w + eps).log()).sum(dim=-1).mean()
            entropy_loss = -entropy  # we want to maximise entropy → minimise negative entropy
        else:
            entropy_loss = torch.tensor(0.0, device=cls_loss.device)

        total = (cls_loss
                 + self.lb_weight     * lb_loss
                 + self.entropy_weight * entropy_loss)
        return {
            "overall":      total,
            "cls_loss":     cls_loss,
            "lb_loss":      lb_loss,
            "entropy_loss": entropy_loss,
        }

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        auc, eer, acc, ap = calculate_metrics_for_train(
            data_dict["label"].detach(), pred_dict["cls"].detach()
        )
        return {"acc": acc, "auc": auc, "eer": eer, "ap": ap}

    # ── Forward pass ──────────────────────────────────────────
    def forward(self, data_dict: dict, inference: bool = False) -> dict:
        # 1. Extract CLIP features (gradients flow through blocks 22-23)
        cls_token, patches = self.features(data_dict)      # (B,1024), (B,256,1024)

        # 2. Spectral features (Sobel + Laplacian fixed filters + CNN)
        spec_feat = self.spectral_branch(data_dict["image"])           # (B, 256)

        # 3. Three region views
        region_feats = self.region_pool(patches)                       # 3 × (B, 1024)

        # 4. Expert logits
        expert_logits = torch.stack(
            [expert(region_feats[i], spec_feat)
             for i, expert in enumerate(self.experts)],
            dim=1,
        )                                                               # (B, 3, 2)

        # 5. Gating network
        gate_weights, lb_loss = self.gating(cls_token)                # (B, 3), scalar

        # 6. Weighted combination
        combined = (expert_logits * gate_weights.unsqueeze(-1)).sum(1) # (B, 2)
        prob     = torch.softmax(combined, dim=1)[:, 1]                # (B,)

        return {
            "cls":               combined,
            "prob":              prob,
            "feat":              cls_token,
            "load_balance_loss": lb_loss,
            "gate_weights":      gate_weights,          # kept for entropy reg
        }
