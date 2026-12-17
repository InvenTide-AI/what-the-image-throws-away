"""Model arms for the k-space vs image benchmark.

Every arm ends in the same classifier head. Where possible arms share a ResNet-18 backbone, so
they differ only in the *input representation*:

  I-mag     : RSS magnitude image, 1 channel                   -> ResNet-18
  I-cplx    : coil-combined complex image (re, im), 2 ch       -> ResNet-18
  I-mc      : multi-coil complex images, 2C ch                 -> ResNet-18
  K-cnn     : multi-coil k-space (re, im), 2C ch               -> ResNet-18 (naive k-space CNN)
  K-hybrid  : multi-coil k-space -> learnable separable complex transform (initialised to the
              centred inverse DFT) -> ResNet-18. Equals I-mc at init; tests inductive bias.
  K-phys    : raw k-space -> fixed physics front end (IFFT, ACS coil combination, SWI-style
              high-pass phase) -> [magnitude, phase] -> ResNet-18
  R-/J-phys : as R-varnet/J-joint but the VarNet output keeps phase (coil images + VarNet maps)
              -> same physics front end
  F-dicom   : DICOM-like image -> pretrained DINOv2 ViT-B/14 foundation model, fine-tuned (image-model control)
  F-varnet  : frozen VarNet RSS reconstruction -> the same pretrained foundation model
  J-fm      : as F-varnet but VarNet fine-tuned end to end with the foundation model (joint, raw k-space)
  K-line    : transformer over acquired ky-lines (tokens = one ky line across kx and coils).
              Unacquired lines are *dropped* (key padding), never zero-filled.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torchvision


POOL = "max"  # global pooling for all ResNet arms; see resnet18()


def resnet18(in_ch: int, n_out: int, pool: str | None = None) -> nn.Module:
    """ResNet-18 adapted for small-lesion detection from image-level labels.

    The stem max-pool is removed (total stride 16, not 32) and global average pooling is
    replaced by global max pooling. With average pooling, a lesion of a few pixels is diluted
    over about 3000 feature positions and training stalled at loss ln2 (calibration
    2026-11-04). The same backbone is used by every ResNet-based arm.
    """
    pool = pool or POOL
    m = torchvision.models.resnet18(weights=None, num_classes=n_out)
    m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.maxpool = nn.Identity()
    if pool == "max":
        m.avgpool = nn.AdaptiveMaxPool2d(1)
    return m


def centred_idft_matrix(n: int) -> torch.Tensor:
    """Matrix A with A @ x == fftshift(ifft(ifftshift(x), norm='ortho'))."""
    eye = np.eye(n)
    a = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(eye, axes=0), axis=0, norm="ortho"), axes=0)
    return torch.from_numpy(a.astype(np.complex64))


class LearnableSeparableTransform(nn.Module):
    """x_out = A_y @ K @ A_x^T per coil, with complex learnable A_y, A_x (init: centred IDFT)."""

    def __init__(self, ny: int, nx: int):
        super().__init__()
        ay, ax = centred_idft_matrix(ny), centred_idft_matrix(nx)
        self.ay_re, self.ay_im = nn.Parameter(ay.real.clone()), nn.Parameter(ay.imag.clone())
        self.ax_re, self.ax_im = nn.Parameter(ax.real.clone()), nn.Parameter(ax.imag.clone())

    def forward(self, k: torch.Tensor) -> torch.Tensor:  # k: (B, C, ny, nx) complex
        ay = torch.complex(self.ay_re, self.ay_im)
        ax = torch.complex(self.ax_re, self.ax_im)
        return torch.einsum("yi,bcij,xj->bcyx", ay, k, ax)


def complex_to_channels(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) complex -> (B, 2C, H, W) real, channels interleaved [re_0, im_0, re_1, ...]."""
    return torch.view_as_real(x).permute(0, 1, 4, 2, 3).reshape(x.shape[0], -1, *x.shape[-2:])


class KHybrid(nn.Module):
    def __init__(self, n_coils: int, ny: int, nx: int, n_out: int):
        super().__init__()
        self.transform = LearnableSeparableTransform(ny, nx)
        self.backbone = resnet18(2 * n_coils, n_out)

    def forward(self, k):
        return self.backbone(complex_to_channels(self.transform(k)))


class KHybridPN(nn.Module):
    """Raw k-space -> learnable separable transform (init = IDFT) -> per-coil phase normalisation
    -> ResNet-18.

    The phase reference is a low-pass version of the *same learnable transform* applied to
    Gaussian-windowed k-space, so the network stays differentiable end to end from raw k-space.
    At initialisation it equals I-mcpn, with a Gaussian low-pass rather than a spatial Gaussian
    filter; equivalent up to the kernel width mapping.
    """

    def __init__(self, n_coils: int, ny: int, nx: int, n_out: int, lp_sigma_px: float = 4.0):
        super().__init__()
        self.transform = LearnableSeparableTransform(ny, nx)
        # a spatial Gaussian of std s px corresponds to a k-space Gaussian of std n/(2*pi*s) samples
        ky = torch.arange(ny) - ny // 2; kx = torch.arange(nx) - nx // 2
        sy, sx = ny / (2 * math.pi * lp_sigma_px), nx / (2 * math.pi * lp_sigma_px)
        w = torch.exp(-0.5 * (ky[:, None] / sy) ** 2 - 0.5 * (kx[None, :] / sx) ** 2)
        self.register_buffer("lp_window", w.to(torch.float32))
        self.backbone = resnet18(2 * n_coils, n_out)

    def forward(self, k):
        x = self.transform(k)
        ref = self.transform(k * self.lp_window)
        z = x * torch.conj(ref) / (ref.abs() + 1e-6 * ref.abs().amax(dim=(-2, -1), keepdim=True) + 1e-12)
        return self.backbone(complex_to_channels(z))


class KLineTransformer(nn.Module):
    """ViT-style encoder whose tokens are ky phase-encode lines of multi-coil k-space."""

    def __init__(self, n_coils: int, ny: int, nx: int, n_out: int, dim: int = 384, depth: int = 8,
                 heads: int = 6, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(2 * n_coils * nx), nn.Linear(2 * n_coils * nx, dim))
        self.pos = nn.Parameter(torch.zeros(1, ny, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, int(dim * mlp_ratio), dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_out)

    def forward(self, k: torch.Tensor, line_mask: torch.Tensor) -> torch.Tensor:
        # k: (B, C, ny, nx) complex; line_mask: (B, ny) bool, True = acquired
        b, c, ny, nx = k.shape
        tok = torch.view_as_real(k).permute(0, 2, 1, 3, 4).reshape(b, ny, c * nx * 2)
        tok = self.embed(tok) + self.pos
        tok = torch.cat([self.cls.expand(b, -1, -1), tok], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=k.device), ~line_mask], 1)
        z = self.encoder(tok, src_key_padding_mask=pad)
        return self.head(self.norm(z[:, 0]))


class PhysFrontEnd(nn.Module):
    """Fixed, parameter-free physics front end: complex coil images -> [RSS magnitude, filtered phase].

    1. Coil combination with sensitivities from the auto-calibration centre (Hann window, as
       coils.lowres_sens), or with given maps (e.g. VarNet's own), keeping phase.
    2. SWI-style homodyne high-pass phase: phase of c * conj(LP(c)), LP a Gaussian low-pass of
       std lp_sigma_px pixels. Removes the smooth coil/background phase, keeps lesion-scale phase.
    3. The phase is weighted by clamp(|c| / w_ref, 0, 1) to suppress noise phase outside the head.
    Output channels: RSS magnitude (as I-mag) and weighted filtered phase (radians).
    Everything is computed inside the network from raw k-space; nothing is learned before the ResNet.
    """

    def __init__(self, ny: int, nx: int, calib: int = 24, lp_sigma_px: float = 4.0, w_ref: float = 0.1):
        super().__init__()
        wy, wx = torch.zeros(ny), torch.zeros(nx)
        cy, cx = min(calib, ny), min(calib, nx)
        wy[(ny - cy) // 2:(ny - cy) // 2 + cy] = torch.from_numpy(np.hanning(cy)).float()
        wx[(nx - cx) // 2:(nx - cx) // 2 + cx] = torch.from_numpy(np.hanning(cx)).float()
        self.register_buffer("acs_window", wy[:, None] * wx[None, :])
        ky = torch.arange(ny) - ny // 2; kx = torch.arange(nx) - nx // 2
        sy, sx = ny / (2 * math.pi * lp_sigma_px), nx / (2 * math.pi * lp_sigma_px)
        self.register_buffer("lp_window", torch.exp(-0.5 * (ky[:, None] / sy) ** 2 - 0.5 * (kx[None, :] / sx) ** 2).float())
        self.w_ref = w_ref

    def forward(self, coil: torch.Tensor, sens: torch.Tensor | None = None) -> torch.Tensor:
        from .fft import fft2c, ifft2c
        coil = coil.to(torch.complex64)
        mag = torch.sqrt((coil.abs() ** 2).sum(1))
        if sens is None:
            lr = ifft2c(fft2c(coil) * self.acs_window)
            r = torch.sqrt((lr.abs() ** 2).sum(1, keepdim=True))
            eps = 0.02 * r.amax(dim=(-2, -1), keepdim=True)
            sens = lr / torch.maximum(r, eps)
        sens = sens.to(torch.complex64)
        c = (torch.conj(sens) * coil).sum(1) / ((sens.abs() ** 2).sum(1) + 1e-12)
        lp = ifft2c(fft2c(c) * self.lp_window)
        phi = torch.angle(c * torch.conj(lp))
        w = torch.clamp(c.abs() / self.w_ref, 0, 1)
        return torch.stack([mag, phi * w], 1)


class KPhys(nn.Module):
    """Raw (undersampled) multi-coil k-space -> inverse FFT -> PhysFrontEnd -> ResNet-18."""

    def __init__(self, n_coils: int, ny: int, nx: int, n_out: int):
        super().__init__()
        self.front = PhysFrontEnd(ny, nx)
        self.backbone = resnet18(2, n_out)

    def forward(self, k):
        from .fft import ifft2c
        return self.backbone(self.front(ifft2c(k.to(torch.complex64))))


class ReconPhysClassifier(nn.Module):
    """Undersampled k-space -> VarNet (phase-preserving: coil images + VarNet sensitivities)
    -> PhysFrontEnd -> ResNet-18. R-phys: VarNet frozen. J-phys: VarNet fine-tuned on the diagnostic loss."""

    def __init__(self, recon: nn.Module, ny: int, nx: int, n_out: int, trainable: bool):
        super().__init__()
        self.recon, self.trainable = recon, trainable
        for p in self.recon.parameters():
            p.requires_grad_(trainable)
        self.front = PhysFrontEnd(ny, nx)
        self.backbone = resnet18(2, n_out)

    def forward(self, k, line_mask):
        from .recon import varnet_coil_images
        if self.trainable:
            coil, sens = varnet_coil_images(self.recon, k, line_mask)
        else:
            self.recon.eval()
            with torch.no_grad():
                coil, sens = varnet_coil_images(self.recon, k, line_mask)
        return self.backbone(self.front(coil, sens))


ARMS = ["I-dicom", "I-mag", "I-cplx", "I-mc", "I-mcpn", "K-cnn", "K-hybrid", "K-hybridpn", "K-line", "R-varnet", "J-joint",
        "K-phys", "R-phys", "J-phys", "F-dicom", "F-varnet", "J-fm"]
RECON_ARMS = ("R-varnet", "J-joint", "R-phys", "J-phys", "F-varnet", "J-fm")
FOUNDATION_ARMS = ("F-dicom", "F-varnet", "J-fm")
DINOV2_CKPT = "models/pretrained/dinov2_vitb14_pretrain.pth"  # official Meta release, Apache-2.0


class FoundationBackbone(nn.Module):
    """Pretrained general-purpose vision foundation model (DINOv2 ViT-B/14, LVD-142M) as classifier.

    Control added 2026-12-10: does a state-of-the-art pretrained image model, fine-tuned on the
    archived (DICOM-like) image, close the gap to the raw-data models? Input: 1-channel magnitude image on
    the volume-normalised scale (p99 = 1). It is clipped to [0, 1], resized 2x (bilinear) so that the
    smallest lesions (radius ~1.5 px) cover at least part of one 14-px patch at the model's native scale,
    replicated to RGB and ImageNet-normalised. Head: linear on [CLS, max over patch tokens]; the max over
    tokens mirrors the global max pooling that small lesions needed in the ResNet arms.
    """

    def __init__(self, n_out: int, ckpt: str = DINOV2_CKPT, upsample: float = 2.0):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                     dynamic_img_size=True, dynamic_img_pad=True,
                                     pretrained_cfg_overlay=dict(file=ckpt))
        self.upsample = upsample
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        d = self.vit.embed_dim
        self.head = nn.Linear(2 * d, n_out)

    def forward(self, x):  # x: (B, 1, H, W)
        x = x.clamp(0, 1)
        if self.upsample != 1:
            x = nn.functional.interpolate(x, scale_factor=self.upsample, mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):  # ViT in bf16 for both F arms
            t = self.vit.forward_features(x)
        t = t.float()
        cls, patches = t[:, 0], t[:, self.vit.num_prefix_tokens:]
        return self.head(torch.cat([cls, patches.amax(1)], 1))


class ReconClassifier(nn.Module):
    """Undersampled k-space -> E2E-VarNet RSS image -> ResNet-18.

    R-varnet: VarNet frozen (pretrained on lesion-free training slices), the realistic
    two-stage clinical pipeline. J-joint: VarNet fine-tuned end-to-end with the classification
    loss (task-driven reconstruction).
    """

    def __init__(self, recon: nn.Module, n_out: int, trainable: bool, backbone: nn.Module | None = None):
        super().__init__()
        self.recon, self.trainable = recon, trainable
        for p in self.recon.parameters():
            p.requires_grad_(trainable)
        self.backbone = backbone if backbone is not None else resnet18(1, n_out)

    def forward(self, k, line_mask):
        if self.trainable:
            img = self.recon(k, line_mask)
        else:
            self.recon.eval()
            with torch.no_grad():
                img = self.recon(k, line_mask)
        return self.backbone(img[:, None].float())


def build_model(arm: str, n_coils: int, ny: int, nx: int, n_out: int = 1, recon_ckpt: str | None = None) -> nn.Module:
    if arm in ("I-mag", "I-dicom"):
        return resnet18(1, n_out)
    if arm == "F-dicom":
        return FoundationBackbone(n_out)
    if arm == "I-cplx":
        return resnet18(2, n_out)
    if arm in ("I-mc", "I-mcpn", "K-cnn"):
        return resnet18(2 * n_coils, n_out)
    if arm == "K-hybridpn":
        return KHybridPN(n_coils, ny, nx, n_out)
    if arm == "K-hybrid":
        return KHybrid(n_coils, ny, nx, n_out)
    if arm == "K-line":
        return KLineTransformer(n_coils, ny, nx, n_out)
    if arm == "K-phys":
        return KPhys(n_coils, ny, nx, n_out)
    if arm in RECON_ARMS:
        if recon_ckpt is None:
            raise ValueError(f"{arm} needs recon_ckpt")
        from .recon import load_recon
        if arm in ("R-phys", "J-phys"):
            return ReconPhysClassifier(load_recon(recon_ckpt, "cpu"), ny, nx, n_out, trainable=(arm == "J-phys"))
        if arm in ("F-varnet", "J-fm"):  # VarNet -> pretrained foundation model; frozen (two-stage) or joint
            return ReconClassifier(load_recon(recon_ckpt, "cpu"), n_out, trainable=(arm == "J-fm"), backbone=FoundationBackbone(n_out))
        return ReconClassifier(load_recon(recon_ckpt, "cpu"), n_out, trainable=(arm == "J-joint"))
    raise ValueError(arm)
