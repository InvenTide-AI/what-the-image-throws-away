"""E2E-VarNet reconstruction (fastmri implementation) adapted to our (C, ky, kx) convention.

fastmri expects k-space (B, C, H, W, 2) with the undersampling mask along W (last spatial
axis). Our masks act on ky = axis -2, so we transpose (ky, kx) -> (kx, ky) on the way in and
transpose the RSS output back.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from fastmri.models import VarNet


class VarNetRecon(nn.Module):
    def __init__(self, num_cascades: int = 8, chans: int = 18, sens_chans: int = 8):
        super().__init__()
        self.net = VarNet(num_cascades=num_cascades, chans=chans, sens_chans=sens_chans)

    def forward(self, k: torch.Tensor, line_mask: torch.Tensor) -> torch.Tensor:
        """k: (B, C, ky, kx) complex, already masked; line_mask: (B, ky) bool. Returns (B, ky, kx) RSS."""
        kt = torch.view_as_real(k.transpose(-2, -1).contiguous())        # (B, C, kx, ky, 2)
        m = line_mask[:, None, None, :, None].to(kt.dtype)               # (B, 1, 1, ky, 1) along W
        img = self.net(kt * m, m.bool())                                  # (B, kx, ky)
        return img.transpose(-2, -1)


def load_recon(path: str, device="cuda") -> VarNetRecon:
    ck = torch.load(path, map_location=device)
    m = VarNetRecon(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m


def varnet_coil_images(recon: VarNetRecon, k: torch.Tensor, line_mask: torch.Tensor):
    """Phase-preserving VarNet output: reconstructed coil images and VarNet's own sensitivity maps.

    Same cascades as VarNetRecon.forward, but returns complex coil images (B, C, ky, kx) and the
    sensitivity maps (B, C, ky, kx) instead of the RSS magnitude, so phase survives the reconstruction.
    """
    import fastmri
    net = recon.net
    kt = torch.view_as_real(k.transpose(-2, -1).contiguous())
    m = line_mask[:, None, None, :, None].to(kt.dtype)
    mk, mb = kt * m, m.bool()
    sens = net.sens_net(mk, mb, None)
    kp = mk.clone()
    for cascade in net.cascades:
        kp = cascade(kp, mk, mb, sens)
    coil = torch.view_as_complex(fastmri.ifft2c(kp).contiguous()).transpose(-2, -1)
    sens_c = torch.view_as_complex(sens.contiguous()).transpose(-2, -1)
    return coil, sens_c
