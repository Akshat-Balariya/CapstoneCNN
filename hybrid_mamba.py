"""Bit-plane ViT with Mamba blocks inserted between its attention blocks.

    24 bit planes -> patch embedding -> [ViT block x 8] -> [ViT block, Mamba]x4 -> CLS

The Mamba blocks are bidirectional Mamba-2 (selective state-space) mixers written
in plain PyTorch (chunked "SSD" scan from the Mamba-2 paper), so no CUDA
extension is needed. Each inserted block is residual with a zero-initialised
output projection, so at step 0 the hybrid is *exactly* the pretrained bit-plane
ViT; training decides how much the Mamba path contributes.

mixer="attn" inserts standard transformer blocks at the same places instead
(also zero-initialised) - the control that separates "Mamba helps" from
"more layers help".
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.vision_transformer import EncoderBlock

from train_bitplane_vit import BitPlaneViT

INSERT_AFTER = (9, 10, 11, 12)          # after these (1-based) ViT encoder layers


# --------------------------------------------------------------------------- SSD scan
def segsum(x):
    """x (..., T) -> (..., T, T) with out[i, j] = sum(x[j+1 .. i]) for j <= i, else -inf."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    x = x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1), 0)
    out = torch.cumsum(x, dim=-2)
    return out.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), -torch.inf)


def ssd(X, A, B, C, chunk):
    """Mamba-2 state-space scan, h_t = exp(A_t) h_{t-1} + B_t x_t,  y_t = C_t h_t.

    X (b, L, h, p) already scaled by dt; A (b, L, h) already scaled by dt;
    B, C (b, L, n) shared across heads. L must be a multiple of `chunk`.
    """
    b, L, h, p = X.shape
    c = L // chunk
    X = X.reshape(b, c, chunk, h, p)
    B = B.reshape(b, c, chunk, -1)
    C = C.reshape(b, c, chunk, -1)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)                  # b h c l
    A_cum = torch.cumsum(A, -1)

    # contracted pairwise on purpose: a single 4-operand einsum builds a
    # (b, c, l, s, h, p) intermediate that does not fit in 8 GB
    scores = torch.einsum("bcln,bcsn->bcls", C, B)[:, None] * torch.exp(segsum(A))  # b h c l s
    y_diag = torch.einsum("bhcls,bcshp->bclhp", scores, X)
    decay = torch.exp(A_cum[..., -1:] - A_cum).permute(0, 2, 3, 1)[..., None]       # b c l h 1
    states = torch.einsum("bcln,bclhp->bchpn", B, X * decay)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    y_off = torch.einsum("bcln,bchpn->bclhp", C, states) \
        * torch.exp(A_cum).permute(0, 2, 3, 1)[..., None]
    return (y_diag + y_off).reshape(b, L, h, p)


class GatedRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x, z):
        x = x * F.silu(z)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class BiMamba2Block(nn.Module):
    """Pre-norm residual bidirectional Mamba-2 block over the token sequence."""

    def __init__(self, d_model=768, d_state=64, expand=2, headdim=64, d_conv=4, chunk=32):
        super().__init__()
        self.d_inner, self.d_state, self.chunk = expand * d_model, d_state, chunk
        self.heads, self.headdim = self.d_inner // headdim, headdim
        self.conv_dim = self.d_inner + 2 * d_state
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.in_proj = nn.Linear(d_model, self.d_inner + self.conv_dim + self.heads, bias=False)
        # separate conv / step size / decay / skip for the forward and backward scans
        self.conv = nn.ModuleList(nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim,
                                            padding=d_conv - 1) for _ in range(2))
        dt = torch.exp(torch.rand(2, self.heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))      # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(2, self.heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(2, self.heads))
        self.out_norm = GatedRMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)                                  # identity at init
        self.grad_ckpt = True       # recompute in backward (8 GB cards); off on big GPUs
        self.out_drop = nn.Dropout(0.0)                                       # set_dropout()

    def scan(self, xBC, dt, d):
        L = xBC.shape[1]
        xBC = F.silu(self.conv[d](xBC.transpose(1, 2))[..., :L].transpose(1, 2))
        pad = (-L) % self.chunk                                            # causal: pad at the end
        xBC, dt = F.pad(xBC, (0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad), value=-1e4)
        x, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], -1)
        dt = F.softplus(dt + self.dt_bias[d])                               # padding -> dt = 0
        x = x.reshape(*x.shape[:2], self.heads, self.headdim)
        y = ssd(x * dt[..., None], -torch.exp(self.A_log[d]) * dt, Bm, Cm, self.chunk)
        y = y + x * self.D[d][:, None]
        return y[:, :L].reshape(y.shape[0], L, self.d_inner)

    def forward(self, u):
        # Recompute this block in the backward pass instead of storing its scan
        # intermediates: on an 8 GB card that is the difference between fitting and
        # spilling to system RAM (~15x slower).
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._forward, u, use_reentrant=False)
        return self._forward(u)

    def _forward(self, u):
        z, xBC, dt = self.in_proj(self.norm(u)).split([self.d_inner, self.conv_dim, self.heads], -1)
        with torch.autocast("cuda", enabled=False):                        # scan in fp32
            xBC, dt, z = xBC.float(), dt.float(), z.float()
            y = self.scan(xBC, dt, 0) + self.scan(xBC.flip(1), dt.flip(1), 1).flip(1)
            y = self.out_norm(y, z)
        return u + self.out_drop(self.out_proj(y))   # autocast (if on) casts y back down here


def attention_block(d_model=768):
    """Standard ViT-B transformer block, zero-initialised so it starts as identity."""
    blk = EncoderBlock(num_heads=12, hidden_dim=d_model, mlp_dim=4 * d_model,
                       dropout=0.0, attention_dropout=0.0)
    for lin in (blk.self_attention.out_proj, blk.mlp[3]):
        nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
    return blk


class BitPlaneHybrid(BitPlaneViT):
    def __init__(self, num_classes, mixer="mamba", insert_after=INSERT_AFTER, planes=8,
                 plane_init="fold", pretrained=True, registers=0, patch_kernel=16, patch_stride=16):
        super().__init__(num_classes, planes, plane_init, pretrained, patch_kernel, patch_stride)
        self.n_registers = registers
        if registers:
            # Register tokens (Darcet et al. 2023; Mamba-R, Wang et al. 2024): spare tokens for
            # global computation, so the model stops hijacking background patches for it.
            # No position embedding; spread evenly through the patches because Mamba reads
            # tokens in order (Mamba-R), harmless for attention.
            self.registers = nn.Parameter(torch.randn(1, registers, self.vit.hidden_dim) * 0.02)
            n_patch = self.vit.encoder.pos_embedding.shape[1] - 1
            every = n_patch // registers
            order, r = [0], 0
            for i in range(n_patch):
                if r < registers and i == r * every + every // 2:
                    order.append(1 + r); r += 1
                order.append(1 + registers + i)
            order = torch.tensor(order)
            self.register_buffer("token_order", order, persistent=False)
            self.register_buffer("patch_index", torch.nonzero(order > registers).flatten(),
                                 persistent=False)
        make = {"mamba": BiMamba2Block, "attn": attention_block}[mixer]
        layers, self.new_idx = [], []
        for i, blk in enumerate(self.vit.encoder.layers, 1):
            layers.append(blk)
            if i in insert_after:
                self.new_idx.append(len(layers))
                layers.append(make())
        self.vit.encoder.layers = nn.Sequential(*layers)
        self.mixer, self.insert_after = mixer, tuple(insert_after)

    def inserted(self):
        """The newly added blocks (for their own learning rate)."""
        return [self.vit.encoder.layers[i] for i in self.new_idx]

    def new_params(self):
        """Everything not in the pretrained ViT: inserted blocks + registers."""
        ps = [p for blk in self.inserted() for p in blk.parameters()]
        return ps + ([self.registers] if self.n_registers else [])

    def features(self, x):
        if not self.n_registers:
            return super().features(x)
        enc = self.vit.encoder
        x = self.embed(x)
        cls = self.vit.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + enc.pos_embedding
        x = torch.cat([x[:, :1], self.registers.expand(x.shape[0], -1, -1), x[:, 1:]], dim=1)
        x = enc.ln(enc.layers(enc.dropout(x[:, self.token_order])))
        return x[:, 0]


def build_from_ckpt(ck, num_classes=None):
    """Rebuild either a plain bit-plane ViT or a hybrid from a saved checkpoint."""
    n = num_classes or len(ck["class_names"])
    if "mixer" in ck:
        m = BitPlaneHybrid(n, ck["mixer"], ck["insert_after"], ck["planes"], ck["plane_init"],
                           pretrained=False, registers=ck.get("registers", 0),
                           patch_kernel=ck.get("patch_kernel", 16), patch_stride=ck.get("patch_stride", 16))
    else:
        m = BitPlaneViT(n, ck["planes"], ck["plane_init"], pretrained=False,
                        patch_kernel=ck.get("patch_kernel", 16), patch_stride=ck.get("patch_stride", 16))
    m.load_state_dict(ck["model_state"])
    return m
