r"""Token-mixing attributions for the ViT family (solution 6): rollout and Chefer et al.

    from attribution import attribute
    probs, cls, relevance = attribute(model, x, method="chefer")   # relevance: (14, 14)

Grad-CAM at the last block only sees one layer, after 11 layers of token mixing
have moved information between tokens. These methods instead follow the mixing
through *every* layer back to the input patches:

  rollout  Abnar & Zuidema 2020. Per layer, head-averaged mixing matrix plus the
           identity (residual), rows normalised, multiplied through all layers.
           Class-agnostic.
  chefer   Chefer, Gur & Wolf 2021 ("Generic Attention-model Explainability").
           Per layer A_bar = mean over heads of relu(dlogit/dA * A); R <- R + A_bar R.
           Specific to the predicted class.

Mamba blocks have no attention matrix, but a selective scan IS a data-dependent
linear mixing of tokens (Ali, Zimerman & Wolf 2024, "The Hidden Attention of
Mamba Models"). For our Mamba-2 scan, per head h and direction:

    y_i = sum_j  (C_i . B_j) * exp(sum_{k=j+1..i} A_k) * dt_j * x_j  +  D * x_i
                 \_____________________ M[h, i, j] ___________________/

so each BiMamba2Block is re-run here with that matrix built explicitly (forward
scan + flipped backward scan) and kept in the autograd graph, giving the same
output as the chunked scan (checked by `check_exact`). The 4-tap depthwise conv
before the scan, which mixes immediate neighbours, is not included (as in Ali
et al.). Mamba matrices are not row-stochastic and can be negative, so rollout
uses |M| row-normalised; Chefer uses relu(grad * M) as for attention.

Works on torchvision ViT-B/16 and every BitPlaneViT / BitPlaneHybrid (registers
are skipped via model.patch_index). Not for the CNN or CvT-13 (Grad-CAM only).
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torchvision.models.vision_transformer import EncoderBlock

from hybrid_mamba import BiMamba2Block, segsum

METHODS = ("rollout", "chefer")


def _layers(model):
    vit = getattr(model, "vit", model)
    return list(vit.encoder.layers)


def supports(model) -> bool:
    try:
        return all(isinstance(b, (EncoderBlock, BiMamba2Block)) for b in _layers(model))
    except AttributeError:
        return False


# --------------------------------------------------------------------------- explicit forwards
def _attn_forward(blk: EncoderBlock, inp, store):
    """torchvision EncoderBlock with the attention matrix computed in the open."""
    mha = blk.self_attention
    x = blk.ln_1(inp)
    b, L, d = x.shape
    h = mha.num_heads
    q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, -1)
    q, k, v = (t.reshape(b, L, h, d // h).transpose(1, 2) for t in (q, k, v))
    A = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // h), -1)          # b h L L
    if A.requires_grad:
        A.retain_grad()
    store.append(("attn", [A]))
    x = mha.out_proj((A @ v).transpose(1, 2).reshape(b, L, d))
    x = blk.dropout(x) + inp
    return x + blk.mlp(blk.ln_2(x))


def _mamba_forward(blk: BiMamba2Block, u, store):
    """BiMamba2Block with each scan written as y = M x (M = hidden attention)."""
    z, xBC, dt = blk.in_proj(blk.norm(u)).split([blk.d_inner, blk.conv_dim, blk.heads], -1)
    xBC, dt, z = xBC.float(), dt.float(), z.float()
    b, L, _ = xBC.shape
    y, mats = 0, []
    for d in (0, 1):
        xs, dts = (xBC, dt) if d == 0 else (xBC.flip(1), dt.flip(1))
        xs = F.silu(blk.conv[d](xs.transpose(1, 2))[..., :L].transpose(1, 2))
        x, Bm, Cm = xs.split([blk.d_inner, blk.d_state, blk.d_state], -1)
        dts = F.softplus(dts + blk.dt_bias[d])                                    # b L H
        A = -torch.exp(blk.A_log[d]) * dts
        M = (torch.einsum("bin,bjn->bij", Cm, Bm)[:, None]
             * torch.exp(segsum(A.transpose(1, 2)))                               # b H L L
             * dts.transpose(1, 2)[:, :, None, :])
        M = M + torch.diag_embed(blk.D[d][None, :, None].expand(b, -1, L))
        if d == 1:                                   # back to the original token order
            M, x = M.flip(-1).flip(-2), x.flip(1)
        if M.requires_grad:
            M.retain_grad()
        mats.append(M)
        x = x.reshape(b, L, blk.heads, blk.headdim)
        y = y + torch.einsum("bhij,bjhp->bihp", M, x).reshape(b, L, blk.d_inner)
    store.append(("mamba", mats))
    return u + blk.out_proj(blk.out_norm(y, z))


@contextlib.contextmanager
def explicit(model, store):
    """Swap every block's forward for its explicit-matrix version while inside."""
    blocks = _layers(model)
    for blk in blocks:
        f = _attn_forward if isinstance(blk, EncoderBlock) else _mamba_forward
        blk.forward = (lambda f, blk: lambda x: f(blk, x, store))(f, blk)
    try:
        yield
    finally:
        for blk in blocks:
            del blk.forward


# --------------------------------------------------------------------------- relevance
def _mix(kind, mats, method):
    """One layer -> (L, L) head-averaged mixing matrix for the given method."""
    if method == "rollout":
        if kind == "attn":
            return mats[0][0].mean(0)
        m = sum(M[0].abs() for M in mats).mean(0)
        return m / m.sum(-1, keepdim=True).clamp_min(1e-12)
    return sum((M.grad[0] * M[0]).clamp_min(0) for M in mats).mean(0)


def patch_positions(model, L):
    idx = getattr(model, "patch_index", None)
    return torch.arange(1, L) if idx is None else idx.cpu()


def attribute(model, x, method="chefer", target=None):
    """x: one preprocessed image (1, ...) on the model's device.
    -> (softmax probs, predicted/target class, (side, side) relevance in [0, 1] as numpy)."""
    assert method in METHODS
    store = []
    model.zero_grad(set_to_none=True)
    with explicit(model, store), torch.set_grad_enabled(method == "chefer"):
        logits = model(x).float()
        cls = int(logits.argmax(1)) if target is None else int(target)
        if method == "chefer":
            logits[0, cls].backward()
    with torch.no_grad():
        L = store[0][1][0].shape[-1]
        eye = torch.eye(L, device=x.device)
        R = eye.clone()
        for kind, mats in store:
            a = _mix(kind, mats, method).float()
            if method == "rollout":
                a = 0.5 * a + 0.5 * eye
                R = (a / a.sum(-1, keepdim=True)) @ R
            else:
                R = R + a @ R
        rel = R[0, patch_positions(model, L).to(x.device)]
        rel = rel.clamp_min(0)
        side = int(rel.numel() ** 0.5)
        rel = (rel / (rel.max() + 1e-12)).reshape(side, side).cpu().numpy()
    probs = torch.softmax(logits.detach(), 1)[0].cpu().numpy()
    return probs, cls, rel


@torch.no_grad()
def check_exact(model, x, tol=1e-3):
    """The explicit forwards must give the same logits as the model's own."""
    ref = model(x).float()
    store = []
    with explicit(model, store):
        out = model(x).float()
    err = (ref - out).abs().max().item()
    assert err < tol, f"explicit forward differs by {err}"
    return err
