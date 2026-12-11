"""Render the paper's formulas as LaTeX-typeset PNGs (Computer Modern) for the Google Doc.

    python make_formulas.py  ->  figures/eq_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True})

EQ = {
    "eq_bitplane": r"$v_c=\sum_{k=0}^{7}2^k\,b_{c,k},\qquad b_{c,k}=\lfloor v_c/2^k\rfloor\ \mathrm{mod}\ 2$",
    "eq_fold": r"$2^k/(255\,\sigma_c)$",
    "eq_state": r"$h_t^j\in\mathbb{R}^{64\times64}$",
    "eq_ssm": r"$h_t^j=e^{-\Delta_t^j a^j}\,h_{t-1}^j+\Delta_t^j\,x_t^j B_t^{\top},\qquad y_t^j=h_t^j C_t+D_j\,x_t^j$",
    "eq_delta": r"$\Delta=\mathrm{softplus}(\tilde{\Delta}+b_\Delta),\quad a=e^{A_{\log}}>0$",
    "eq_loss": r"$\mathcal{L}=\dfrac{1}{2}\left[\mathrm{CE}(z_A,y)+\mathrm{CE}(z_B,y)\right]"
               r"+\dfrac{\lambda}{2}\left[\mathrm{KL}(p_A\Vert p_B)+\mathrm{KL}(p_B\Vert p_A)\right]$",
    "eq_rbf": r"$K(x,x')=\exp\left(-\gamma\,\Vert x-x'\Vert^2\right)$",
    "eq_qsvm": r"$K(x,x')=|\langle\phi(x)|\phi(x')\rangle|^2$",
}

for name, tex in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=13)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=False,
                facecolor="white")
    plt.close(fig)
    print(name)
