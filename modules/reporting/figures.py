"""Lưới ô vẽ và lưu hình vào reports/figures/."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from modules.shared import get_settings


def grid(n: int, ncols: int, cell: tuple[float, float]) -> tuple[Figure, np.ndarray]:
    """Lưới `n` ô, `ncols` cột, mỗi ô cỡ `cell` inch; tắt ô thừa."""
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def save_figure(fig: Figure, name: str | None) -> None:
    """Lưu `fig` thành `reports/figures/<name>.png` (bỏ qua nếu name rỗng)."""
    if not name:
        return
    figures_dir = get_settings().figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{name}.png", dpi=120, bbox_inches="tight")
