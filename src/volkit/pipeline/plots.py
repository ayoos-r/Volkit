from __future__ import annotations
import logging
import numpy as np
log = logging.getLogger(__name__)


def plot_smiles(surf, d, path):
    """Fitted smiles over the clean market points, one panel per expiry.  Skipped (with a warning) if matplotlib is not installed."""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: skipping plots (pip install 'volkit[plots]')"); return None
    n = len(surf.slices); cols = min(n, 3); rows = int(np.ceil(n / cols)); fig, axs = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.4 * rows), squeeze=False)
    for ax, s in zip(axs.ravel(), surf.slices):
        pts = d[(d["expiry"] == s.expiry) & d["iv"].notna()]; ks = np.linspace(pts["k"].min() - 0.05, pts["k"].max() + 0.05, 200)
        ax.scatter(pts["k"], pts["iv"] * 100, s=14, color="tab:blue", label="clean market quotes (OTM side)"); ax.plot(ks, np.sqrt(s.w(ks) / s.T) * 100, color="tab:red", label="SVI fit")
        ax.set_title(f"{s.label}  ({s.T * 365:.0f}d)", fontsize=9); ax.set_xlabel("log-moneyness k"); ax.set_ylabel("implied vol (%)")
    for ax in axs.ravel()[n:]: ax.axis("off")
    axs[0][0].legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig); return path
