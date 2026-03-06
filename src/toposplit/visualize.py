"""Optional visualization of heightmap and cut paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from toposplit.heightmap import Heightmap
from toposplit.splitter import SplitConfig, compute_cut_paths


def plot_cuts(
    hm: Heightmap,
    cfg: SplitConfig,
    output_path: Path | None = None,
) -> None:
    """
    Display (or save) the heightmap with contour-following cut lines overlaid.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LightSource
    except ImportError:
        print("matplotlib not available; skipping visualization.")
        return

    x_cuts, y_cuts = compute_cut_paths(hm, cfg)

    H, W = hm.shape
    fig, ax = plt.subplots(figsize=(10, 10 * H / W))

    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(
        hm.data,
        cmap=plt.cm.terrain,
        vert_exag=2.0,
        blend_mode="overlay",
    )
    ax.imshow(rgb, origin="lower", extent=[hm.xs[0], hm.xs[-1], hm.ys[0], hm.ys[-1]])

    # Vertical cuts (vary along rows)
    row_coords = hm.ys
    for path in x_cuts:
        x_coords = hm.xs[path]
        ax.plot(x_coords, row_coords, color="red", linewidth=1.5, label="vertical cut")

    # Horizontal cuts (vary along cols)
    col_coords = hm.xs
    for path in y_cuts:
        y_coords = hm.ys[path]
        ax.plot(col_coords, y_coords, color="blue", linewidth=1.5, label="horizontal cut")

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    seen: set[str] = set()
    unique = [(h, l) for h, l in zip(handles, labels) if not (l in seen or seen.add(l))]
    if unique:
        ax.legend(*zip(*unique))

    ax.set_title(f"Contour-following cuts  ({cfg.cols}×{cfg.rows} pieces)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.tight_layout()

    if output_path:
        plt.savefig(str(output_path), dpi=150)
        print(f"Saved visualization to {output_path}")
    else:
        plt.show()
    plt.close(fig)
