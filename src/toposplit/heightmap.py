"""Heightmap extraction from mesh and contour-following path optimization."""

from dataclasses import dataclass

import numpy as np
import trimesh
from numpy.typing import NDArray
from scipy import ndimage


@dataclass
class Heightmap:
    """A rasterized 2D heightmap with spatial metadata."""

    data: NDArray[np.float64]  # shape (H, W), data[row, col] = Z at (xs[col], ys[row])
    xs: NDArray[np.float64]    # x coordinates, shape (W,)
    ys: NDArray[np.float64]    # y coordinates, shape (H,)
    z_base: float              # minimum Z of the original mesh (for wall/floor generation)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape  # (H, W)

    @property
    def width(self) -> int:
        return len(self.xs)

    @property
    def height(self) -> int:
        return len(self.ys)


def extract_heightmap(mesh: trimesh.Trimesh, resolution: int = 512) -> Heightmap:
    """
    Rasterize a mesh to a heightmap by casting rays downward from above.

    For each (x, y) grid point, records the highest Z intersection — the top surface
    of the model. This is appropriate for topographic terrain models.
    """
    bounds = mesh.bounds  # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    x_min, y_min, z_min = bounds[0]
    x_max, y_max, z_max = bounds[1]

    xs = np.linspace(x_min, x_max, resolution)
    ys = np.linspace(y_min, y_max, resolution)

    xx, yy = np.meshgrid(xs, ys)  # shape (H, W)
    n_rays = resolution * resolution

    ray_origins = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(n_rays, z_max + 1.0),
    ])
    ray_directions = np.tile([0.0, 0.0, -1.0], (n_rays, 1))

    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    locations, ray_indices, _ = intersector.intersects_location(
        ray_origins, ray_directions, multiple_hits=True
    )

    heightmap = np.full((resolution, resolution), z_min, dtype=np.float64)

    if len(locations) > 0:
        rows = ray_indices // resolution
        cols = ray_indices % resolution
        # For each ray, keep the highest Z intersection (top surface)
        np.maximum.at(heightmap, (rows, cols), locations[:, 2])

    return Heightmap(data=heightmap, xs=xs, ys=ys, z_base=z_min)


def find_cut_path(
    heightmap: Heightmap,
    axis: int,
    position: float,
    band_fraction: float = 0.04,
    max_step: int = 3,
    smoothing_sigma: float = 1.5,
) -> NDArray[np.int32]:
    """
    Find the optimal cut path along the given axis using seam-carving / DP.

    The cut path follows terrain contour lines to minimise the visible seam
    between printed pieces.

    Args:
        axis:           0 = horizontal cut (path runs left→right, varies in Y),
                        1 = vertical cut   (path runs top→bottom, varies in X).
        position:       Nominal split position as a fraction [0, 1] of the axis length.
        band_fraction:  How far the path may deviate from the nominal line, as a
                        fraction of the total model extent on that axis.
        max_step:       Max pixel offset the path can move sideways per step.
        smoothing_sigma: Gaussian blur applied to the cost map before DP.

    Returns:
        1-D integer array of length W (axis=0) or H (axis=1).
        For axis=0: path[col] = row index of the cut at that column.
        For axis=1: path[row] = col index of the cut at that row.
    """
    H, W = heightmap.shape

    if axis == 0:
        # Horizontal cut: path goes col=0…W-1, choosing a row for each column.
        nominal = int(round(position * (H - 1)))
        band = max(1, int(band_fraction * H))
        r_min = max(0, nominal - band)
        r_max = min(H - 1, nominal + band)

        # Cost = |dZ/dy| — penalises crossing height contours vertically
        grad = np.abs(np.gradient(heightmap.data, axis=0))
        band_cost = grad[r_min : r_max + 1, :]          # shape (B, W)
        band_cost = ndimage.gaussian_filter(band_cost, sigma=smoothing_sigma)

        # band_cost is (B, W); _dp_seam needs (length, choices) = (W, B)
        path_in_band = _dp_seam(band_cost.T, max_step=max_step)
        # path_in_band[col] = band-relative row for that column
        return (path_in_band + r_min).astype(np.int32)

    else:  # axis == 1
        # Vertical cut: path goes row=0…H-1, choosing a col for each row.
        nominal = int(round(position * (W - 1)))
        band = max(1, int(band_fraction * W))
        c_min = max(0, nominal - band)
        c_max = min(W - 1, nominal + band)

        # Cost = |dZ/dx| — penalises crossing height contours horizontally
        grad = np.abs(np.gradient(heightmap.data, axis=1))
        band_cost = grad[:, c_min : c_max + 1]          # shape (H, B)
        band_cost = ndimage.gaussian_filter(band_cost, sigma=smoothing_sigma)

        # band_cost is (H, B) = (length, choices) — correct shape for _dp_seam
        path_in_band = _dp_seam(band_cost, max_step=max_step)
        # path_in_band[row] = band-relative col for that row
        return (path_in_band + c_min).astype(np.int32)


def _dp_seam(cost: NDArray[np.float64], max_step: int = 3) -> NDArray[np.int32]:
    """
    Classic seam-carving DP on a cost matrix.

    cost shape: (length, choices)
    path[i] selects cost[i, path[i]] and consecutive entries differ by ≤ max_step.
    Returns: integer array of shape (length,) with chosen indices.
    """
    L, C = cost.shape
    dp = np.full((L, C), np.inf)
    parent = np.zeros((L, C), dtype=np.int32)

    dp[0] = cost[0]

    for i in range(1, L):
        for c in range(C):
            lo = max(0, c - max_step)
            hi = min(C, c + max_step + 1)
            best_prev = lo + int(np.argmin(dp[i - 1, lo:hi]))
            dp[i, c] = dp[i - 1, best_prev] + cost[i, c]
            parent[i, c] = best_prev

    # Traceback
    path = np.empty(L, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for i in range(L - 2, -1, -1):
        path[i] = parent[i + 1, path[i + 1]]

    return path


def straight_cut_score(
    heightmap: Heightmap,
    axis: int,
    position: float,
) -> float:
    """
    Score a straight-line cut: mean absolute height gradient crossing the cut.
    Lower is better (seam follows a flat contour).
    """
    H, W = heightmap.shape
    if axis == 0:
        idx = int(round(position * (H - 1)))
        idx = np.clip(idx, 0, H - 1)
        grad = np.abs(np.gradient(heightmap.data, axis=0))
        return float(np.mean(grad[idx, :]))
    else:
        idx = int(round(position * (W - 1)))
        idx = np.clip(idx, 0, W - 1)
        grad = np.abs(np.gradient(heightmap.data, axis=1))
        return float(np.mean(grad[:, idx]))
