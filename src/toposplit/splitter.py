"""
Mesh splitting along contour-following cut paths.

Strategy
--------
1.  Re-sample the original mesh to a heightmap (handled in heightmap.py).
2.  Find contour-following cut paths in 2D (also heightmap.py).
3.  For each MxN piece, determine which heightmap pixels belong to it.
4.  Reconstruct a watertight mesh for each piece:
      - Top surface : triangulated heightmap sub-grid (terrain surface).
      - Lateral walls: vertical quads along every boundary edge.
      - Bottom face  : flat mirror of top vertices at z_base.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from numpy.typing import NDArray

from toposplit.heightmap import Heightmap, find_cut_path


@dataclass
class SplitConfig:
    cols: int = 2                # number of column pieces (X axis)
    rows: int = 2                # number of row pieces    (Y axis)
    band_fraction: float = 0.04  # contour-search band width (fraction of model extent)
    max_step: int = 3            # max lateral pixels per DP step
    smoothing: float = 1.5       # Gaussian sigma for cost-map smoothing
    straight_threshold: float = 0.05
    # If the contour path's mean cost improvement over a straight line is below this
    # fraction of the straight-line cost, use the straight line instead.
    # 0.0 = always use contour path; 1.0 = always use straight line.


def compute_cut_paths(
    hm: Heightmap,
    cfg: SplitConfig,
) -> tuple[list[NDArray[np.int32]], list[NDArray[np.int32]]]:
    """
    Compute (x_cuts, y_cuts) — lists of per-row/per-col indices defining split boundaries.

    x_cuts[i]: shape (H,)  — path[row] = column index of the i-th vertical cut.
    y_cuts[j]: shape (W,)  — path[col] = row index of the j-th horizontal cut.
    """
    H, W = hm.shape

    x_cuts: list[NDArray[np.int32]] = []
    for i in range(1, cfg.cols):
        pos = i / cfg.cols
        path = find_cut_path(
            hm, axis=1, position=pos,
            band_fraction=cfg.band_fraction,
            max_step=cfg.max_step,
            smoothing_sigma=cfg.smoothing,
        )
        if cfg.straight_threshold > 0.0:
            straight_col = int(round(pos * (W - 1)))
            straight = np.full(H, straight_col, dtype=np.int32)
            path_cost = _path_cost(hm.data, path, axis=1)
            straight_cost = _path_cost(hm.data, straight, axis=1)
            if straight_cost > 0 and (straight_cost - path_cost) / straight_cost < cfg.straight_threshold:
                path = straight
        x_cuts.append(path)

    y_cuts: list[NDArray[np.int32]] = []
    for j in range(1, cfg.rows):
        pos = j / cfg.rows
        path = find_cut_path(
            hm, axis=0, position=pos,
            band_fraction=cfg.band_fraction,
            max_step=cfg.max_step,
            smoothing_sigma=cfg.smoothing,
        )
        if cfg.straight_threshold > 0.0:
            straight_row = int(round(pos * (H - 1)))
            straight = np.full(W, straight_row, dtype=np.int32)
            path_cost = _path_cost(hm.data, path, axis=0)
            straight_cost = _path_cost(hm.data, straight, axis=0)
            if straight_cost > 0 and (straight_cost - path_cost) / straight_cost < cfg.straight_threshold:
                path = straight
        y_cuts.append(path)

    return x_cuts, y_cuts


def _path_cost(data: NDArray, path: NDArray[np.int32], axis: int) -> float:
    """Mean absolute gradient crossed by the path (lower = better seam position)."""
    grad = np.abs(np.gradient(data, axis=axis))
    if axis == 1:
        rows = np.arange(len(path))
        cols = np.clip(path, 0, data.shape[1] - 1)
        return float(np.mean(grad[rows, cols]))
    else:
        cols = np.arange(len(path))
        rows = np.clip(path, 0, data.shape[0] - 1)
        return float(np.mean(grad[rows, cols]))


def build_piece_mask(
    hm: Heightmap,
    piece_col: int,
    piece_row: int,
    x_cuts: list[NDArray[np.int32]],
    y_cuts: list[NDArray[np.int32]],
) -> NDArray[np.bool_]:
    """
    Return a boolean mask (H, W) of pixels belonging to piece (piece_col, piece_row).

    piece_col increases left→right (X), piece_row increases bottom→top (Y).
    x_cuts define vertical boundaries (separating column pieces).
    y_cuts define horizontal boundaries (separating row pieces).
    """
    H, W = hm.shape
    mask = np.ones((H, W), dtype=bool)

    # Left boundary (vertical cut to the left of this piece)
    if piece_col > 0:
        left_path = x_cuts[piece_col - 1]   # path[row] = boundary column
        for r in range(H):
            mask[r, : left_path[r] + 1] = False

    # Right boundary (vertical cut to the right of this piece)
    if piece_col < len(x_cuts):
        right_path = x_cuts[piece_col]
        for r in range(H):
            mask[r, right_path[r] :] = False

    # Bottom boundary (horizontal cut below this piece)
    if piece_row > 0:
        bottom_path = y_cuts[piece_row - 1]  # path[col] = boundary row
        for c in range(W):
            mask[: bottom_path[c] + 1, c] = False

    # Top boundary (horizontal cut above this piece)
    if piece_row < len(y_cuts):
        top_path = y_cuts[piece_row]
        for c in range(W):
            mask[top_path[c] :, c] = False

    return mask


def heightmap_piece_to_mesh(
    hm: Heightmap,
    mask: NDArray[np.bool_],
    z_base: float | None = None,
) -> trimesh.Trimesh:
    """
    Build a watertight, 3D-printable mesh for a masked region of a heightmap.

    Construction:
      1. Top surface — terrain triangles for all valid (masked) 2×2 pixel quads.
      2. Bottom surface — flat mirror of the top vertices at z_base (reversed winding).
      3. Lateral walls — vertical quads along every boundary edge of the top mesh.

    Face winding convention: counter-clockwise when viewed from outside the solid,
    so top faces wind CCW from above (+Z), bottom faces CCW from below (−Z).
    """
    if z_base is None:
        z_base = hm.z_base

    H, W = hm.shape
    data = hm.data

    # ── 1. Top-surface vertices ──────────────────────────────────────────────
    top_vertices: list[list[float]] = []
    top_idx = np.full((H, W), -1, dtype=np.int64)

    for r in range(H):
        for c in range(W):
            if mask[r, c]:
                top_idx[r, c] = len(top_vertices)
                top_vertices.append([
                    float(hm.xs[c]),
                    float(hm.ys[r]),
                    float(data[r, c]),
                ])

    n_top = len(top_vertices)
    if n_top == 0:
        return trimesh.Trimesh()

    # ── 2. Top-surface triangles ─────────────────────────────────────────────
    # For each 2×2 pixel quad [tl, tr, bl, br], emit triangles with CCW winding
    # viewed from +Z so the normal points upward:
    #   Triangle A: [tl, tr, bl]  — verified CCW for +Z normal
    #   Triangle B: [tr, br, bl]  — verified CCW for +Z normal
    top_faces: list[list[int]] = []

    for r in range(H - 1):
        for c in range(W - 1):
            tl = top_idx[r,     c    ]
            tr = top_idx[r,     c + 1]
            bl = top_idx[r + 1, c    ]
            br = top_idx[r + 1, c + 1]

            if tl >= 0 and tr >= 0 and bl >= 0 and br >= 0:
                top_faces.append([tl, tr, bl])
                top_faces.append([tr, br, bl])
            elif tl >= 0 and tr >= 0 and bl >= 0:
                top_faces.append([tl, tr, bl])
            elif tl >= 0 and tr >= 0 and br >= 0:
                top_faces.append([tl, tr, br])
            elif tl >= 0 and bl >= 0 and br >= 0:
                top_faces.append([tl, br, bl])
            elif tr >= 0 and bl >= 0 and br >= 0:
                top_faces.append([tr, br, bl])

    if not top_faces:
        return trimesh.Trimesh()

    # ── 3. Build a temporary top mesh to find boundary edges ─────────────────
    top_arr = np.asarray(top_vertices, dtype=np.float64)
    top_faces_arr = np.asarray(top_faces, dtype=np.int64)
    top_mesh = trimesh.Trimesh(vertices=top_arr, faces=top_faces_arr, process=False)

    # Boundary edges appear in exactly one triangle face
    edges_sorted = np.sort(top_mesh.edges_unique, axis=1)
    edge_counts = top_mesh.edges_unique_inverse
    # trimesh provides edges_unique and edges_unique_inverse
    # Count how many faces reference each unique edge
    face_count = np.bincount(
        top_mesh.edges_unique_inverse, minlength=len(top_mesh.edges_unique)
    )
    boundary_edge_mask = face_count == 1
    boundary_edges = top_mesh.edges_unique[boundary_edge_mask]  # shape (B, 2)

    # ── 4. Assemble all vertices: top + bottom ───────────────────────────────
    bottom_vertices = np.column_stack([
        top_arr[:, 0],
        top_arr[:, 1],
        np.full(n_top, float(z_base)),
    ])  # shape (n_top, 3)

    all_verts = np.vstack([top_arr, bottom_vertices])
    # Bottom vertex index = top vertex index + n_top
    def bot(vi: int) -> int:
        return int(vi) + n_top

    # ── 5. Bottom-surface triangles (reversed winding for −Z normal) ─────────
    bottom_faces = [[f[0] + n_top, f[2] + n_top, f[1] + n_top] for f in top_faces]

    # ── 6. Lateral wall quads along each boundary edge ───────────────────────
    # For edge (v0, v1) on the boundary, the wall drops from the top surface
    # to z_base. Winding is arranged so the normal points outward (away from
    # the solid). We emit two triangles per quad:
    #   [v0, v1, bot(v1)]  and  [v0, bot(v1), bot(v0)]
    # trimesh.repair.fix_normals will correct any mis-oriented faces.
    wall_faces: list[list[int]] = []
    for v0, v1 in boundary_edges:
        b0, b1 = bot(v0), bot(v1)
        wall_faces.append([int(v0), int(v1), b1])
        wall_faces.append([int(v0), b1, b0])

    # ── 7. Combine and repair ────────────────────────────────────────────────
    all_faces = (
        top_faces
        + bottom_faces
        + wall_faces
    )
    faces_arr = np.asarray(all_faces, dtype=np.int64)

    mesh = trimesh.Trimesh(vertices=all_verts, faces=faces_arr, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def split_mesh(
    hm: Heightmap,
    cfg: SplitConfig,
) -> dict[tuple[int, int], trimesh.Trimesh]:
    """
    Split the heightmap into cfg.cols × cfg.rows pieces.

    Returns a dict mapping (col_idx, row_idx) → trimesh.Trimesh.
    col_idx increases left→right (X), row_idx increases bottom→top (Y).
    """
    x_cuts, y_cuts = compute_cut_paths(hm, cfg)

    pieces: dict[tuple[int, int], trimesh.Trimesh] = {}
    for ci in range(cfg.cols):
        for ri in range(cfg.rows):
            mask = build_piece_mask(hm, ci, ri, x_cuts, y_cuts)
            if not np.any(mask):
                continue
            mesh = heightmap_piece_to_mesh(hm, mask, z_base=hm.z_base)
            pieces[(ci, ri)] = mesh

    return pieces
