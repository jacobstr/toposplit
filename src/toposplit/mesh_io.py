"""Mesh loading and saving for STL and 3MF formats."""

from pathlib import Path

import trimesh


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Load an STL or 3MF file, returning a single unified mesh."""
    scene_or_mesh = trimesh.load(str(path), force="mesh")

    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [g for g in scene_or_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        mesh = scene_or_mesh
    else:
        raise ValueError(f"Could not load a mesh from {path}")

    if not mesh.is_watertight:
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)

    return mesh


def save_mesh(mesh: trimesh.Trimesh, path: Path) -> None:
    """Save a mesh to STL or 3MF based on file extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".3mf":
        mesh.export(str(path), file_type="3mf")
    else:
        mesh.export(str(path), file_type="stl")
