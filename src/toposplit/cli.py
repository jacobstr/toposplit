"""Command-line interface for toposplit."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(
    name="toposplit",
    help="Split topographic 3D models into print-bed segments, following contour lines.",
    add_completion=False,
)
console = Console()


@app.command()
def split(
    input_file: Annotated[Path, typer.Argument(help="Input STL or 3MF file")],
    cols: Annotated[int, typer.Option("--cols", "-c", help="Number of column pieces (X axis)")] = 2,
    rows: Annotated[int, typer.Option("--rows", "-r", help="Number of row pieces (Y axis)")] = 2,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")] = Path("output"),
    output_format: Annotated[str, typer.Option("--format", "-f", help="Output format: stl or 3mf")] = "stl",
    resolution: Annotated[int, typer.Option("--resolution", help="Heightmap raster resolution")] = 512,
    band: Annotated[float, typer.Option("--band", help="Contour search band (fraction of model size, e.g. 0.04)")] = 0.04,
    max_step: Annotated[int, typer.Option("--max-step", help="Max lateral pixel step per DP iteration")] = 3,
    smoothing: Annotated[float, typer.Option("--smoothing", help="Gaussian sigma for cost-map smoothing")] = 1.5,
    straight_threshold: Annotated[float, typer.Option(
        "--straight-threshold",
        help=(
            "If contour improvement over straight cut is below this fraction of straight cost, "
            "use a straight cut instead. 0.0 = always contour, 1.0 = always straight."
        ),
    )] = 0.05,
    visualize: Annotated[bool, typer.Option("--visualize", "-v", help="Save a cut-preview image")] = False,
    vis_output: Annotated[Optional[Path], typer.Option("--vis-output", help="Path for visualization PNG")] = None,
) -> None:
    """
    Split a topographic STL/3MF model into COLS×ROWS pieces.

    Cut lines follow terrain contours where possible, falling back to straight
    lines when the contour improvement is below --straight-threshold.

    Example:

      toposplit terrain.stl --cols 3 --rows 2 --output-dir pieces/
    """
    if not input_file.exists():
        console.print(f"[red]File not found:[/red] {input_file}")
        raise typer.Exit(code=1)

    if output_format not in ("stl", "3mf"):
        console.print("[red]--format must be 'stl' or '3mf'[/red]")
        raise typer.Exit(code=1)

    # ---- lazy imports so the CLI starts fast ----
    from toposplit.heightmap import extract_heightmap
    from toposplit.mesh_io import load_mesh, save_mesh
    from toposplit.splitter import SplitConfig, split_mesh

    cfg = SplitConfig(
        cols=cols,
        rows=rows,
        band_fraction=band,
        max_step=max_step,
        smoothing=smoothing,
        straight_threshold=straight_threshold,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        t = progress.add_task("Loading mesh…")
        mesh = load_mesh(input_file)
        bounds = mesh.bounds
        console.print(
            f"[green]Loaded[/green] {input_file.name}  "
            f"({len(mesh.vertices):,} verts, {len(mesh.faces):,} faces)"
        )
        console.print(
            f"  Bounds X [{bounds[0,0]:.1f}, {bounds[1,0]:.1f}]  "
            f"Y [{bounds[0,1]:.1f}, {bounds[1,1]:.1f}]  "
            f"Z [{bounds[0,2]:.1f}, {bounds[1,2]:.1f}]"
        )

        progress.update(t, description=f"Rasterizing to {resolution}×{resolution} heightmap…")
        hm = extract_heightmap(mesh, resolution=resolution)

        if visualize:
            from toposplit.visualize import plot_cuts
            vis_path = vis_output or (output_dir / "cuts_preview.png")
            progress.update(t, description="Generating cut preview…")
            output_dir.mkdir(parents=True, exist_ok=True)
            plot_cuts(hm, cfg, output_path=vis_path)

        progress.update(t, description=f"Computing {cols}×{rows} contour-following cuts…")
        pieces = split_mesh(hm, cfg)

        table = Table(title=f"Pieces ({cols}×{rows})")
        table.add_column("File")
        table.add_column("Verts", justify="right")
        table.add_column("Faces", justify="right")
        table.add_column("Watertight")

        stem = input_file.stem
        for (ci, ri), piece_mesh in sorted(pieces.items()):
            fname = f"{stem}_c{ci}_r{ri}.{output_format}"
            out_path = output_dir / fname
            progress.update(t, description=f"Saving {fname}…")
            save_mesh(piece_mesh, out_path)
            table.add_row(
                fname,
                f"{len(piece_mesh.vertices):,}",
                f"{len(piece_mesh.faces):,}",
                "[green]yes[/green]" if piece_mesh.is_watertight else "[yellow]no[/yellow]",
            )

        progress.stop()

    console.print(table)
    console.print(f"\n[green]Done.[/green] {len(pieces)} pieces saved to [bold]{output_dir}[/bold]")


@app.command()
def info(
    input_file: Annotated[Path, typer.Argument(help="Input STL or 3MF file")],
    resolution: Annotated[int, typer.Option("--resolution", help="Heightmap resolution for analysis")] = 256,
) -> None:
    """Show mesh info and a quick analysis of good split positions."""
    if not input_file.exists():
        console.print(f"[red]File not found:[/red] {input_file}")
        raise typer.Exit(code=1)

    from toposplit.heightmap import extract_heightmap, straight_cut_score
    from toposplit.mesh_io import load_mesh

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console, transient=True) as p:
        t = p.add_task("Loading…")
        mesh = load_mesh(input_file)
        p.update(t, description="Rasterizing…")
        hm = extract_heightmap(mesh, resolution=resolution)

    bounds = mesh.bounds
    console.print(f"\n[bold]{input_file.name}[/bold]")
    console.print(f"  Vertices : {len(mesh.vertices):,}")
    console.print(f"  Faces    : {len(mesh.faces):,}")
    console.print(f"  Watertight: {'yes' if mesh.is_watertight else 'no'}")
    console.print(
        f"  Bounds X [{bounds[0,0]:.2f}, {bounds[1,0]:.2f}]  "
        f"Y [{bounds[0,1]:.2f}, {bounds[1,1]:.2f}]  "
        f"Z [{bounds[0,2]:.2f}, {bounds[1,2]:.2f}]"
    )

    console.print("\n[dim]Straight-cut gradient scores (lower = better seam):[/dim]")
    table = Table()
    table.add_column("Axis")
    table.add_column("Position")
    table.add_column("Score", justify="right")

    for frac in (0.25, 0.333, 0.5, 0.667, 0.75):
        for axis, label in ((1, "vertical (X)"), (0, "horizontal (Y)")):
            score = straight_cut_score(hm, axis=axis, position=frac)
            table.add_row(label, f"{frac:.0%}", f"{score:.4f}")

    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
