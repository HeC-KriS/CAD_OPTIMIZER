"""Command-line interface for 3D FEA & Topology Optimization visualization."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .viewer import export_snapshot, view_comparison, view_fea, view_topopt

app = typer.Typer(
    name="visualization",
    help="3D Visualization for Topology Optimization and SfePy FEA results.",
    add_completion=False,
)


@app.command()
def main(
    fea: Optional[Path] = typer.Option(None, "--fea", help="Path to SfePy FEA .vtk result file."),
    topopt: Optional[Path] = typer.Option(None, "--topopt", help="Path to Topology Optimization .stl or .vtk file."),
    warp: float = typer.Option(0.0, "--warp", help="Displacement warp scale factor for FEA results."),
    screenshot: Optional[Path] = typer.Option(None, "--screenshot", help="Render off-screen and save PNG to path."),
) -> None:
    """View FEA / Topology Optimization meshes or export a headless PNG snapshot."""
    if fea is None and topopt is None:
        typer.secho("Error: Provide --fea, --topopt, or both.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    try:
        if screenshot is not None:
            out = export_snapshot(screenshot, fea_source=fea, topopt_source=topopt, warp_factor=warp)
            typer.echo(f"Saved snapshot: {out}")
            return

        if fea is not None and topopt is not None:
            view_comparison(topopt, fea, warp_factor=warp)
        elif fea is not None:
            view_fea(fea, warp_factor=warp)
        else:
            assert topopt is not None
            view_topopt(topopt)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
