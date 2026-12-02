"""Command-line interface (CLI) for SfePy FEA Analyzer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint
from rich.table import Table

from .config import AnalysisRequest, MeshSettings
from .loads import parse_natural_language_intent
from .meshing import generate_tetrahedral_mesh
from .pipeline import FEAPipeline
from .utils import run_doctor, setup_fea_logger

app = typer.Typer(
    name="fea_analyzer",
    help="Autonomous SfePy-powered Finite Element Analysis (FEA) Engine.",
    add_completion=False,
)


@app.command()
def doctor() -> None:
    """Check environment, SfePy installation, meshing tools, and permissions."""
    results = run_doctor()
    if not results.get("sfepy", False):
        raise typer.Exit(code=1)


@app.command()
def validate_config(
    config: Path = typer.Argument(..., help="Path to JSON configuration file"),
) -> None:
    """Validate an FEA analysis configuration file without running a solve."""
    if not config.exists():
        typer.secho(f"Error: Config file not found: {config}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        req = AnalysisRequest.model_validate(data)
        typer.secho(f"Configuration is VALID! (Job: '{req.job_id}', Material: '{req.material}')", fg=typer.colors.GREEN, bold=True)
        typer.echo(f"  Input model  : {req.input_model_path}")
        typer.echo(f"  Fixed regions: {len(req.boundary_conditions.fixed_regions)}")
        typer.echo(f"  Loads        : {len(req.loads)}")
        typer.echo(f"  Required FOS : {req.safety_criteria.required_safety_factor}")
    except Exception as exc:
        typer.secho(f"Configuration Error: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@app.command()
def mesh(
    model: Path = typer.Argument(..., help="Path to input STL 3D geometry file"),
    element_size: float = typer.Option(2.5, "--element-size", "-e", help="Target element edge length in mm"),
    output_dir: Path = typer.Option(Path("output"), "--output", "-o", help="Directory to save generated mesh files"),
) -> None:
    """Generate and inspect a 3D tetrahedral volume mesh from an STL file."""
    if not model.exists():
        typer.secho(f"Error: Model not found: {model}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.echo(f"Meshing {model} with target element size {element_size} mm...")
    settings = MeshSettings(target_element_size=element_size)
    vol_mesh = generate_tetrahedral_mesh(model, settings=settings, output_dir=output_dir)

    table = Table(title="Generated 3D Tetrahedral Mesh Statistics")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Nodes", f"{vol_mesh.stats.num_nodes:,}")
    table.add_row("Tetrahedra", f"{vol_mesh.stats.num_elements:,}")
    table.add_row("Estimated Volume", f"{vol_mesh.stats.mesh_volume_mm3:,.2f} mm³")
    table.add_row("Min Element Size", f"{vol_mesh.stats.min_element_size_mm:.3f} mm")
    table.add_row("Max Element Size", f"{vol_mesh.stats.max_element_size_mm:.3f} mm")
    table.add_row("Bounding Box Min", str(vol_mesh.stats.bounding_box_min_mm))
    table.add_row("Bounding Box Max", str(vol_mesh.stats.bounding_box_max_mm))

    rprint(table)


@app.command()
def analyze(
    input_file: Optional[Path] = typer.Option(None, "--input", "-i", help="Path to input 3D model (STL or STEP)"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to JSON configuration file"),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Natural language load and support instruction"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Destination directory for output artifacts"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose debug logging"),
) -> None:
    """Run the complete SfePy FEA analysis pipeline."""
    setup_fea_logger(verbose=verbose)

    if config is not None:
        if not config.exists():
            typer.secho(f"Error: Config file not found: {config}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        data = json.loads(config.read_text(encoding="utf-8"))
        if input_file:
            data["input_model_path"] = str(input_file)
        if output:
            data["output_dir"] = str(output)

        req = AnalysisRequest.model_validate(data)

    elif prompt is not None:
        if not input_file or not input_file.exists():
            typer.secho(f"Error: Valid --input file is required when using --prompt.", fg=typer.colors.RED)
            raise typer.Exit(code=1)

        typer.echo(f"Interpreting natural-language prompt: \"{prompt}\"")
        parsed_dict = parse_natural_language_intent(prompt)
        parsed_dict["input_model_path"] = str(input_file)
        if output:
            parsed_dict["output_dir"] = str(output)

        # Print preview of interpreted load
        rprint("[bold cyan]Interpreted Load Intent Preview:[/bold cyan]")
        for ld in parsed_dict["loads"]:
            rprint(f"  • Load Type: [green]{ld.get('type')}[/green], Mag: {ld.get('magnitude')} {ld.get('unit')}, Dir: {ld.get('direction')}")
            rprint(f"    Target: {ld.get('target', {}).get('selector')}, Distribution: {ld.get('distribution')}")
        for bc in parsed_dict["boundary_conditions"]["fixed_regions"]:
            rprint(f"  • Support  : [green]Fixed[/green] on {bc.get('selector')}")

        req = AnalysisRequest.model_validate(parsed_dict)

    else:
        typer.secho("Error: Either --config or --prompt must be provided.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    pipeline = FEAPipeline()
    result = pipeline.run(req)

    if not result.is_success():
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
