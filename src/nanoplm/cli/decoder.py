"""
nanoPLM CLI - decoder (causal LM) pretraining.

Same YAML layout, data shards and training loop as ``nanoplm pretrain``; the
model uses causal attention and learns next-token prediction. YAML loading and
the run itself are shared with ``cli/pretrain.py``.
"""

from pathlib import Path
from typing import Optional

import click

from nanoplm.cli._common import ConfigErrorGroup, log_level_option
from nanoplm.cli.pretrain import load_pretrain_setup, run_pretraining_setup
from nanoplm.cli.templates import load_template
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertCLM
from nanoplm.pretraining.objectives import CausalLMObjective
from nanoplm.utils.common import create_dirs, read_yaml

_SECTIONS = (
    ("Main commands (scaffold a config, then run it)", ("get-yaml", "from-yaml")),
)


@click.group(name="decoder", cls=ConfigErrorGroup, sections=_SECTIONS)
@click.help_option("--help", "-h")
def decoder():
    """Pretrain a decoder (causal LM) protein language model."""


@decoder.command("from-yaml")
@log_level_option
@click.help_option("--help", "-h")
@click.argument(
    "config",
    default="decoder.yaml",
    type=click.Path(exists=True, dir_okay=False, readable=True),
)
def from_yaml(config: str):
    """Run decoder pretraining from a YAML file.

        model: {...}
        pretraining: {...}
        resume: {...}
    """
    raw = read_yaml(Path(config).resolve())
    setup = load_pretrain_setup(raw, CausalLMObjective())
    run_pretraining_setup(setup, PureProtModernBertCLM)


@decoder.command("get-yaml")
@click.help_option("--help", "-h")
@click.argument(
    "output",
    required=False,
    type=click.Path(dir_okay=True, writable=True, resolve_path=True),
)
@click.option("--force", is_flag=True, default=False, help="Overwrite if file exists")
def get_yaml(output: Optional[str], force: bool):
    """Generate a decoder pretraining YAML template.

    If OUTPUT is omitted, the file is saved as ./decoder.yaml. If OUTPUT is a
    directory, the file is saved as decoder.yaml inside it.
    """
    output_path = Path.cwd() / "decoder.yaml" if output is None else Path(output)
    if output_path.is_dir():
        output_path = output_path / "decoder.yaml"
    if output_path.exists() and not force:
        raise click.ClickException(f"{output_path} exists. Pass --force to overwrite it.")

    create_dirs(output_path)
    output_path.write_text(load_template("decoder"), encoding="utf-8")
    click.echo(f"Template written to: {output_path}")
