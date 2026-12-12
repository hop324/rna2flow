"""Shared command-line path overrides for configured workflows."""

from .data import load_config


def add_path_arguments(parser):
    """Allow paths in the configuration to be overridden from the command line."""
    parser.add_argument("--data-dir", help="Override the configured data directory")
    parser.add_argument("--split-path", help="Override the configured split JSON path")
    parser.add_argument("--out-dir", help="Override the configured output directory")


def load_cli_config(args):
    """Load a configuration and apply explicitly supplied path overrides."""
    cfg = load_config(args.config)
    for key in ("data_dir", "split_path", "out_dir"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    return cfg
