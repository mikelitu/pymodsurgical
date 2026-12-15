"""
Run one of the predefined interactive demos from config/demos.json.

Each entry in config/demos.json maps directly to the keyword arguments of
InteractiveDemo (``mode_shape_config`` plus the solver/display parameters),
using the same format as examples/liver_demo.json.

Usage:
    python scripts/run_demo.py --name liver --control mouse
"""
import json
import argparse
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "demos.json"
CONTROL_OPTIONS = ("mouse", "haptic")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the interactive demo.")
    parser.add_argument("--name", type=str, default="liver", help="Name of the demo (a key of the config file).")
    parser.add_argument("--control", type=str, default="mouse", choices=CONTROL_OPTIONS, help="Control method for the demo.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to the demos configuration file.")
    return parser


def load_demo_config(config_file: str | Path, name: str) -> dict:
    """
    Load the configuration of a single demo and check it has the
    structure expected by InteractiveDemo.
    """
    config_file = Path(config_file)
    with open(config_file) as f:
        config = json.load(f)

    if name not in config:
        raise KeyError(f"Demo '{name}' not found in {config_file}. Available demos: {sorted(config)}")

    demo_config = config[name]
    if not isinstance(demo_config.get("mode_shape_config"), dict):
        raise ValueError(f"Demo '{name}' must define a 'mode_shape_config' dictionary.")

    return demo_config


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    demo_config = load_demo_config(args.config, args.name)

    # Imported here so that --help and config errors do not need pygame/torch.
    from pymodal_surgical.apps.interactive_demo.interactive_demo import InteractiveDemo

    demo = InteractiveDemo(control_type=args.control, **demo_config)
    demo.run()


if __name__ == "__main__":
    main()
