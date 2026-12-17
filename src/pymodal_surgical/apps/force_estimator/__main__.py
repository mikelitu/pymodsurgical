"""
Command line interface for the force estimator application.

Usage:
    python -m pymodal_surgical.apps.force_estimator --config <path-to-config.json> [--output-dir DIR] [--plot]

The configuration file must contain two entries that map directly to the
arguments of :class:`ForceEstimator`:

* ``mode_shape_config``: configuration of the video used to calculate (or load
  from cache) the mode shapes.
* ``force_estimation_config``: configuration of the video to analyse. Besides the
  video reader keys (``video_path``, ``video_type``, ...) it accepts:

  - ``mode``: ``"simple"`` (one force vector per frame pair, averaged over the
    ROI) or ``"texture"`` (one force vector per pixel in the ROI).
  - ``start`` / ``end``: frame range to analyse (``end = 0`` means the end of
    the video).
  - ``pixels`` (optional): ROI as ``[[row_start, row_end], [col_start, col_end]]``.
    If missing, the ROI is selected interactively on the first frame.
  - ``save_force`` (optional, ``"texture"`` mode only): directory where the force
    video is saved.
"""

import argparse
import json
from pathlib import Path

VALID_MODES = ("simple", "texture")
REQUIRED_SECTIONS = ("mode_shape_config", "force_estimation_config")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pymodal_surgical.apps.force_estimator",
        description="Estimate the constraint force between consecutive frames of a video using its modal basis.",
    )
    parser.add_argument("--config", type=str, required=True, help="JSON file with 'mode_shape_config' and 'force_estimation_config'.")
    parser.add_argument("--start", type=int, default=None, help="First frame to analyse (overrides force_estimation_config.start).")
    parser.add_argument("--end", type=int, default=None, help="Last frame to analyse, 0 means end of video (overrides force_estimation_config.end).")
    parser.add_argument("--output-dir", type=str, default="results/forces", help="Directory where the estimated forces are saved as .npy.")
    parser.add_argument("--plot", action="store_true", help="Plot the normalized force (only for 'simple' mode).")
    return parser


def open_config(config_path: str | Path) -> dict:
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file {config_path} not found")

    with open(config_path, "r") as f:
        config = json.load(f)

    return config


def validate_config(config: dict) -> str:
    """
    Check that the configuration matches the ForceEstimator signature and
    return the force mode.
    """
    missing = [key for key in REQUIRED_SECTIONS if key not in config]
    if missing:
        raise KeyError(f"Missing sections in the config file: {missing}. Expected: {list(REQUIRED_SECTIONS)}")

    unexpected = [key for key in config if key not in REQUIRED_SECTIONS]
    if unexpected:
        raise KeyError(f"Unexpected sections in the config file: {unexpected}. Expected: {list(REQUIRED_SECTIONS)}")

    force_config = config["force_estimation_config"]
    force_mode = force_config.get("mode", "simple")
    if force_mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {force_mode}. Options are {VALID_MODES}")

    if force_mode == "simple" and force_config.get("save_force", ""):
        raise ValueError("'save_force' is only supported in 'texture' mode. Remove it or set mode to 'texture'.")

    return force_mode


def resolve_frame_range(start: int, end: int, video_length: int) -> tuple[int, int]:
    """
    Return the (start, end) frame range. Forces are computed between frames
    idx and idx + 1, so the last usable index is ``video_length``.
    """
    if end == 0 or end > video_length:
        end = video_length

    if start < 0 or start >= end - 1:
        raise ValueError(f"Invalid frame range: start={start}, end={end} (video length {video_length}). At least two frames are needed.")

    return start, end


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    config = open_config(args.config)
    force_mode = validate_config(config)
    simplify_force = force_mode == "simple"

    force_config = config["force_estimation_config"]
    start = args.start if args.start is not None else int(force_config.get("start", 0))
    end = args.end if args.end is not None else int(force_config.get("end", 0))

    # Heavy imports (torch, RAFT, depth models) only when actually running.
    import numpy as np
    from .force_estimator import ForceEstimator

    estimator = ForceEstimator(
        force_estimation_config=config["force_estimation_config"],
        mode_shape_config=config["mode_shape_config"],
    )

    start, end = resolve_frame_range(start, end, len(estimator.force_video_reader))

    forces = []
    try:
        for idx in range(start, end - 1):
            force = estimator.calculate_force(idx, idx + 1, simplify_force=simplify_force)
            forces.append(force.detach().cpu().numpy())
    finally:
        if estimator.save_force:
            estimator.force_video_writer.release()

    forces = np.stack(forces)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    output_file = output_dir / f"force_{Path(force_config['video_path']).stem}_{start}_{end}.npy"
    np.save(output_file, forces)
    print(f"Saved forces with shape {forces.shape} to {output_file}")

    if args.plot:
        if force_mode != "simple":
            raise ValueError("Cannot plot force data for texture mode")

        forces = (forces - forces.mean(axis=0)) / (forces.std(axis=0) + 1e-6)

        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        time = (1 / estimator.fps) * np.arange(0, forces.shape[0], 1)
        for i in range(2):
            axs[i].plot(time, forces[:, i])

        fig.supxlabel("Time (s)")
        fig.supylabel("Normalized Force")
        plt.show()


if __name__ == "__main__":
    main()
