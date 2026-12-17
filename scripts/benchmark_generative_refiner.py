"""
Estimate and (optionally) measure the cost of the generative refinement net.

Always prints the analytical parameter/MAC estimates (no torch needed). With
``--measure`` it times the bare network forward pass on random inputs with
random (untrained) weights, so no weights are downloaded or required. Timing
uses warm-up iterations and CUDA synchronisation; report the median and p95,
the GPU model, precision and resolution together with any number you quote.

Usage:
    python scripts/benchmark_generative_refiner.py --size 256 256 --size 512 512
    python scripts/benchmark_generative_refiner.py --size 480 640 --measure --precision fp16
"""
import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src" / "pymodal_surgical" / "modal_analysis" / "generative_refinement.py"
)


def load_module():
    # Loaded by path: importing the pymodal_surgical package loads RAFT weights.
    spec = importlib.util.spec_from_file_location("generative_refinement", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark the generative refinement network.")
    parser.add_argument("--size", type=int, nargs=2, action="append", metavar=("H", "W"),
                        help="Input size (repeatable). Default: 256 256 and 512 512.")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-res-blocks", type=int, default=4)
    parser.add_argument("--measure", action="store_true", help="Time the forward pass (needs torch).")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    return parser


def measure(gr, cfg, height, width, args) -> tuple[float, float]:
    import torch

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    dtype = torch.float16 if args.precision == "fp16" and device.type == "cuda" else torch.float32
    model = gr.build_model(cfg).to(device=device, dtype=dtype).eval()
    if args.compile:
        model = torch.compile(model)
    m = cfg.size_multiple
    ph, pw = -(-height // m) * m, -(-width // m) * m
    x = torch.rand(1, gr.IN_CHANNELS, ph, pw, device=device, dtype=dtype)
    editable = torch.ones(1, 1, ph, pw, device=device, dtype=dtype)
    times = []
    with torch.inference_mode():
        for i in range(args.warmup + args.iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x, editable)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= args.warmup:
                times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return statistics.median(times), times[int(0.95 * (len(times) - 1))]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    gr = load_module()
    cfg = gr.GenerativeRefinementConfig(base_channels=args.base_channels, num_res_blocks=args.num_res_blocks)
    for height, width in args.size or [(256, 256), (512, 512)]:
        est = gr.estimate_complexity(height, width, cfg.base_channels, cfg.channel_multipliers, cfg.num_res_blocks)
        line = f"{height}x{width}: params={est['params'] / 1e6:.2f}M  GMACs={est['gmacs']:.2f} (estimate)"
        if args.measure:
            median, p95 = measure(gr, cfg, height, width, args)
            line += f"  forward median={median:.2f} ms  p95={p95:.2f} ms  ({args.precision}, net only)"
        print(line)


if __name__ == "__main__":
    main()
