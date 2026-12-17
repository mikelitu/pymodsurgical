"""
Optional real-time generative refinement of warped frames.

``optical_flow.warp_flow`` synthesises a deformed frame by resampling the
reference frame with a modal deformation map. Pure warping produces
artifacts: black holes where the sampling grid leaves the image
(disocclusions), smearing/stretching under large displacements and no
texture synthesis. This module adds an *optional* post-processing stage that
runs a lightweight, single-forward-pass neural renderer on the warped frame
and its conditioning maps (validity, depth, displacement and optionally the
modal coordinates) to inpaint holes and soften stretching.

Design goals (see ``docs/generative_refinement.md``):

* **Residual + gated output**: the network predicts a bounded correction
  ``tanh(delta)`` and a gate. Inside invalid (hole) pixels the correction is
  applied fully; on valid tissue it is capped by ``valid_strength`` so the
  model cannot repaint anatomy that the warp reproduced correctly.
* **Real-time budget**: a small residual U-Net (~1.64 M parameters,
  ~4.1 GMACs at 256x256 with the defaults; analytical estimates, see
  :func:`estimate_complexity`).
* **Never break the pipeline**: if the stage is disabled, torch is missing,
  the weights are missing/invalid or anything fails at runtime,
  :meth:`GenerativeRefiner.refine` returns the warped frame unchanged and
  logs a warning once.

Importing this file only needs the standard library: ``torch`` and ``numpy``
are imported lazily and no weights are loaded at import time.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Number of conditioning channels concatenated to the RGB input:
#: validity (1) + depth (1) + normalised displacement (2).
COND_CHANNELS = 4
IN_CHANNELS = 3 + COND_CHANNELS
#: Output channels of the head: RGB correction (3) + gate logit (1).
OUT_CHANNELS = 4
#: Displacements are divided by ``FLOW_NORM * max(H, W)`` so that a
#: displacement of 5% of the image size maps to 1.0 (resolution independent).
FLOW_NORM = 0.05

_PRECISIONS = ("fp16", "fp32")
_OUTSIDE_MASK = ("keep", "refine")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GenerativeRefinementConfig:
    """
    Configuration of the generative refinement stage.

    Mirrors the ``generative_refinement`` block of the video generator JSON
    config. Unknown keys raise ``ValueError`` so typos are caught early.

    Attributes:
        enabled: Master switch. ``False`` (default) keeps the original
            warp-only behaviour bit-for-bit.
        weights_path: Path to a ``.pt``/``.pth`` state dict (optionally
            wrapped as ``{"state_dict": ..., "config": ...}``) or a
            ``.safetensors`` file.
        device: ``"auto"`` (CUDA if available), ``"cpu"``, ``"cuda"`` or
            ``"cuda:N"``.
        precision: ``"fp16"`` or ``"fp32"``. fp16 silently falls back to fp32
            on CPU.
        base_channels: Width of the first U-Net level.
        channel_multipliers: Width multiplier per level; the number of levels
            sets the number of stride-2 downsamplings (``len - 1``).
        num_res_blocks: Residual blocks at the bottleneck.
        modal_dim: Number of real features of the (flattened, real+imag)
            modal coordinates used for FiLM conditioning. 0 disables it.
        input_size: Optional ``[H, W]`` inference resolution. The predicted
            correction is upsampled and applied to the native-resolution warp,
            so valid detail is preserved. ``None`` runs at native resolution.
        valid_strength: Maximum per-pixel change (in [0, 1] intensity units)
            the network may apply to valid (non-hole) pixels.
        outside_mask: ``"keep"`` leaves pixels outside the tissue mask
            untouched; ``"refine"`` lets the model edit them as well.
        depth_culled_as_holes: Treat depth-culled pixels (black in the warp
            when ``inverse=False``) as holes to inpaint. Off by default since
            the culling is an intentional framing effect of ``warp_flow``.
        allow_random_init: Run with randomly initialised weights when
            ``weights_path`` is missing. Only for latency benchmarks; the
            zero-initialised head makes the output equal the input.
        compile: Wrap the model with ``torch.compile`` (best effort).
        channels_last: Use channels-last memory format on CUDA.
    """
    enabled: bool = False
    weights_path: str | None = None
    device: str = "auto"
    precision: str = "fp16"
    base_channels: int = 32
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 4
    modal_dim: int = 0
    input_size: tuple[int, int] | None = None
    valid_strength: float = 0.15
    outside_mask: str = "keep"
    depth_culled_as_holes: bool = False
    allow_random_init: bool = False
    compile: bool = False
    channels_last: bool = True

    def __post_init__(self) -> None:
        self.channel_multipliers = tuple(self.channel_multipliers)
        if self.input_size is not None:
            self.input_size = tuple(self.input_size)
        self.validate()

    def validate(self) -> None:
        def _is_pos_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool) and v > 0

        if not isinstance(self.enabled, bool):
            raise ValueError("generative_refinement.enabled must be a boolean")
        if self.weights_path is not None and not isinstance(self.weights_path, str):
            raise ValueError("generative_refinement.weights_path must be a string or null")
        if not isinstance(self.device, str) or not (
            self.device in ("auto", "cpu", "cuda") or self.device.startswith("cuda:")
        ):
            raise ValueError(f"generative_refinement.device must be auto/cpu/cuda[:N], got {self.device!r}")
        if self.precision not in _PRECISIONS:
            raise ValueError(f"generative_refinement.precision must be one of {_PRECISIONS}")
        if not _is_pos_int(self.base_channels):
            raise ValueError("generative_refinement.base_channels must be a positive integer")
        if not self.channel_multipliers or not all(_is_pos_int(m) for m in self.channel_multipliers):
            raise ValueError("generative_refinement.channel_multipliers must be a non-empty list of positive integers")
        if not isinstance(self.num_res_blocks, int) or isinstance(self.num_res_blocks, bool) or self.num_res_blocks < 0:
            raise ValueError("generative_refinement.num_res_blocks must be a non-negative integer")
        if not isinstance(self.modal_dim, int) or isinstance(self.modal_dim, bool) or self.modal_dim < 0:
            raise ValueError("generative_refinement.modal_dim must be a non-negative integer")
        if self.input_size is not None and (
            len(self.input_size) != 2 or not all(_is_pos_int(s) for s in self.input_size)
        ):
            raise ValueError("generative_refinement.input_size must be null or [H, W] with positive integers")
        if not isinstance(self.valid_strength, (int, float)) or not 0.0 <= float(self.valid_strength) <= 1.0:
            raise ValueError("generative_refinement.valid_strength must be in [0, 1]")
        if self.outside_mask not in _OUTSIDE_MASK:
            raise ValueError(f"generative_refinement.outside_mask must be one of {_OUTSIDE_MASK}")
        for name in ("depth_culled_as_holes", "allow_random_init", "compile", "channels_last"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"generative_refinement.{name} must be a boolean")

    @classmethod
    def from_dict(cls, config: dict | None) -> "GenerativeRefinementConfig":
        """Build a config from a (possibly missing or partial) JSON block."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if not isinstance(config, dict):
            raise ValueError("generative_refinement must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"Unknown generative_refinement keys: {sorted(unknown)}")
        return cls(**config)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["channel_multipliers"] = list(self.channel_multipliers)
        if self.input_size is not None:
            d["input_size"] = list(self.input_size)
        return d

    @property
    def size_multiple(self) -> int:
        """Spatial size the network input is padded to."""
        return 2 ** (len(self.channel_multipliers) - 1)


# ---------------------------------------------------------------------------
# Analytical complexity estimate (pure Python, no torch needed)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ConvSpec:
    name: str
    in_ch: int
    out_ch: int
    kernel: int
    scale: int  # output resolution divisor w.r.t. the (padded) input


def _layer_plan(
    base_channels: int,
    channel_multipliers: tuple[int, ...],
    num_res_blocks: int,
    in_channels: int = IN_CHANNELS,
) -> list[_ConvSpec]:
    """Return the conv layers of :class:`RefinementNet`, in order."""
    ch = [base_channels * m for m in channel_multipliers]
    levels = len(ch)
    plan = [_ConvSpec("stem", in_channels, ch[0], 3, 1)]
    for i in range(1, levels):
        plan.append(_ConvSpec(f"down{i}", ch[i - 1], ch[i], 3, 2 ** i))
    bottleneck_scale = 2 ** (levels - 1)
    for b in range(num_res_blocks):
        plan.append(_ConvSpec(f"res{b}.conv1", ch[-1], ch[-1], 3, bottleneck_scale))
        plan.append(_ConvSpec(f"res{b}.conv2", ch[-1], ch[-1], 3, bottleneck_scale))
    for i in range(levels - 1, 0, -1):
        plan.append(_ConvSpec(f"up{i}.lateral", ch[i], ch[i - 1], 1, 2 ** i))
        plan.append(_ConvSpec(f"up{i}.fuse", ch[i - 1], ch[i - 1], 3, 2 ** (i - 1)))
    plan.append(_ConvSpec("head", ch[0], OUT_CHANNELS, 3, 1))
    return plan


def estimate_complexity(
    height: int,
    width: int,
    base_channels: int = 32,
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 4),
    num_res_blocks: int = 4,
    modal_dim: int = 0,
) -> dict:
    """
    Analytically estimate parameters and multiply-accumulates of one forward
    pass of :class:`RefinementNet` for a ``height x width`` input.

    The input is padded to a multiple of ``2 ** (levels - 1)`` as done at
    inference. Elementwise ops (activations, upsampling, gating) are ignored,
    so the MAC count is a lower bound dominated by convolutions. These are
    *estimates*, not measurements.

    Returns:
        dict with ``params``, ``macs``, ``gmacs``, ``gflops`` (= 2 * MACs),
        ``padded_size`` and ``per_layer`` (name -> MACs).
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    multiple = 2 ** (len(channel_multipliers) - 1)
    ph = int(math.ceil(height / multiple) * multiple)
    pw = int(math.ceil(width / multiple) * multiple)

    params = 0
    macs = 0
    per_layer = {}
    for spec in _layer_plan(base_channels, tuple(channel_multipliers), num_res_blocks):
        k2 = spec.kernel * spec.kernel
        params += k2 * spec.in_ch * spec.out_ch + spec.out_ch
        out_pixels = (ph // spec.scale) * (pw // spec.scale)
        layer_macs = k2 * spec.in_ch * spec.out_ch * out_pixels
        per_layer[spec.name] = layer_macs
        macs += layer_macs
    if modal_dim > 0:
        bottleneck = base_channels * channel_multipliers[-1]
        params += modal_dim * 2 * bottleneck + 2 * bottleneck
        macs += modal_dim * 2 * bottleneck
    return {
        "params": params,
        "macs": macs,
        "gmacs": macs / 1e9,
        "gflops": 2 * macs / 1e9,
        "padded_size": (ph, pw),
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Backend-agnostic helpers (work with numpy arrays and torch tensors)
# ---------------------------------------------------------------------------

def compute_validity(
    flow_x,
    flow_y,
    xs,
    ys,
    height: int,
    width: int,
    mask=None,
    depth=None,
    near: float = 0.05,
    far: float = 0.95,
    use_depth: bool = False,
):
    """
    Boolean map of pixels whose warp sample is trustworthy.

    A pixel is valid if its sampling location ``(x + u, y + v)`` falls inside
    the image (``warp_flow`` pads with zeros otherwise), it lies inside the
    tissue mask (if given) and, when ``use_depth`` is set, its depth is within
    ``[near, far]``. Only uses comparison/logical operators so it works for
    both numpy arrays and torch tensors of broadcastable shapes.
    """
    sx = xs + flow_x
    sy = ys + flow_y
    valid = (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
    if mask is not None:
        valid = valid & (mask > 0)
    if use_depth and depth is not None:
        valid = valid & (depth >= near) & (depth <= far)
    return valid


# ---------------------------------------------------------------------------
# Network (requires torch; built lazily)
# ---------------------------------------------------------------------------

_NET_CLASS = None


def _get_net_class():
    """Define :class:`RefinementNet` on first use so torch stays optional."""
    global _NET_CLASS
    if _NET_CLASS is not None:
        return _NET_CLASS

    import torch
    from torch import nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
            self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
            self.act = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            return x + self.conv2(self.act(self.conv1(x)))

    class UpBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.lateral = nn.Conv2d(in_ch, out_ch, 1)
            self.fuse = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.act = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x, skip):
            # 1x1 projection at low resolution before upsampling keeps MACs low.
            x = F.interpolate(self.lateral(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.act(self.fuse(x + skip))

    class RefinementNet(nn.Module):
        """
        Mask-gated residual U-Net renderer.

        Input ``x`` is ``[rgb(3), validity(1), depth(1), flow(2)]`` in
        ``N x 7 x H x W`` with ``H, W`` multiples of ``2 ** (levels - 1)``;
        ``editable`` (``N x 1 x H x W``) zeroes the correction where pixels
        must not change. Output is the refined RGB in ``[0, 1]``::

            hole = 1 - validity
            w    = editable * (hole + (1 - hole) * sigmoid(g) * valid_strength)
            out  = clamp(rgb + w * tanh(delta), 0, 1)

        so on valid pixels ``|out - rgb| <= valid_strength`` by construction.
        """

        def __init__(
            self,
            base_channels: int = 32,
            channel_multipliers: tuple[int, ...] = (1, 2, 4, 4),
            num_res_blocks: int = 4,
            modal_dim: int = 0,
            valid_strength: float = 0.15,
        ):
            super().__init__()
            ch = [base_channels * m for m in channel_multipliers]
            self.valid_strength = float(valid_strength)
            self.act = nn.LeakyReLU(0.2, inplace=True)
            self.stem = nn.Conv2d(IN_CHANNELS, ch[0], 3, padding=1)
            self.downs = nn.ModuleList(
                nn.Conv2d(ch[i - 1], ch[i], 3, stride=2, padding=1) for i in range(1, len(ch))
            )
            self.res = nn.Sequential(*[ResBlock(ch[-1]) for _ in range(num_res_blocks)])
            self.film = nn.Linear(modal_dim, 2 * ch[-1]) if modal_dim > 0 else None
            self.ups = nn.ModuleList(UpBlock(ch[i], ch[i - 1]) for i in range(len(ch) - 1, 0, -1))
            self.head = nn.Conv2d(ch[0], OUT_CHANNELS, 3, padding=1)
            # Zero-init: an untrained network is the identity (out == rgb).
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            if self.film is not None:
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)

        def forward(self, x, editable, modal=None):
            rgb = x[:, :3]
            validity = x[:, 3:4]
            h = self.act(self.stem(x))
            skips = [h]
            for down in self.downs:
                h = self.act(down(h))
                skips.append(h)
            h = self.res(h)
            if self.film is not None and modal is not None:
                gamma, beta = self.film(modal).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
                h = h * (1 + gamma) + beta
            for up, skip in zip(self.ups, reversed(skips[:-1])):
                h = up(h, skip)
            out = self.head(h)
            delta, gate = out[:, :3], out[:, 3:4]
            hole = 1.0 - validity
            w = editable * (hole + (1.0 - hole) * torch.sigmoid(gate) * self.valid_strength)
            return torch.clamp(rgb + w * torch.tanh(delta), 0.0, 1.0)

    _NET_CLASS = RefinementNet
    return RefinementNet


def build_model(config: GenerativeRefinementConfig):
    """Instantiate the (untrained) refinement network. Requires torch."""
    net_cls = _get_net_class()
    return net_cls(
        base_channels=config.base_channels,
        channel_multipliers=config.channel_multipliers,
        num_res_blocks=config.num_res_blocks,
        modal_dim=config.modal_dim,
        valid_strength=config.valid_strength,
    )


def _load_state_dict(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not contain a state dict")
    # Checkpoints saved from torch.compile / DataParallel wrappers.
    for prefix in ("_orig_mod.", "module."):
        state = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()}
    return state


# ---------------------------------------------------------------------------
# Refiner wrapper
# ---------------------------------------------------------------------------

class GenerativeRefiner:
    """
    Fail-safe wrapper applying :class:`RefinementNet` after ``warp_flow``.

    ``refine`` takes and returns ``H x W x 3`` uint8 frames (the
    ``warp_flow`` convention). Whenever the stage is not usable it returns the
    input object unchanged.
    """

    def __init__(self, config: GenerativeRefinementConfig | dict | None = None):
        self.config = GenerativeRefinementConfig.from_dict(config)
        self._warned: set[str] = set()
        self._model = None
        self._torch = None
        self._device = None
        self._dtype = None
        if self.config.enabled:
            try:
                self._load()
            except Exception as exc:  # noqa: BLE001 - must never crash the pipeline
                self._model = None
                self._warn_once("load", f"Generative refinement disabled: {exc}")

    # -- state ---------------------------------------------------------------
    @property
    def active(self) -> bool:
        """True if refinement will actually be applied."""
        return self.config.enabled and self._model is not None

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message)

    def _load(self) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is not installed") from exc
        cfg = self.config

        weights = Path(cfg.weights_path) if cfg.weights_path else None
        if weights is None or not weights.is_file():
            if not cfg.allow_random_init:
                raise FileNotFoundError(f"weights not found: {cfg.weights_path!r}")
            self._warn_once("random", "Generative refinement running with random weights (benchmark only).")
            weights = None

        if cfg.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(cfg.device)
        dtype = torch.float16 if cfg.precision == "fp16" and device.type == "cuda" else torch.float32

        model = build_model(cfg)
        if weights is not None:
            model.load_state_dict(_load_state_dict(weights), strict=True)
        model = model.to(device=device, dtype=dtype).eval()
        if cfg.channels_last and device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        if cfg.compile:
            try:
                model = torch.compile(model)
            except Exception as exc:  # noqa: BLE001
                self._warn_once("compile", f"torch.compile failed, using eager mode: {exc}")

        self._torch, self._device, self._dtype, self._model = torch, device, dtype, model

    # -- public API ------------------------------------------------------------
    def refine(
        self,
        warped_frame,
        mask=None,
        depth=None,
        displacement=None,
        modal_coordinates=None,
        near: float = 0.05,
        far: float = 0.95,
        inverse: bool = False,
    ):
        """
        Refine a warped frame.

        Args:
            warped_frame: ``H x W x 3`` uint8 array returned by ``warp_flow``.
            mask: Optional ``H x W`` tissue mask (non-zero = tissue).
            depth: Optional ``H x W`` normalised depth map in [0, 1].
            displacement: Optional ``2 x H x W`` (or ``1 x 2 x H x W``)
                deformation map in pixels (numpy or torch), x first.
            modal_coordinates: Optional modal coordinates (complex allowed);
                flattened as ``[real, imag]`` and used only if
                ``modal_dim`` matches.
            near, far, inverse: Same meaning as in ``warp_flow``.

        Returns:
            Refined ``H x W x 3`` uint8 frame, or ``warped_frame`` itself if
            the stage is disabled/unavailable or fails.
        """
        if not self.active:
            return warped_frame
        try:
            return self._refine(warped_frame, mask, depth, displacement, modal_coordinates, near, far, inverse)
        except Exception as exc:  # noqa: BLE001 - must never crash the pipeline
            self._warn_once("runtime", f"Generative refinement failed, returning warped frame: {exc}")
            return warped_frame

    __call__ = refine

    # -- internals ---------------------------------------------------------------
    def _as_tensor(self, x):
        torch = self._torch
        if isinstance(x, torch.Tensor):
            t = x.detach()
        else:
            import numpy as np
            t = torch.from_numpy(np.ascontiguousarray(x))
        if t.is_complex():
            t = t.real
        return t.to(self._device, dtype=torch.float32)

    def _refine(self, warped_frame, mask, depth, displacement, modal_coordinates, near, far, inverse):
        import numpy as np
        torch = self._torch
        F = torch.nn.functional
        cfg = self.config

        frame = np.asarray(warped_frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an H x W x 3 frame, got shape {frame.shape}")
        H, W = frame.shape[:2]
        dev = self._device

        with torch.inference_mode():
            rgb = self._as_tensor(frame).permute(2, 0, 1).unsqueeze(0) / 255.0

            if displacement is not None:
                flow = self._as_tensor(displacement).reshape(1, 2, H, W)
            else:
                flow = torch.zeros(1, 2, H, W, device=dev)
            mask_t = self._as_tensor(mask).reshape(1, 1, H, W) if mask is not None else None
            depth_t = self._as_tensor(depth).reshape(1, 1, H, W) if depth is not None else None

            xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W)
            ys = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
            validity = compute_validity(
                flow[:, 0:1], flow[:, 1:2], xs, ys, H, W,
                mask=mask_t, depth=depth_t, near=near, far=far,
                use_depth=cfg.depth_culled_as_holes and not inverse,
            ).float()
            if cfg.outside_mask == "keep" and mask_t is not None:
                editable = (mask_t > 0).float()
            else:
                editable = torch.ones_like(validity)
            if depth_t is None:
                depth_t = torch.zeros_like(validity)
            flow_n = torch.clamp(flow / (FLOW_NORM * max(H, W)), -4.0, 4.0)

            x = torch.cat([rgb, validity, depth_t, flow_n], dim=1)

            # Resize to the inference size, then pad to the network multiple.
            if cfg.input_size is not None and tuple(cfg.input_size) != (H, W):
                x_in = F.interpolate(x, size=cfg.input_size, mode="bilinear", align_corners=False)
                e_in = F.interpolate(editable, size=cfg.input_size, mode="bilinear", align_corners=False)
            else:
                x_in, e_in = x, editable
            h, w = x_in.shape[-2:]
            m = cfg.size_multiple
            pad_h, pad_w = (-h) % m, (-w) % m
            if pad_h or pad_w:
                pad_mode = "reflect" if pad_h < h and pad_w < w else "replicate"
                x_in = F.pad(x_in, (0, pad_w, 0, pad_h), mode=pad_mode)
                e_in = F.pad(e_in, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

            modal = None
            if cfg.modal_dim > 0 and modal_coordinates is not None:
                mc = modal_coordinates
                if isinstance(mc, torch.Tensor):
                    mc = mc.detach().cpu().numpy()
                mc = np.asarray(mc).reshape(-1)
                feats = np.concatenate([mc.real, mc.imag]).astype(np.float32)
                if feats.size != cfg.modal_dim:
                    raise ValueError(f"modal coordinates have {feats.size} features, expected {cfg.modal_dim}")
                modal = torch.from_numpy(feats).to(dev).unsqueeze(0)

            if cfg.channels_last and dev.type == "cuda":
                x_in = x_in.contiguous(memory_format=torch.channels_last)
            out = self._model(
                x_in.to(self._dtype),
                e_in.to(self._dtype),
                None if modal is None else modal.to(self._dtype),
            ).float()[..., :h, :w]

            # Apply the correction at native resolution.
            correction = out - x_in[:, :3, :h, :w].float()
            if (h, w) != (H, W):
                correction = F.interpolate(correction, size=(H, W), mode="bilinear", align_corners=False)
                # Resampling can bleed across the mask border; re-impose it.
                correction = correction * editable
            refined = torch.clamp(rgb + correction, 0.0, 1.0)
            refined = (refined[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy()
        return refined


def export_onnx(
    config: GenerativeRefinementConfig | dict,
    output_path: str,
    height: int = 256,
    width: int = 256,
    weights_path: str | None = None,
    opset: int = 17,
) -> str:
    """
    Export :class:`RefinementNet` to ONNX (e.g. for TensorRT).

    Requires torch (and the ``onnx`` package for the exporter's checks).
    ``height``/``width`` must be multiples of ``config.size_multiple``.
    ``modal_dim > 0`` exports a third ``modal`` input.
    """
    import torch

    cfg = GenerativeRefinementConfig.from_dict(config)
    m = cfg.size_multiple
    if height % m or width % m:
        raise ValueError(f"height and width must be multiples of {m}")
    model = build_model(cfg)
    path = weights_path or cfg.weights_path
    if path:
        model.load_state_dict(_load_state_dict(Path(path)), strict=True)
    model.eval()
    x = torch.rand(1, IN_CHANNELS, height, width)
    editable = torch.ones(1, 1, height, width)
    args = (x, editable) if cfg.modal_dim == 0 else (x, editable, torch.zeros(1, cfg.modal_dim))
    names = ["x", "editable"] + (["modal"] if cfg.modal_dim else [])
    torch.onnx.export(
        model, args, output_path, opset_version=opset,
        input_names=names, output_names=["refined"],
    )
    return output_path
