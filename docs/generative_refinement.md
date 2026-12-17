# Generative refinement of warped frames (proposal + implementation)

Status: **experimental, disabled by default, no trained weights yet.**
Research / simulation use only. This is not a clinical tool.

Code: `src/pymodal_surgical/modal_analysis/generative_refinement.py`
Tests: `tests/standalone/test_generative_refinement.py`
Benchmark: `scripts/benchmark_generative_refiner.py`

---

## 1. Problem: what pure warping gets wrong

`optical_flow.warp_flow` makes every synthetic frame by resampling the
reference frame with the modal deformation map. It runs bicubic `grid_sample`,
then multiplies by the culled depth map. This is fast and keeps the geometry
right, but it is not a renderer:

| Artifact | Cause in the current code |
|---|---|
| Black holes / disocclusions at borders and where tissue moves away | `padding_mode="zeros"`: samples outside the image return 0 |
| Smearing / stretched texture under large displacements | A single source pixel is spread over many target pixels; no detail is synthesised |
| Exposed regions have no plausible content | No inpainting: content hidden in the reference frame does not exist |
| Odd pixels outside the tissue mask | `grid * mask` sends masked pixels to the (0, 0) sample |
| Temporal flicker / swimming at the hole edges | Every frame is warped independently |

The goal is a stage that runs **after** `warp_flow`. It should inpaint holes and
soften stretching, **without repainting tissue that the warp already
reproduces correctly**, and it should fit a real-time budget (>= 25-30 FPS at
the repo's frame sizes, e.g. 288x360 for the Hamlyn-style videos and up to
512x512).

## 2. Alternatives considered

Cost figures for third-party models are approximate orders of magnitude,
taken from commonly reported values. They are not measured here.

| Family | Example | Approx. size / cost | Real time? | Hallucination control | Verdict |
|---|---|---|---|---|---|
| Multi-step diffusion | Latent diffusion inpainting (SD-class UNet) | ~0.9 B params, hundreds of GMACs **per step**, x20-50 steps, plus a VAE | No (seconds per frame on a modest GPU) | Weak: it resamples the whole latent; it needs extra machinery to keep valid pixels | Rejected: too slow, too free to invent anatomy |
| One-step consistency / distilled diffusion | LCM / SD-Turbo-style 1-4 step | Same backbone (~0.9 B) and VAE, 1-4 steps | Borderline only on high-end GPUs at low res | Weak, as above; temporal consistency is poor | Rejected for now; maybe as an *offline* teacher |
| Conditional GAN (paired) | pix2pix U-Net, SPADE | pix2pix ~54 M params / ~18 GMACs at 256²; SPADE ~90-100 M | pix2pix yes; SPADE marginal | Medium: a full-frame output can drift on valid tissue | Partly adopted: PatchGAN loss as an *optional* small term |
| Large-mask inpainting nets | LaMa (FFC) | ~27-50 M params | Possible at low res | Holes only; ignores flow/depth | Rejected: heavy, built for big static masks |
| **Lightweight residual neural renderer** | U-Net/ResNet, L1 + perceptual (+ small adversarial) | **~1.6 M params / ~4.1 GMACs at 256²** (our estimate) | **Yes**, one forward pass | **Strong**: residual output with a validity gate and a hard bound on valid pixels | **Chosen** |

Why not a "real" generative model? In this setting the warp already gives
~90%+ of the pixels with the correct anatomy. The missing part is small and
local: border holes, stretched patches. A small conditional renderer trained
adversarially/perceptually is a generative model of the residual. It is
enough for this job, it runs in one pass, and it can be architecturally
prevented from inventing content where it is not needed. Diffusion becomes
useful only if large unseen regions have to be synthesised. Even then it
would be better used offline, to make training targets (distillation), than
inside the real-time loop.

## 3. Chosen architecture: mask-gated residual U-Net

```
 inputs (N x 7 x H x W, H/W padded to multiple of 8)
   rgb (3)  = warped frame / 255
   validity = in-bounds sample & inside mask [& depth in range]
   depth    = normalised depth map
   flow (2) = displacement / (0.05 * max(H, W)), clipped to [-4, 4]
 optional: modal coords -> FiLM (gamma, beta) at the bottleneck

 stem  3x3  7 -> C        H      ──────────────────────────┐ skip
 down1 3x3/2 C -> 2C      H/2    ───────────────────┐ skip │
 down2 3x3/2 2C -> 4C     H/4    ────────────┐ skip │      │
 down3 3x3/2 4C -> 4C     H/8                │      │      │
 4 x ResBlock(4C)         H/8  (large receptive field for holes)
 [FiLM(modal)]                               │      │      │
 up3: 1x1 4C->4C @H/8, bilinear x2, + skip, 3x3 4C  │      │
 up2: 1x1 4C->2C @H/4, bilinear x2, + skip, 3x3 2C ─┘      │
 up1: 1x1 2C->C  @H/2, bilinear x2, + skip, 3x3 C ─────────┘
 head 3x3 C -> 4  (delta RGB, gate logit), zero-initialised

 hole = 1 - validity
 w    = editable * (hole + (1 - hole) * sigmoid(gate) * valid_strength)
 out  = clamp(rgb + w * tanh(delta), 0, 1)
```

Key properties:

* **Residual and gated.** On valid pixels the change is bounded *by
  construction*: `|out - rgb| <= valid_strength` (default 0.15, i.e. ~38
  grey levels). The cap also limits the anti-stretching correction, which is
  deliberate. Only hole pixels can be fully synthesised. `editable` is 0
  outside the tissue mask when `outside_mask="keep"` (the default), so the
  background is never touched.
* **Zero-initialised head.** An untrained network is exactly the identity, so
  random-weight benchmarking cannot corrupt output. Fine-tuning also starts
  from "do nothing".
* **Deployment-friendly ops only.** Plain conv, LeakyReLU, bilinear upsample,
  add, sigmoid/tanh. No normalisation layers, attention or custom ops, so it
  exports cleanly to ONNX/TensorRT and is safe in FP16.
* **Cheap decoder.** A 1x1 projection at low resolution, then upsampling, then
  *additive* skips (no concat). This keeps the full-resolution convs at C->C.
* **SPADE-lite option (not implemented).** If plain concatenation proves too
  weak, re-inject the downsampled `validity/depth` at each decoder level as a
  per-pixel affine modulation. That costs < 5% extra MACs.

## 4. Real-time budget (estimates)

These are analytical counts from `estimate_complexity()` (convolutions only;
elementwise ops ignored). Both default figures are pinned in the tests.
**They are not measured FPS.**

| Config | Params | 256x256 | 288x360 | 512x512 | 480x640 |
|---|---|---|---|---|---|
| default (C=32, 4 res blocks) | **1.64 M** | **4.07 GMACs** | ~6.4 GMACs | **16.3 GMACs** | ~19.1 GMACs |
| lite (C=24, 2 res blocks) | ~0.59 M | ~2.0 GMACs | ~3.1 GMACs | ~7.9 GMACs | ~9.3 GMACs |

Back-of-envelope only: 16.3 GMACs is about 33 GFLOP per 512² frame. Suppose
a modest GPU (RTX 3060-class) sustains a pessimistic 3-8 TFLOPS on
batch-1 FP16 convolutions. That gives roughly 4-11 ms for the network,
inside a 33 ms (30 FPS) frame budget that also has to cover the solver, the
warp, host<->device copies and display. At 256² it is about 4x cheaper.
These figures **must be confirmed** by the benchmark in section 8.

Why it can be fast:

* **One forward pass.** There is no iterative sampling (diffusion) and no
  per-frame optimisation.
* **FP16** (`precision: "fp16"`, used automatically on CUDA) and
  `channels_last`.
* `compile: true` uses `torch.compile` (best effort, falls back to eager).
* **ONNX -> TensorRT:** `export_onnx(config, "refiner.onnx", H, W)` exports
  the bare network. Build an FP16 engine with
  `trtexec --onnx=refiner.onnx --fp16`. A TensorRT runtime path in the
  refiner is a follow-up and is not implemented.
* `input_size: [H, W]` runs the net at a lower resolution. Only the
  *correction* is upsampled and added to the native-resolution warp, so
  valid detail is kept.

## 5. Integration and fallback semantics

Config (top-level block, next to `mode_shape_calculator` / `video_generator`;
see `examples/liver_video_generator.json`):

```json
"generative_refinement": {
    "enabled": false,
    "weights_path": "data/weights/generative_refiner.pt",
    "device": "auto",
    "precision": "fp16",
    "base_channels": 32,
    "channel_multipliers": [1, 2, 4, 4],
    "num_res_blocks": 4,
    "modal_dim": 0,
    "input_size": null,
    "valid_strength": 0.15,
    "outside_mask": "keep",
    "depth_culled_as_holes": false
}
```

Other keys are `allow_random_init` (benchmark only), `compile` and
`channels_last`. Unknown keys or invalid values raise `ValueError` when
`VideoGenerator` is constructed, so typos fail fast before any frame is
computed.

`VideoGenerator.generate_video()` does: `warp_flow` -> `refiner.refine(frame,
mask, depth, displacement, modal_coordinates)` -> crop -> writer.

* **Disabled or block absent** (all existing configs): `refine` returns the
  *same* array object, so behaviour is bit-identical to before. torch is
  never touched.
* **Enabled but unavailable** (torch missing, weights file missing,
  state-dict mismatch, CUDA unavailable for `device: "cuda"`): one warning is
  logged at construction and the stage stays inactive (pass-through).
* **Runtime failure** (shape mismatch, OOM, wrong `modal_dim`...): one warning
  is logged and that frame is returned unrefined. The pipeline never crashes
  because of this stage.
* `modal_dim` counts real features: modal coordinates are flattened as
  `[real, imag]`. In `VideoGenerator` the coordinate is `K x 2` complex, so
  `modal_dim = 4K` (64 for K=16). Use 0 to disable FiLM.
* Weights: a `.pt/.pth` state dict, loaded with `torch.load(weights_only=True)`
  (raw or `{"state_dict": ...}`; `_orig_mod.`/`module.` prefixes are
  stripped), or a `.safetensors` file.

**InteractiveDemo (next step, not done).** The same two-line change applies
at the two `warp_flow` calls in `_update_render`. It is deferred because
`InteractiveDemo.__init__` kwargs are validated against `config/demos.json`
by the tests, and the extra GPU work should be benchmarked inside the pygame
loop first. Suggested shape: an optional
`generative_refinement: dict | None = None` kwarg ->
`self.refiner = GenerativeRefiner(generative_refinement)` -> `deformed_frame =
self.refiner.refine(deformed_frame, mask=self.mask, depth=self.depth_map,
displacement=deformation_map, near=self.near, far=self.far,
inverse=self.inverse)`.

## 6. Training recipe (self-supervised, no labels)

The repo already produces aligned (input, target) pairs:

1. For a video, take a reference frame `I_0` and run RAFT
   (`optical_flow.estimate_flow`) to every frame `I_t`, as `ModeShapeCalculator`
   does. Optionally project the flow onto the K modal bases
   (`calculate_deformation_map_from_modal_coordinate`) so inputs carry the
   *modal* approximation error the model sees at inference.
2. **Input**: `warp_flow(I_0, flow_t, depth, mask)`, exactly as in
   `VideoGenerator`, plus validity/depth/flow, built the same way as
   `GenerativeRefiner._refine`.
3. **Target**: the real frame `I_t`, **with the same depth shading applied**
   (`warp_flow` multiplies by the culled depth map). Otherwise the network
   learns to undo the shading (see open questions).
4. Extra holes: add random border shifts and random displacement scaling
   (x0.5-x3) so disocclusions are larger than in the data.

Losses (`V` = validity, `H = 1 - V`, `E` = editable):

```
L = λ_v  · Charbonnier(out, tgt) ⊙ V ⊙ E     (λ_v = 1)
  + λ_h  · Charbonnier(out, tgt) ⊙ H ⊙ E     (λ_h = 5; holes matter most)
  + λ_p  · LPIPS/VGG(out, tgt)                (λ_p = 0.1)
  + λ_adv· PatchGAN hinge loss, hole-weighted (λ_adv = 0.01, start after ~20% of training)
  + λ_t  · || out_t - warp(out_{t-1}, flow_{t-1→t}) ||_1 ⊙ occlusion-mask   (λ_t = 0.5)
  + λ_g  · mean(sigmoid(gate) ⊙ V)            (small; keeps valid pixels untouched)
```

Data: start with the two example sequences plus Hamlyn in-vivo sequences
(liver, heart, abdominal wall). Hold out **whole sequences** for validation;
never hold out frames from a sequence used in training. Augment with
brightness/contrast/gamma, specular-highlight-preserving colour jitter, flips,
random crops at 256² (train) and full frames (eval). Train with AdamW (lr
2e-4, cosine decay), batch 16, ~100-200k iterations, mixed precision. Save
`model.state_dict()` (not the compiled wrapper).

Pseudocode:

```python
cfg = GenerativeRefinementConfig(enabled=True)
net = build_model(cfg).cuda()
for I0, It, flow, depth, mask in loader:            # pairs as above
    warped = warp_flow_batch(I0, flow, depth, mask)  # same maths as warp_flow
    V = compute_validity(flow[:, :1], flow[:, 1:], xs, ys, H, W, mask=mask)
    x = cat([warped, V, depth, flow / (FLOW_NORM * max(H, W))], 1)
    out = net(x, editable=mask)
    loss = losses(out, shade(It, depth), V, mask, prev_out, flow_prev)
    loss.backward(); opt.step(); opt.zero_grad()
```

Validation metrics on held-out sequences:

* PSNR / SSIM / LPIPS on the full frame, on **hole pixels only** and on
  **valid pixels only**. The valid-only figures should be ~equal to the
  warp-only baseline; a drop means the model is editing valid tissue.
* Temporal warping error (flow-compensated frame difference) vs. warp-only.
* Always compare against two baselines: warp-only, and classical inpainting
  (`cv2.inpaint` Telea) of the holes.
* Qualitative review by a domain expert (see risks).

## 7. Risks

* **Hallucination in surgical imagery.** Synthesised texture can look
  plausible and still be anatomically wrong (vessels, margins). This is
  mitigated, not eliminated, by the residual gating, the valid-pixel bound and
  hole-only synthesis. Outputs must be labelled as synthetic.
* **Distribution shift** across organs, lighting, smoke, blood, instruments
  and cameras. A model trained on liver may fail on heart. Validate per
  domain.
* **Instruments.** The modal model assumes deformable tissue. Tools moving
  through the frame are not modelled and may be smeared.
* **Validity of the method.** Any use beyond research/simulation (training
  simulators, data augmentation) needs proper validation. **No
  clinical-adjacent use without it.**
* Performance numbers here are estimates. Measure on the target hardware.

## 8. Benchmark plan (measuring FPS honestly)

* `python scripts/benchmark_generative_refiner.py --size 288 360 --size 512 512`
  prints the estimates only (no torch needed).
* Add `--measure --precision fp16 [--compile]` to time the **bare network**
  with random weights (nothing downloaded): 20 warm-up iterations, 200 timed
  iterations, `cuda.synchronize()` around each, median and p95 reported.
* Also report **end-to-end** latency of `refiner.refine()`, including
  numpy<->torch copies, validity computation and uint8 conversion. Measure the
  same for the whole `generate_video` / interactive frame loop with the stage
  on and off.
* Always quote GPU model, driver/CUDA/torch versions, precision, resolution,
  batch size 1, eager vs compile vs TensorRT.

## 9. Open questions for Mikel

1. Which resolution and GPU should real time be measured on (288x360
   Hamlyn? 512²? stereo = 2 frames per step)?
2. Is the depth shading in `warp_flow` (`culled_depth_map * warped_img`)
   intended as a visual effect? Should the training target be shaded the same
   way, or should the refiner see the unshaded warp?
3. Are depth-culled pixels meant to stay black (current default,
   `depth_culled_as_holes: false`) or be inpainted?
4. Should pixels outside the tissue mask be left as `warp_flow` produces them
   (`outside_mask: "keep"`), or should the refiner also clean them?
5. Which sequences and organs can be used for training, and which must be
   held out for evaluation?
6. Is the InteractiveDemo integration (section 5) wanted now, and should
   stereo (left/right) consistency be a requirement?
