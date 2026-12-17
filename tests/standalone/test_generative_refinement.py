import ast
import importlib.util
import json
import logging
import unittest

from ._helpers import REPO_ROOT, SRC_DIR, load_module_from_path, parse_file

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

MODULE_PATH = SRC_DIR / "modal_analysis" / "generative_refinement.py"
gr = load_module_from_path("_generative_refinement", MODULE_PATH)
LOGGER = "_generative_refinement"


class TestConfig(unittest.TestCase):

    def test_defaults(self):
        cfg = gr.GenerativeRefinementConfig()
        self.assertFalse(cfg.enabled)
        self.assertIsNone(cfg.weights_path)
        self.assertEqual(cfg.precision, "fp16")
        self.assertEqual(cfg.base_channels, 32)
        self.assertEqual(cfg.channel_multipliers, (1, 2, 4, 4))
        self.assertEqual(cfg.size_multiple, 8)
        self.assertEqual(cfg.outside_mask, "keep")
        self.assertFalse(cfg.allow_random_init)

    def test_from_dict(self):
        self.assertFalse(gr.GenerativeRefinementConfig.from_dict(None).enabled)
        cfg = gr.GenerativeRefinementConfig.from_dict(
            {"enabled": True, "channel_multipliers": [1, 2], "input_size": [128, 160]}
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.channel_multipliers, (1, 2))
        self.assertEqual(cfg.input_size, (128, 160))
        self.assertEqual(gr.GenerativeRefinementConfig.from_dict(cfg.to_dict()), cfg)
        json.dumps(cfg.to_dict())

    def test_invalid_values(self):
        bad = [
            {"enabled": "yes"},
            {"unknown_key": 1},
            {"precision": "int8"},
            {"device": "tpu"},
            {"base_channels": 0},
            {"base_channels": True},
            {"channel_multipliers": []},
            {"num_res_blocks": -1},
            {"modal_dim": -2},
            {"input_size": [256]},
            {"valid_strength": 1.5},
            {"outside_mask": "blur"},
            {"compile": 1},
        ]
        for config in bad:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    gr.GenerativeRefinementConfig.from_dict(config)
        with self.assertRaises(ValueError):
            gr.GenerativeRefinementConfig.from_dict([1, 2])


class TestFallback(unittest.TestCase):

    def test_disabled_returns_input_unchanged(self):
        frame = object()
        refiner = gr.GenerativeRefiner()
        self.assertFalse(refiner.active)
        self.assertIs(refiner.refine(frame, mask=None, depth=None, displacement=None), frame)
        self.assertIs(refiner(frame), frame)

    def test_missing_weights_falls_back(self):
        with self.assertLogs(LOGGER, level="WARNING") as logs:
            refiner = gr.GenerativeRefiner(
                {"enabled": True, "weights_path": str(REPO_ROOT / "does" / "not" / "exist.pt")}
            )
        self.assertEqual(len(logs.output), 1)
        self.assertFalse(refiner.active)
        frame = object()
        self.assertIs(refiner.refine(frame), frame)

    def test_runtime_error_falls_back_and_warns_once(self):
        refiner = gr.GenerativeRefiner()

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        refiner.config.enabled = True
        refiner._model = object()
        refiner._refine = boom
        self.assertTrue(refiner.active)
        frame = object()
        with self.assertLogs(LOGGER, level="WARNING") as logs:
            self.assertIs(refiner.refine(frame), frame)
            self.assertIs(refiner.refine(frame), frame)
        self.assertEqual(len(logs.output), 1)

    def test_module_has_no_top_level_heavy_imports(self):
        heavy = {"torch", "numpy", "torchvision", "cv2"}
        for node in parse_file(MODULE_PATH).body:
            if isinstance(node, ast.Import):
                names = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            self.assertFalse(names & heavy, f"top-level import of {names & heavy}")


class TestComplexityEstimate(unittest.TestCase):

    def test_tiny_network_exact(self):
        est = gr.estimate_complexity(4, 4, base_channels=1, channel_multipliers=(1,), num_res_blocks=0)
        # stem: 3x3x7x1 (+1 bias), head: 3x3x1x4 (+4 bias)
        self.assertEqual(est["params"], 64 + 40)
        self.assertEqual(est["macs"], (63 + 36) * 16)

    def test_documented_default_numbers(self):
        # Figures quoted in docs/generative_refinement.md.
        est = gr.estimate_complexity(256, 256)
        self.assertEqual(est["params"], 1_644_420)
        self.assertEqual(est["macs"], 4_066_377_728)
        self.assertEqual(gr.estimate_complexity(512, 512)["macs"], 4 * 4_066_377_728)

    def test_defaults_are_real_time_sized(self):
        est = gr.estimate_complexity(256, 256)
        self.assertTrue(1e6 < est["params"] < 3e6, est["params"])
        self.assertTrue(2.0 < est["gmacs"] < 8.0, est["gmacs"])
        self.assertAlmostEqual(est["gflops"], 2 * est["gmacs"])

    def test_monotonic(self):
        base = gr.estimate_complexity(256, 256)
        wider = gr.estimate_complexity(256, 256, base_channels=48)
        bigger = gr.estimate_complexity(512, 512)
        deeper = gr.estimate_complexity(256, 256, num_res_blocks=6)
        self.assertGreater(wider["params"], base["params"])
        self.assertGreater(wider["macs"], base["macs"])
        self.assertEqual(bigger["params"], base["params"])
        self.assertEqual(bigger["macs"], 4 * base["macs"])
        self.assertGreater(deeper["macs"], base["macs"])
        film = gr.estimate_complexity(256, 256, modal_dim=64)
        self.assertGreater(film["params"], base["params"])

    def test_padding(self):
        self.assertEqual(gr.estimate_complexity(250, 333)["padded_size"], (256, 336))
        with self.assertRaises(ValueError):
            gr.estimate_complexity(0, 10)


@unittest.skipUnless(HAS_NUMPY, "numpy is required")
class TestValidity(unittest.TestCase):

    def test_out_of_bounds_and_mask(self):
        import numpy as np
        H, W = 4, 5
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        fx = np.full((H, W), -1.5, dtype=np.float32)
        fy = np.zeros((H, W), dtype=np.float32)
        valid = gr.compute_validity(fx, fy, xs, ys, H, W)
        self.assertFalse(valid[:, :2].any())
        self.assertTrue(valid[:, 2:].all())

        mask = np.ones((H, W))
        mask[0, :] = 0
        depth = np.full((H, W), 0.5)
        depth[-1, -1] = 0.99
        valid = gr.compute_validity(fy, fy, xs, ys, H, W, mask=mask, depth=depth, use_depth=True)
        self.assertFalse(valid[0].any())
        self.assertFalse(valid[-1, -1])
        self.assertEqual(int(valid.sum()), (H - 1) * W - 1)


class TestIntegration(unittest.TestCase):

    def test_example_config_block_disabled(self):
        with open(REPO_ROOT / "examples" / "liver_video_generator.json") as f:
            config = json.load(f)
        self.assertIn("mode_shape_calculator", config)
        self.assertIn("video_generator", config)
        block = config["generative_refinement"]
        self.assertIs(block["enabled"], False)
        self.assertFalse(gr.GenerativeRefinementConfig.from_dict(block).enabled)

    def test_configs_without_block_stay_disabled(self):
        with open(REPO_ROOT / "examples" / "heart_beating_generator.json") as f:
            config = json.load(f)
        self.assertFalse(gr.GenerativeRefiner(config.get("generative_refinement")).active)

    def test_video_generator_refines_between_warp_and_crop(self):
        path = SRC_DIR / "apps" / "video_generator" / "video_generator.py"
        source = path.read_text()
        self.assertIn('GenerativeRefiner(config.get("generative_refinement"))', source)
        warp = source.index("optical_flow.warp_flow(")
        refine = source.index("self.refiner.refine(")
        crop = source.index("frame = self._crop_display(")
        self.assertLess(warp, refine)
        self.assertLess(refine, crop)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch and numpy are required")
class TestTorchModel(unittest.TestCase):

    def test_param_count_matches_estimate(self):
        for kwargs in ({}, {"base_channels": 16, "num_res_blocks": 2}, {"modal_dim": 8}):
            with self.subTest(**kwargs):
                cfg = gr.GenerativeRefinementConfig(**kwargs)
                model = gr.build_model(cfg)
                n = sum(p.numel() for p in model.parameters())
                self.assertEqual(n, gr.estimate_complexity(64, 64, **kwargs)["params"])

    def test_identity_at_init_and_valid_bound(self):
        import torch
        cfg = gr.GenerativeRefinementConfig(base_channels=8, num_res_blocks=1, valid_strength=0.1)
        model = gr.build_model(cfg).eval()
        x = torch.rand(1, gr.IN_CHANNELS, 32, 40)
        x[:, 3:4] = (torch.rand(1, 1, 32, 40) > 0.3).float()
        editable = torch.ones(1, 1, 32, 40)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x, editable), x[:, :3]))
            torch.nn.init.normal_(model.head.weight, std=10.0)
            out = model(x, editable)
            valid = x[:, 3:4].bool().expand_as(out)
            self.assertLessEqual((out - x[:, :3]).abs()[valid].max().item(), 0.1 + 1e-6)
            self.assertTrue(torch.equal(model(x, torch.zeros_like(editable)), x[:, :3]))

    def test_refiner_random_init_end_to_end(self):
        import numpy as np
        refiner = gr.GenerativeRefiner(
            {"enabled": True, "allow_random_init": True, "device": "cpu",
             "base_channels": 8, "num_res_blocks": 1}
        )
        self.assertTrue(refiner.active)
        frame = (np.random.rand(30, 45, 3) * 255).astype(np.uint8)
        flow = np.random.randn(2, 30, 45).astype(np.float32) * 3
        mask = np.ones((30, 45), dtype=np.float32)
        out = refiner.refine(frame, mask=mask, depth=np.random.rand(30, 45), displacement=flow)
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, frame)  # zero-initialised head
        # Bad shapes must fall back, not raise.
        self.assertIs(refiner.refine(frame, displacement=np.zeros((2, 5, 5))), frame)

    def test_refiner_input_size(self):
        import numpy as np
        refiner = gr.GenerativeRefiner(
            {"enabled": True, "allow_random_init": True, "device": "cpu",
             "base_channels": 8, "num_res_blocks": 1, "input_size": [16, 24]}
        )
        frame = (np.random.rand(30, 45, 3) * 255).astype(np.uint8)
        np.testing.assert_array_equal(refiner.refine(frame), frame)


if __name__ == "__main__":
    unittest.main()
