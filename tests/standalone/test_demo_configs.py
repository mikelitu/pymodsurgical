import json
import unittest

from ._helpers import REPO_ROOT, SRC_DIR, get_init_params, load_module_from_path

run_demo = load_module_from_path("_run_demo_script", REPO_ROOT / "scripts" / "run_demo.py")
DEMO_PARAMS, DEMO_REQUIRED = get_init_params(
    SRC_DIR / "apps" / "interactive_demo" / "interactive_demo.py", "InteractiveDemo"
)
# Keys read by ModeShapeCalculator / VideoReader without a default.
MODE_SHAPE_REQUIRED = {"video_path", "video_type", "K", "start", "end", "filtering", "masking"}


class TestDemoConfigs(unittest.TestCase):

    def _check_demo_config(self, name, demo_config):
        keys = set(demo_config) | {"control_type"}
        self.assertLessEqual(keys, DEMO_PARAMS, f"{name}: unexpected keys {keys - DEMO_PARAMS}")
        self.assertLessEqual(DEMO_REQUIRED, keys, f"{name}: missing keys {DEMO_REQUIRED - keys}")

        ms = demo_config["mode_shape_config"]
        self.assertLessEqual(MODE_SHAPE_REQUIRED, set(ms), f"{name}: missing {MODE_SHAPE_REQUIRED - set(ms)}")
        for section in ("filtering", "masking"):
            self.assertIsInstance(ms[section], dict, f"{name}: '{section}' must be a dict")
            self.assertIn("enabled", ms[section])
        if ms["filtering"]["enabled"]:
            self.assertIn("size", ms["filtering"])
            self.assertIn("sigma", ms["filtering"])
        if ms["masking"]["enabled"]:
            self.assertIn("mask", ms["masking"])

    def test_all_demos_match_interactive_demo(self):
        with open(run_demo.DEFAULT_CONFIG) as f:
            names = list(json.load(f))
        self.assertTrue(names)
        for name in names:
            with self.subTest(demo=name):
                self._check_demo_config(name, run_demo.load_demo_config(run_demo.DEFAULT_CONFIG, name))

    def test_example_liver_demo_matches_interactive_demo(self):
        with open(REPO_ROOT / "examples" / "liver_demo.json") as f:
            self._check_demo_config("examples/liver_demo.json", json.load(f))

    def test_unknown_demo(self):
        with self.assertRaises(KeyError):
            run_demo.load_demo_config(run_demo.DEFAULT_CONFIG, "does-not-exist")

    def test_parser(self):
        args = run_demo.build_parser().parse_args([])
        self.assertEqual(args.name, "liver")
        self.assertEqual(args.control, "mouse")
        with self.assertRaises(SystemExit):
            run_demo.build_parser().parse_args(["--control", "keyboard"])


if __name__ == "__main__":
    unittest.main()
