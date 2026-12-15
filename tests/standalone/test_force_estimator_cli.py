import json
import tempfile
import unittest
from pathlib import Path

from ._helpers import REPO_ROOT, SRC_DIR, get_init_params, load_module_from_path, parse_file

FORCE_DIR = SRC_DIR / "apps" / "force_estimator"
cli = load_module_from_path("_force_estimator_cli", FORCE_DIR / "__main__.py")
EXAMPLE_CONFIG = REPO_ROOT / "examples" / "heart_beating_force.json"


class TestForceEstimatorCLI(unittest.TestCase):

    def test_parser_defaults(self):
        args = cli.build_parser().parse_args(["--config", "cfg.json"])
        self.assertEqual(args.config, "cfg.json")
        self.assertIsNone(args.start)
        self.assertIsNone(args.end)
        self.assertFalse(args.plot)
        self.assertEqual(args.output_dir, "results/forces")

    def test_parser_requires_config(self):
        with self.assertRaises(SystemExit):
            cli.build_parser().parse_args([])

    def test_main_does_not_use_undefined_args(self):
        """Every args.<name> used in __main__.py must be defined by the parser."""
        parser = cli.build_parser()
        defined = {action.dest for action in parser._actions}
        used = set()
        import ast
        for node in ast.walk(parse_file(FORCE_DIR / "__main__.py")):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "args":
                used.add(node.attr)
        self.assertTrue(used, "expected args.<name> usages")
        self.assertLessEqual(used, defined)

    def test_config_sections_match_force_estimator_signature(self):
        params, required = get_init_params(FORCE_DIR / "force_estimator.py", "ForceEstimator")
        self.assertEqual(set(cli.REQUIRED_SECTIONS), params)
        self.assertEqual(set(cli.REQUIRED_SECTIONS), required)

    def test_example_config_is_valid(self):
        config = cli.open_config(EXAMPLE_CONFIG)
        self.assertEqual(cli.validate_config(config), "simple")
        self.assertEqual(
            config["mode_shape_config"]["video_type"],
            config["force_estimation_config"]["video_type"],
            "same video file should have the same video_type",
        )

    def test_validate_config_errors(self):
        good = {"mode_shape_config": {}, "force_estimation_config": {"mode": "simple"}}
        self.assertEqual(cli.validate_config(good), "simple")

        with self.assertRaises(KeyError):
            cli.validate_config({"mode_shapes_config": {}, "force_estimation_config": {}})
        with self.assertRaises(ValueError):
            cli.validate_config({"mode_shape_config": {}, "force_estimation_config": {"mode": "other"}})
        with self.assertRaises(ValueError):
            cli.validate_config({"mode_shape_config": {}, "force_estimation_config": {"mode": "simple", "save_force": "results/"}})
        self.assertEqual(
            cli.validate_config({"mode_shape_config": {}, "force_estimation_config": {"mode": "texture", "save_force": "results/"}}),
            "texture",
        )

    def test_open_config_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                cli.open_config(Path(tmp) / "missing.json")
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps({"a": 1}))
            self.assertEqual(cli.open_config(str(path)), {"a": 1})

    def test_resolve_frame_range(self):
        self.assertEqual(cli.resolve_frame_range(0, 0, 100), (0, 100))
        self.assertEqual(cli.resolve_frame_range(10, 50, 100), (10, 50))
        self.assertEqual(cli.resolve_frame_range(0, 500, 100), (0, 100))
        with self.assertRaises(ValueError):
            cli.resolve_frame_range(99, 0, 100)
        with self.assertRaises(ValueError):
            cli.resolve_frame_range(-1, 0, 100)


if __name__ == "__main__":
    unittest.main()
