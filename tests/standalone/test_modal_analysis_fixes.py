import ast
import importlib.util
import unittest

from ._helpers import SRC_DIR, extract_function, get_init_params, parse_file

MODAL_DIR = SRC_DIR / "modal_analysis"
FUNCTIONS_FILE = MODAL_DIR / "functions.py"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MPL = importlib.util.find_spec("matplotlib") is not None


class TestBatchRanges(unittest.TestCase):
    """functions.calculate_mode_shapes must not drop the last partial batch."""

    def setUp(self):
        self.batch_ranges = extract_function(FUNCTIONS_FILE, "_batch_ranges")

    def test_covers_all_flows(self):
        for total in (1, 5, 49, 50, 51, 99, 100, 101, 299):
            for batch_size in (1, 2, 7, 50, 100, 500):
                with self.subTest(total=total, batch_size=batch_size):
                    ranges = self.batch_ranges(total, batch_size)
                    covered = [i for start, end in ranges for i in range(start, end)]
                    self.assertEqual(covered, list(range(total)))
                    self.assertTrue(all(0 < end - start <= batch_size for start, end in ranges))

    def test_last_partial_batch(self):
        # 300 frames -> 299 flows, batch 100 -> the last batch has 99 flows.
        self.assertEqual(self.batch_ranges(299, 100), [(0, 100), (100, 200), (200, 299)])

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            self.batch_ranges(10, 0)


class TestVideoWriterCalls(unittest.TestCase):

    def test_video_writer_calls_match_signature(self):
        params, _ = get_init_params(SRC_DIR / "video_processing" / "writer.py", "VideoWriter")
        self.assertEqual(params, {"video_config"})
        calls = []
        for path in SRC_DIR.rglob("*.py"):
            for node in ast.walk(parse_file(path)):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "VideoWriter"
                ):
                    calls.append((path, node))
        self.assertTrue(calls)
        for path, call in calls:
            with self.subTest(file=str(path.relative_to(SRC_DIR)), line=call.lineno):
                self.assertEqual(len(call.args) + len(call.keywords), 1)
                if call.args and isinstance(call.args[0], ast.Dict):
                    keys = {k.value for k in call.args[0].keys if isinstance(k, ast.Constant)}
                    self.assertLessEqual({"video_path", "video_type", "fps"}, keys)


@unittest.skipUnless(HAS_TORCH and HAS_MPL, "torch and matplotlib are required")
class TestForcePixel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from ._helpers import load_submodule_isolated
        import torch
        cls.torch = torch
        cls.force = load_submodule_isolated(MODAL_DIR, "_isolated_modal_analysis", "force")

    def test_pixel_to_ranges(self):
        f = self.force._pixel_to_ranges
        self.assertEqual(f((3, 5)), ((3, 4), (5, 6)))
        self.assertEqual(f(((1, 4), (2, 6))), ((1, 4), (2, 6)))
        # Lists, e.g. "pixels" loaded from a JSON config.
        self.assertEqual(f([[1, 4], [2, 6]]), ((1, 4), (2, 6)))
        with self.assertRaises(ValueError):
            f(((1, 4), 2))
        with self.assertRaises(ValueError):
            f((1, 2, 3))

    def _inputs(self, K=4, H=8, W=8):
        torch = self.torch
        torch.manual_seed(0)
        mode_shape = torch.randn(K, 2, H, W, dtype=torch.cfloat)
        displacement = torch.randn(2, H, W)
        modal_coordinate = torch.zeros(K, 2)
        frequencies = torch.rand(K) + 0.1
        return mode_shape, displacement, modal_coordinate, frequencies

    def test_single_pixel_int_tuple(self):
        args = self._inputs()
        simple = self.force.calculate_force_from_displacement_map(*args, (3, 5), simplify_force=True)
        self.assertEqual(tuple(simple.shape), (2,))
        self.assertTrue(self.torch.isfinite(simple).all())

        # The sign of each component must follow the displacement at that pixel.
        displacement = args[1]
        expected_sign = self.torch.sign(displacement[:, 3, 5])
        self.assertTrue(self.torch.equal(self.torch.sign(simple), expected_sign))

        texture = self.force.calculate_force_from_displacement_map(*args, (3, 5), simplify_force=False)
        self.assertEqual(tuple(texture.shape), (2, 1, 1))

    def test_region_tuple_and_list(self):
        args = self._inputs()
        region = ((1, 5), (2, 6))
        from_tuple = self.force.calculate_force_from_displacement_map(*args, region, simplify_force=True)
        from_list = self.force.calculate_force_from_displacement_map(*args, [[1, 5], [2, 6]], simplify_force=True)
        self.assertEqual(tuple(from_tuple.shape), (2,))
        self.assertTrue(self.torch.allclose(from_tuple, from_list))

        texture = self.force.calculate_force_from_displacement_map(*args, region, simplify_force=False)
        self.assertEqual(tuple(texture.shape), (2, 4, 4))


if __name__ == "__main__":
    unittest.main()
