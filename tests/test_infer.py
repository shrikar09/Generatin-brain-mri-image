import tempfile
import unittest
from pathlib import Path
import numpy as np
from infer import generate, sha256

class FixtureGenerator:
    input_shape = (None, 4)
    def __call__(self, noise, training=False):
        assert not training
        return np.tanh(noise).reshape(-1, 2, 2, 1)

class InferenceTests(unittest.TestCase):
    def test_seed_and_image_shape(self):
        a = generate(FixtureGenerator(), 3, 42, "tanh")
        b = generate(FixtureGenerator(), 3, 42, "tanh")
        self.assertEqual(a.shape, (3,2,2,1))
        self.assertEqual(a.dtype, np.uint8)
        np.testing.assert_array_equal(a, b)

    def test_invalid_output_range_fails(self):
        with self.assertRaisesRegex(ValueError, "range"):
            generate(FixtureGenerator(), 3, 42, "unit")

    def test_count_limit(self):
        with self.assertRaises(ValueError):
            generate(FixtureGenerator(), 33, 42, "tanh")

    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture"
            p.write_bytes(b"abc")
            self.assertEqual(sha256(p), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

if __name__ == "__main__":
    unittest.main()
