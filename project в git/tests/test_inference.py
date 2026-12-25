import unittest
from pathlib import Path

import numpy as np
import torch

from src.evaluate import balanced_class_ids
from src.export_onnx import load_config
from src.inference_onnx import build_feed
from src.sampling import _make_timesteps


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InferenceTests(unittest.TestCase):
    def test_e3_config_expected_conditional_settings(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "train_cifar10_exp3.yaml"))
        self.assertEqual(cfg["classes"], [3, 5, 7])
        self.assertEqual(int(cfg["num_classes"]), 3)
        self.assertEqual(float(cfg["guidance_eval"]), 3.0)
        self.assertEqual(int(cfg["timesteps"]), 1000)
        self.assertEqual(cfg["schedule"], "cosine")
        self.assertTrue(bool(cfg["attn_8x8"]))

    def test_ddim200_timestep_sequence(self):
        seq = _make_timesteps(200, 1000)
        self.assertEqual(len(seq), 200)
        self.assertEqual(seq[0], 999)
        self.assertEqual(seq[-1], 0)
        self.assertEqual(len(set(seq)), 200)
        self.assertTrue(all(a > b for a, b in zip(seq, seq[1:])))

    def test_build_feed_names_and_dtypes(self):
        x = torch.randn(2, 3, 32, 32)
        t = torch.tensor([10, 20], dtype=torch.long)
        y = torch.tensor([0, 3], dtype=torch.long)
        feed = build_feed(["x", "t", "y"], x, t, y)
        self.assertEqual(set(feed), {"x", "t", "y"})
        self.assertEqual(feed["x"].shape, (2, 3, 32, 32))
        self.assertEqual(feed["x"].dtype, np.float32)
        self.assertEqual(feed["t"].dtype, np.int64)
        self.assertEqual(feed["y"].tolist(), [0, 3])

    def test_build_feed_without_y_input(self):
        x = torch.randn(2, 3, 32, 32)
        t = torch.tensor([10, 20], dtype=torch.long)
        feed = build_feed(["x", "t"], x, t, None)
        self.assertEqual(set(feed), {"x", "t"})

    def test_balanced_class_ids_e3(self):
        ids = balanced_class_ids(300, 3)
        self.assertEqual(len(ids), 300)
        self.assertEqual(ids.count(0), 100)
        self.assertEqual(ids.count(1), 100)
        self.assertEqual(ids.count(2), 100)


if __name__ == "__main__":
    unittest.main()
