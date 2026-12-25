import os
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

# Configure paths before importing app (module loads model at startup).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ONNX_MODEL_PATH", str(PROJECT_ROOT / "models" / "unet_exp3.onnx"))
os.environ.setdefault("MODEL_CONFIG_PATH", str(PROJECT_ROOT / "configs" / "train_cifar10_exp3.yaml"))

from src.api import app  # noqa: E402


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("status", data)
        self.assertIn("model_loaded", data)

    def test_model_info(self):
        r = self.client.get("/model-info")
        if r.status_code == 503:
            self.skipTest("Model not loaded in test environment")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("inputs", data)
        self.assertIn("outputs", data)
        self.assertIn("model_version", data)

    def test_generate_validation_error(self):
        # invalid sampler/steps combination parameters
        r = self.client.post("/generate", json={"sampler": "ddim", "steps": 0, "n_images": 1})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/generate", json={"sampler": "ddim", "eta": 1.5, "n_images": 1})
        self.assertEqual(r.status_code, 422)

    def test_generate_smoke_if_model_exists(self):
        health = self.client.get("/health").json()
        if not health.get("model_loaded"):
            self.skipTest("ONNX model/config not available for smoke generation test")
        r = self.client.post(
            "/generate",
            json={
                "sampler": "ddim",
                "steps": 2,
                "n_images": 1,
                "seed": 123,
                "class_label": "cat",
                "guidance": 1.0,
                "eta": 0.5,
            },
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("image_grid_png_base64", data)
        self.assertTrue(len(data["image_grid_png_base64"]) > 100)
        self.assertIn("inference_time_ms", data)
        self.assertEqual(data["sampler"], "ddim")
        self.assertEqual(data["steps"], 2)
        self.assertEqual(data["eta"], 0.5)

    def test_compare_smoke_if_model_exists(self):
        health = self.client.get("/health").json()
        if not health.get("model_loaded"):
            self.skipTest("ONNX model/config not available for smoke generation test")
        r = self.client.post(
            "/compare",
            json={
                "left_sampler": "ddim",
                "left_steps": 2,
                "right_sampler": "ddim",
                "right_steps": 3,
                "n_images": 1,
                "seed": 123,
                "class_label": "cat",
                "guidance": 1.0,
                "eta": 0.5,
            },
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["left"]["steps"], 2)
        self.assertEqual(data["right"]["steps"], 3)
        self.assertEqual(data["left"]["eta"], 0.5)
        self.assertEqual(data["right"]["eta"], 0.5)


if __name__ == "__main__":
    unittest.main()
