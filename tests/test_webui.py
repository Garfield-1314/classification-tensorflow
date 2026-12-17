"""Web UI API tests (require Flask + TensorFlow)."""

import importlib.util
import shutil
import struct
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("webui_app", str(ROOT / "web" / "app.py"))
webapp = importlib.util.module_from_spec(_spec)
sys.modules["webui_app"] = webapp
_spec.loader.exec_module(webapp)


def _write_png(path, width, height, rgb):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _make_dataset(root, png_size=64):
    colors = {"alpha": (220, 40, 40), "beta": (40, 80, 220)}
    for split in ("train", "val", "test"):
        for cls, color in colors.items():
            class_dir = root / split / cls
            class_dir.mkdir(parents=True, exist_ok=True)
            count = 4 if split == "train" else 2
            for i in range(count):
                _write_png(class_dir / f"{cls}_{i}.png", png_size, png_size, color)


class WebUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmp.name)
        cls.dataset_dir = cls.tmp_root / "dataset"
        _make_dataset(cls.dataset_dir)
        cls.client = webapp.APP.test_client()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        webapp.STATE = webapp._initial_state()
        webapp.RUNTIME.update(
            model=None,
            validation_raw=None,
            class_names=[],
            working_dir="",
            export_dir=None,
            preview_paths=[],
            params={},
        )

    def test_01_state_and_index(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("图像分类训练台", response.get_data(as_text=True))
        state = self.client.get("/api/state").get_json()
        for key in ("device", "defaults", "training", "export", "test"):
            self.assertIn(key, state)
        self.assertEqual(state["training"]["status"], "准备就绪")

    def test_02_dataset_inspect_and_preview(self):
        response = self.client.post("/api/dataset/inspect", json={"path": str(self.dataset_dir)})
        self.assertEqual(response.status_code, 200)
        info = response.get_json()
        self.assertEqual(info["level"], "ok")
        self.assertEqual(info["mode"], "existing")
        self.assertEqual(info["categories"], ["alpha", "beta"])
        self.assertEqual(info["train_count"], 8)
        self.assertEqual(info["val_count"], 4)
        self.assertEqual(info["test_count"], 4)
        self.assertGreater(info["preview_count"], 0)
        image = self.client.get("/api/dataset/image/0")
        self.assertEqual(image.status_code, 200)
        self.assertGreater(len(image.data), 0)

    def test_03_fs_list_dirs_and_files(self):
        model_dir = self.tmp_root / "models"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "fake.tflite").write_bytes(b"fake")
        (model_dir / "ignore.png").write_bytes(b"x")

        response = self.client.get("/api/fs/list", query_string={"mode": "dirs", "path": str(self.tmp_root)})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        names = [entry["name"] for entry in data["entries"]]
        self.assertIn("dataset", names)
        self.assertIn("models", names)
        self.assertTrue(all(entry["type"] == "dir" for entry in data["entries"]))
        self.assertIn("parent", data)
        self.assertIsInstance(data["shortcuts"], list)

        response = self.client.get("/api/fs/list", query_string={"mode": "files", "path": str(model_dir)})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        names = [entry["name"] for entry in data["entries"]]
        self.assertIn("fake.tflite", names)
        self.assertNotIn("ignore.png", names)

    def test_04_train_validation(self):
        response = self.client.post("/api/train/start", json={"base_dir": str(self.tmp_root / "missing")})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["ok"])

        payload = {
            "base_dir": str(self.dataset_dir),
            "model_type": "MobileNetV2",
            "alpha": 0.35,
            "img_size": 64,
            "batch_size": 2,
            "learning_rate": 0.001,
            "learning_rate2": 0.001,
            "patience": 1,
            "patience2": 1,
            "dropout_rate": 0.1,
            "epochs_stage1": 1,
            "epochs_stage2": 1,
            "run_stage2": False,
            "split_ratio": [0.7, 0.2, 0.2],
        }
        response = self.client.post("/api/train/start", json=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("1.0", response.get_json()["error"])

        response = self.client.post("/api/train/start", json={**payload, "split_ratio": [0.75, 0.2, 0.05], "alpha": 0.99})
        self.assertEqual(response.status_code, 400)
        self.assertIn("alpha", response.get_json()["error"])

    def test_05_auto_split_dataset(self):
        auto_root = self.tmp_root / "auto_dataset"
        for cls, color in (("cat", (200, 100, 50)), ("dog", (50, 100, 200))):
            class_dir = auto_root / cls
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(8):
                _write_png(class_dir / f"{i}.png", 32, 32, color)
        info = self.client.post("/api/dataset/inspect", json={"path": str(auto_root)}).get_json()
        self.assertEqual(info["mode"], "auto")
        self.assertTrue(info["split_applicable"])
        working_dir = webapp.model_utils.split_dataset(str(auto_root), split_ratio=(0.75, 0.2, 0.05))
        processed = Path(working_dir)
        self.assertTrue((processed / "train" / "cat").is_dir())
        self.assertTrue((processed / "val" / "dog").is_dir())
        self.assertTrue((processed / "test" / "cat").is_dir())

    def _wait_for(self, predicate, timeout=240, interval=0.5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = self.client.get("/api/state").get_json()
            if predicate(state):
                return state
            time.sleep(interval)
        self.fail("timed out waiting for background task")

    def test_06_end_to_end_pipeline(self):
        project_tmp = self.tmp_root / "project"
        project_tmp.mkdir(exist_ok=True)
        cache_tmp = self.tmp_root / "cache"

        original_build_model = webapp.model_utils.build_model

        def offline_build_model(num_classes, **kwargs):
            kwargs["weights"] = None
            return original_build_model(num_classes, **kwargs)

        payload = {
            "base_dir": str(self.dataset_dir),
            "model_type": "MobileNetV2",
            "alpha": 0.35,
            "img_size": 64,
            "batch_size": 2,
            "learning_rate": 0.001,
            "learning_rate2": 0.001,
            "patience": 1,
            "patience2": 1,
            "dropout_rate": 0.1,
            "epochs_stage1": 1,
            "epochs_stage2": 1,
            "run_stage2": True,
            "split_ratio": [0.75, 0.2, 0.05],
        }
        with mock.patch.object(webapp, "PROJECT_ROOT", project_tmp), \
                mock.patch.object(webapp.model_utils, "CACHE_DIR", cache_tmp), \
                mock.patch.object(webapp.model_utils, "build_model", new=offline_build_model):
            response = self.client.post("/api/train/start", json=payload)
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            state = self._wait_for(lambda s: not s["training"]["running"])
            self.assertTrue(state["training"]["done"], state["training"]["error"])
            self.assertIsNotNone(state["training"]["best_val_acc"])
            self.assertTrue(state["training"]["export_dir"])
            for artifact in ("training_curves", "confusion_matrix"):
                resp = self.client.get(f"/api/artifact/{artifact}")
                self.assertEqual(resp.status_code, 200, artifact)
                self.assertGreater(len(resp.data), 100)

            response = self.client.post("/api/export/start", json={})
            self.assertEqual(response.status_code, 200)
            state = self._wait_for(lambda s: not s["export"]["running"])
            self.assertTrue(state["export"]["done"], state["export"]["error"])
            model_path = state["export"]["model_path"]
            self.assertTrue(Path(model_path).is_file())
            model_download = self.client.get("/api/download/model")
            self.assertEqual(model_download.status_code, 200)
            self.assertGreater(len(model_download.data), 100)
            labels_download = self.client.get("/api/download/labels")
            self.assertEqual(labels_download.status_code, 200)
            self.assertIn("alpha", labels_download.get_data(as_text=True))

            response = self.client.post("/api/test/start", json={
                "model_path": model_path,
                "test_dir": str(self.dataset_dir / "test"),
            })
            self.assertEqual(response.status_code, 200)
            state = self._wait_for(lambda s: not s["test"]["running"])
            self.assertTrue(state["test"]["done"], state["test"]["error"])
            self.assertIsNotNone(state["test"]["overall"])
            chart = self.client.get("/api/artifact/test_chart")
            self.assertEqual(chart.status_code, 200)
            self.assertGreater(len(chart.data), 100)


if __name__ == "__main__":
    unittest.main()
