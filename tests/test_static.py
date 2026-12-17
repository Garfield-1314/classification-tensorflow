"""Static checks that need no TensorFlow/Flask dependencies."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StaticFrontendTests(unittest.TestCase):
    def test_web_assets_exist(self):
        required = [
            "web/app.py",
            "web/templates/index.html",
            "web/static/style.css",
            "web/static/app.js",
            "assets/fonts/NotoSansSC-Regular.otf",
            "assets/fonts/OFL.txt",
        ]
        for rel in required:
            self.assertTrue((ROOT / rel).is_file(), f"missing {rel}")

    def test_js_referenced_ids_exist_in_template(self):
        html = (ROOT / "web/templates/index.html").read_text(encoding="utf-8")
        js = (ROOT / "web/static/app.js").read_text(encoding="utf-8")
        html_ids = set(re.findall(r'id="([^"]+)"', html))
        used_ids = set(re.findall(r'\$\("([^"]+)"\)', js))
        self.assertEqual(sorted(used_ids - html_ids), [], "JS references unknown DOM ids")
        all_ids = re.findall(r'id="([^"]+)"', html)
        self.assertEqual(len(all_ids), len(set(all_ids)), "duplicate DOM ids")

    def test_qt_removed(self):
        self.assertFalse((ROOT / "qt" / "train_gui.py").exists())
        self.assertFalse((ROOT / "train_gui.spec").exists())
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("pyqt", requirements)
        self.assertIn("flask", requirements)

    def test_python_sources_have_no_qt_imports(self):
        for path in list((ROOT / "web").rglob("*.py")) + list((ROOT / "modules").rglob("*.py")) + list((ROOT / "lib").rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("PyQt5", text, f"PyQt5 reference in {path}")
            self.assertNotIn("PySide", text, f"PySide reference in {path}")


if __name__ == "__main__":
    unittest.main()
