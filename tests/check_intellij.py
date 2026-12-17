from pathlib import Path
import xml.etree.ElementTree as ET
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class IntelliJRunTest(unittest.TestCase):
    def test_run_configurations(self):
        for file, script, args in [
            ("Visualize", "generate.py", "--window"),
            ("Train", "autoencoder.py", ""),
        ]:
            with self.subTest(configuration=file):
                config = ET.parse(ROOT / ".run" / (file + ".run.xml")).find("configuration")
                self.assertEqual(config.get("type"), "PythonConfigurationType")
                self.assertEqual(config.find("module").get("name"), "signal")
                options = {o.get("name"): o.get("value") for o in config.findall("option")}
                # IntelliJ 2026.2 crashes on missing string options in the Python editor.
                for field in ("INTERPRETER_OPTIONS", "ENV_FILES", "RUN_TOOL", "INPUT_FILE"):
                    self.assertIsNotNone(options.get(field), field + " must be present")
                self.assertEqual(options.get("INTERPRETER_OPTIONS"), "-u")
                self.assertEqual(options.get("IS_MODULE_SDK"), "true")
                self.assertFalse(options.get("SDK_NAME"))
                self.assertFalse(options.get("SDK_HOME"))
                self.assertEqual(options.get("WORKING_DIRECTORY"), "$PROJECT_DIR$")
                self.assertEqual(options.get("SCRIPT_NAME"), "$PROJECT_DIR$/" + script)
                self.assertTrue((ROOT / script).is_file())
                self.assertEqual(options.get("PARAMETERS"), args)

    def test_timing_and_generation(self):
        import numpy as np
        import generate
        from prepare import conditions
        mask = generate.schedule_mask([800] * 12)
        channels = conditions(mask)
        self.assertEqual(channels.shape, (4, 1250))
        self.assertFalse(channels[1].any())
        self.assertTrue((channels[2:, mask == 1] == 0).all())
        model = generate.load_model(ROOT)
        style = np.zeros((1, generate.LATENT), dtype=np.float32)
        wave = generate.generate(model, [mask], style)
        self.assertEqual(wave.shape, (1, 1250))
        self.assertTrue(np.isfinite(wave).all())

    def test_visualize(self):
        import contextlib
        import io
        import json
        import shutil
        import tempfile
        from unittest.mock import patch
        import generate
        from utilities.plots import plt

        # Use the actual demo and checkpoint without writing over existing results.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "outputs").mkdir()
            (root / "prepared").mkdir()
            shutil.copyfile(ROOT / "outputs/model.pt", root / "outputs/model.pt")
            generate.configure_display(False)
            with contextlib.redirect_stdout(io.StringIO()):
                generate.demo(root, 42, None, False)
                generate.demo(root, 42, [800] * 12, False)
            for stem in ("synthetic", "custom_ecg"):
                png = root / "outputs" / (stem + ".png")
                self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))
                csv = png.with_suffix(".csv")
                self.assertEqual(len(csv.read_text().splitlines()), 1251)
            if (ROOT / "prepared/lead_ii.npz").exists():
                shutil.copyfile(ROOT / "prepared/lead_ii.npz", root / "prepared/lead_ii.npz")
                with contextlib.redirect_stdout(io.StringIO()):
                    generate.demo(root, 42, None, False)
                metrics = json.loads((root / "outputs/generation_metrics.json").read_text())
                self.assertEqual(metrics["test_records"], 124)
                self.assertGreater(metrics["matched_pct"], 99)
            with patch.object(plt, "switch_backend") as switch:
                generate.configure_display(True, window=True)
                switch.assert_called_once_with("TkAgg")

    def test_python_environment(self):
        if (ROOT / ".venv").is_dir():
            self.assertEqual(Path(sys.prefix).resolve(), (ROOT / ".venv").resolve())
        import generate
        from utilities.data import ROOT as data_root
        self.assertEqual(data_root, ROOT)
        generate.load_model(ROOT)


if __name__ == "__main__":
    unittest.main()
