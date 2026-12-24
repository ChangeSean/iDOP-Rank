"""Offline checks of initialization, release integrity and data-only staging."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from initial_score import initial_score
from reproduce import CHECKS, INDEX, ROOT, SOURCES, digest, records, stage_tables


class TestRelease(unittest.TestCase):
    def test_relative_change(self):
        raw = np.array([[2., 2.], [4., 6.], [1., 8.], [2., 8.]])
        np.testing.assert_allclose(initial_score(raw, [0, 0, 1, 1]), [0.5, 1.0])

    def test_local_sources(self):
        info = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))
        self.assertEqual(info["manifest"], INDEX)
        self.assertEqual(len(CHECKS), 13)
        self.assertEqual(info["files"], {p: digest((ROOT / p).read_bytes()) for p in SOURCES})

    def test_repacked_and_changed_data(self):
        table = (ROOT / "example/prior.csv").read_bytes()
        script = b"raise RuntimeError('Archive code must never run')"
        index = (f"{digest(table)}  S1/prior.csv\n{digest(script)}  S1/test.py\n").encode()
        info = {"sha256": digest(index), "entries": 2}
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bundle.zip"
            stage = Path(tmp) / "stage"

            def pack(mode, payload):
                with ZipFile(archive, "w", compression=mode) as z:
                    z.writestr(INDEX, index)
                    z.writestr("Tables/S1/prior.csv", payload)
                    z.writestr("Tables/S1/test.py", script)

            for mode in (ZIP_STORED, ZIP_DEFLATED):
                pack(mode, table)
                stage_tables(archive, stage, info)
                self.assertEqual((stage / "S1/prior.csv").read_bytes(), table)
                self.assertFalse((stage / "S1/test.py").exists())
            with self.assertRaisesRegex(ValueError, "Wrong Tables release"):
                stage_tables(archive, stage, dict(info, sha256="0" * 64))
            pack(ZIP_STORED, table + b"\n")
            with self.assertRaisesRegex(ValueError, "Supplement mismatch"):
                stage_tables(archive, stage, info)

    def test_manifest_paths(self):
        for name in ("../prior.csv", "/prior.csv", "S1\\prior.csv", "S1/../prior.csv"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                records(f"{'0' * 64}  {name}\n".encode())
