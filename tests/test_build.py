import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import build  # noqa: E402
from convert import load_source  # noqa: E402
from settings import MAX_BYTES, MODELS  # noqa: E402


def rebuild(folder, model):
    """Read tensors back from the manifest without using the converter's code."""
    m = json.loads((folder / f"{model}-manifest.json").read_text())
    out = {}
    for t in m["tensors"]:
        cols = t["shape"][1] if len(t["shape"]) == 2 else 1
        rows, end = [], 0
        for p in t["parts"]:
            a, b = p["rows"]
            assert a == end, "rows must be contiguous"
            end = b
            raw = (folder / p["file"]).read_bytes()
            if t["dtype"] == "q4":
                assert p["scale_offset"] % 4 == 0
                g = t.get("group_size", 32)
                groups = cols // g
                s = np.frombuffer(raw, "<f2", (b - a) * groups, p["scale_offset"]).astype(np.float32).reshape(-1, groups)
                pk = np.frombuffer(raw, np.uint8, (b - a) * (cols // 2), p["offset"]).reshape(-1, cols // 2)
                q = np.empty((b - a, cols), dtype=np.float32)
                q[:, 0::2] = (pk & 15).astype(np.float32) - 8
                q[:, 1::2] = (pk >> 4).astype(np.float32) - 8
                rows.append(((q.reshape(-1, groups, g) * s[:, :, None]).reshape(-1, cols), s))
            elif t["dtype"] == "q8":
                assert p["scale_offset"] % 4 == 0
                q = np.frombuffer(raw, np.int8, (b - a) * cols, p["offset"]).reshape(-1, cols)
                s = np.frombuffer(raw, "<f4", b - a, p["scale_offset"])
                rows.append((q.astype(np.float32) * s[:, None], s))
            else:
                assert p["offset"] % 4 == 0
                rows.append((np.frombuffer(raw, "<f4", (b - a) * cols, p["offset"]).reshape(-1, cols), None))
        assert end == t["shape"][0]
        out[t["name"]] = (np.concatenate([r[0] for r in rows]).reshape(t["shape"]),
                          None if rows[0][1] is None else np.concatenate([r[1] for r in rows]))
    return m, out


class Convert(unittest.TestCase):
    def test_weights_survive(self):
        """float32 files are exact, and int8 is off by at most half a step."""
        for model in ("stories260k", "stories15m", "smollm2-135m", "qwen2.5-0.5b"):
            source = load_source(model)[1]
            _, exact = rebuild(MODELS / "f32", model)
            _, small = rebuild(ROOT / "dist/models", model)
            self.assertEqual(set(source), set(exact))
            self.assertEqual(set(source), set(small))
            for name, w in source.items():
                self.assertTrue(np.array_equal(w, exact[name][0]), name)
                value, scale = small[name]
                if scale is None:
                    self.assertTrue(np.array_equal(w, value), name)
                    continue
                self.assertLessEqual((np.abs(w - value) / scale[:, None]).max(), 0.5001, name)

    def test_file_counts(self):
        for model, want in {"stories15m": (2, 6), "smollm2-135m": (6, 30)}.items():
            m, _ = rebuild(ROOT / "dist/models", model)
            kinds = [f["kind"] for f in m["files"]]
            self.assertEqual((kinds.count("embed"), kinds.count("layer")), want)
            norm = next(t for t in m["tensors"] if t["name"] == "norm")
            self.assertEqual(norm["parts"][0]["file"], f"{model}-layer-{want[1] - 1}.bin")

    def test_every_file_is_within_the_limit_and_matches_its_hash(self):
        self.assertEqual(MAX_BYTES, 5_000_000)
        for f in (ROOT / "dist").rglob("*"):
            if f.is_file():
                self.assertLessEqual(f.stat().st_size, MAX_BYTES, f.name)
        for path in (ROOT / "dist/models").glob("*-manifest.json"):
            for f in json.loads(path.read_text())["files"]:
                data = (path.parent / f["name"]).read_bytes()
                self.assertEqual(len(data), f["size"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), f["sha256"])

class Page(unittest.TestCase):
    html = (ROOT / "dist/confluence.html").read_text()

    def test_page_is_safe_to_paste(self):
        build.check(self.html)
        # The only outside address is a link to click. The page itself never contacts it.
        outside = re.findall(r'.{9}https?://[^"\'\s<]*', self.html)
        self.assertEqual(outside, ['<a href="https://www.linkedin.com/in/jeremyewong'])
        for bad in ("<body>", "]]>", "\u00e9", "<script></script>"):
            with self.assertRaises(SystemExit):
                build.check(self.html + bad)

    def test_page_matches_the_converted_files(self):
        for entry in build.catalogue(["stories15m", "smollm2-135m", "qwen2.5-0.5b"], ROOT / "dist/models"):
            self.assertIn(entry["manifest"]["sha256"], self.html)


if __name__ == "__main__":
    unittest.main()
