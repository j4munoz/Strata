"""Explicit GPU vision selection bypasses the <24 GB rule and logs CPU fallback loudly."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import inkling_kind
from serve.server import Vision


class TestExplicitGpuBypass(unittest.TestCase):
    def test_explicit_gpu_passes_gpu_arg_even_under_24gb(self):
        cfg = {"vision": {"gpu": True}, "backend": "cuda"}
        args = ["--vision", "gpu", "--gpu", "0"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=("cpu", 8.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertIn("--vision-reader", out)
        self.assertEqual(out[out.index("--vision-reader") + 1], "gpu")

    def test_explicit_gpu_passes_gpu_arg_without_card_reading(self):
        cfg = {"vision": {"gpu": True}, "backend": "cuda"}
        args = ["--vision", "gpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=(None, 0.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertIn("--vision-reader", out)
        self.assertEqual(out[out.index("--vision-reader") + 1], "gpu")


class TestExplicitGpuFallbackLog(unittest.TestCase):
    def _vision(self, cfg, **kw):
        return Vision(cfg, lazy=True, **kw)

    def test_start_failure_uses_fallback_and_logs_loud_line(self):
        cfg = {"exe": "bin/strata-vision", "mmproj": "mm.gguf", "model": "m.gguf",
               "gpu": True, "max_tokens": 1024}
        v = self._vision(cfg)
        with mock.patch.object(Vision, "_start_gpu_reader", side_effect=RuntimeError("card is busy")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    v._start()
                except Exception:
                    pass
        self.assertTrue(v.on_cpu)

    def test_start_failure_log_mentions_request_and_reason(self):
        cfg = {"exe": "bin/strata-vision", "mmproj": "mm.gguf", "model": "m.gguf",
               "gpu": True, "max_tokens": 1024}
        v = self._vision(cfg)
        with mock.patch.object(Vision, "_start_gpu_reader", side_effect=RuntimeError("card is busy")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    v._start()
                except Exception:
                    pass
        self.assertIn("GPU vision reader failed", buf.getvalue())
        self.assertIn("despite the GPU request", buf.getvalue())
        self.assertIn("card is busy", buf.getvalue())


class TestElasticRoomCheck(unittest.TestCase):
    def test_room_lack_logs_loud_line_for_explicit_gpu(self):
        from serve.server import Service
        import types

        v = mock.Mock()
        v.elastic = True
        v.elastic_mib = 4096
        v.explicit_gpu = True
        v.use_cpu = mock.Mock(return_value=True)

        svc = types.SimpleNamespace(free_vram_mib=lambda: 1000)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Service._vision_room_check(svc, v, "")
        self.assertIn("despite the GPU request", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
