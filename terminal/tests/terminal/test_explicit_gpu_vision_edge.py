"""Edge-case tests for explicit GPU vision selection (fit_vision_reader, Vision.__init__, _start, Service._vision_room_check)."""
from __future__ import annotations

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import inkling_kind
from serve.server import Vision, Service


class TestFitVisionReaderEdges(unittest.TestCase):
    def test_explicit_gpu_with_existing_user_reader_flag_is_not_overwritten(self):
        cfg = {"vision": {"gpu": True}, "backend": "cuda"}
        args = ["--vision", "gpu", "--vision-reader", "cpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=("gpu", 8.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")

    def test_explicit_gpu_writes_gpu_reader_flag_without_engine_info(self):
        cfg = {"vision": {"gpu": True}, "backend": "cuda"}
        args = ["--vision", "gpu"]
        out = inkling_kind.fit_vision_reader(args, cfg, None, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "gpu")

    def test_explicit_cpu_writes_cpu_reader_flag_without_engine_info(self):
        cfg = {"vision": {"gpu": False}, "backend": "cuda"}
        args = ["--vision", "gpu"]
        out = inkling_kind.fit_vision_reader(args, cfg, None, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")

    def test_explicit_gpu_on_cpu_backend_does_not_force_gpu(self):
        # the engine on a cpu backend has no GPU reader: the config's vision.gpu must not be forced to gpu
        cfg = {"vision": {"gpu": True}, "backend": "cpu"}
        args = ["--vision", "gpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=(None, 0.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertNotIn("--vision-reader", out)

    def test_explicit_cpu_writes_cpu_reader_flag(self):
        cfg = {"vision": {"gpu": False}, "backend": "cuda"}
        args = ["--vision", "gpu"]
        out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")

    def test_explicit_gpu_keeps_user_reader_flag_with_announce(self):
        cfg = {"vision": {"gpu": True}, "backend": "cuda"}
        args = ["--vision", "gpu", "--vision-reader", "cpu"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=True)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")


class TestVisionInitEdges(unittest.TestCase):
    def test_explicit_gpu_attribute_matches_config(self):
        cfg = {"exe": "bin/strata-vision", "mmproj": "m.gguf", "model": "m.gguf", "gpu": True, "max_tokens": 1024}
        v = Vision(cfg, lazy=True)
        self.assertTrue(v.explicit_gpu)
        self.assertFalse(v.cpu_only)

    def test_fallback_exists_for_same_program_reader(self):
        cfg = {"exe": "bin/strata-vision", "mmproj": "m.gguf", "model": "m.gguf", "gpu": True}
        v = Vision(cfg, lazy=True)
        self.assertIsNotNone(v.fallback)

    def test_no_fallback_for_non_matching_program_and_gpu_request(self):
        cfg = {"exe": "bin/not-the-cpu-reader.bin", "mmproj": "m.gguf", "model": "m.gguf", "gpu": True}
        v = Vision(cfg, lazy=True)
        self.assertIsNone(v.fallback)
        self.assertTrue(v.explicit_gpu)


class TestExplicitGpuStartEdges(unittest.TestCase):
    def test_start_failure_with_no_fallback_reraises(self):
        cfg = {"exe": "bin/not-the-cpu-reader.bin", "mmproj": "m.gguf", "model": "m.gguf", "gpu": True}
        v = Vision(cfg, lazy=True)
        with mock.patch.object(Vision, "_start_gpu_reader", side_effect=RuntimeError("card is busy")):
            with self.assertRaises(RuntimeError):
                v._start()

    def test_start_failure_explicit_gpu_line_with_fallback_logs_loudly(self):
        cfg = {"exe": "bin/strata-vision", "mmproj": "m.gguf", "model": "m.gguf", "gpu": True}
        v = Vision(cfg, lazy=True)
        with mock.patch.object(Vision, "_start_gpu_reader", side_effect=RuntimeError("boom")), \
             mock.patch.object(Vision, "_start_reader", return_value=None):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                v._start()
        self.assertIn("despite the GPU request", buf.getvalue())
        self.assertTrue(v.on_cpu)


class TestRoomCheckEdges(unittest.TestCase):
    def test_no_print_when_free_is_none(self):
        v = mock.Mock()
        v.elastic_mib = 4096
        v.explicit_gpu = True
        v.use_cpu = mock.Mock(return_value=True)
        svc = types.SimpleNamespace(free_vram_mib=lambda: None)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Service._vision_room_check(svc, v, "")
        self.assertEqual(buf.getvalue(), "")

    def test_no_loud_line_when_use_cpu_is_false(self):
        v = mock.Mock()
        v.elastic_mib = 4096
        v.explicit_gpu = True
        v.use_cpu = mock.Mock(return_value=False)
        svc = types.SimpleNamespace(free_vram_mib=lambda: 1000)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Service._vision_room_check(svc, v, "")
        self.assertEqual(buf.getvalue(), "")

    def test_non_explicit_gpu_lower_case_line(self):
        v = mock.Mock()
        v.elastic_mib = 4096
        v.explicit_gpu = False
        v.use_cpu = mock.Mock(return_value=True)
        svc = types.SimpleNamespace(free_vram_mib=lambda: 1000)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Service._vision_room_check(svc, v, "")
        self.assertNotIn("despite the GPU request", buf.getvalue())
        self.assertIn("read on the CPU", buf.getvalue())

    def test_note_prints_when_note_given_and_no_room_needed(self):
        v = mock.Mock()
        v.elastic_mib = 4096
        v.explicit_gpu = False
        v.use_cpu = mock.Mock(return_value=True)
        svc = types.SimpleNamespace(free_vram_mib=lambda: 10**9)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Service._vision_room_check(svc, v, " (layer split)")
        self.assertIn("starting it anyway", buf.getvalue())


class TestVisionReaderEngineGuard(unittest.TestCase):
    def test_native_engines_skip_the_reader_object(self):
        from serve.server import _vision_reader_engine
        self.assertFalse(_vision_reader_engine({"vision": {"gpu": True}, "arch": "inkling2_loop", "exe": "component:strata-inkling"}))
        self.assertFalse(_vision_reader_engine({"vision": {"gpu": True}, "arch": "hy4flash", "exe": "component:strata-hy4"}))

    def test_reader_based_engine_keeps_the_reader_object(self):
        from serve.server import _vision_reader_engine
        self.assertTrue(_vision_reader_engine({"vision": {"gpu": True, "exe": "bin/strata-vision"}, "arch": "qwen3", "exe": "component:strata-engine"}))



class TestExplicitGpuNoneHandling(unittest.TestCase):
    def test_none_cfg_does_not_crash_on_bypass_line(self):
        args = ["--vision", "gpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=("cpu", 8.0)):
            out = inkling_kind.fit_vision_reader(args, None, {"vision_reader": "1"}, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")

    def test_empty_vision_dict_is_not_forced_gpu(self):
        cfg = {"vision": {}, "backend": "cuda"}
        args = ["--vision", "gpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=("cpu", 8.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertEqual(out[out.index("--vision-reader") + 1], "cpu")

    def test_empty_vision_dict_and_cpu_backend_is_safe(self):
        cfg = {"vision": {}, "backend": "cpu"}
        args = ["--vision", "gpu"]
        with mock.patch.object(inkling_kind, "detected_reader", return_value=(None, 0.0)):
            out = inkling_kind.fit_vision_reader(args, cfg, {"vision_reader": "1"}, announce=False)
        self.assertNotIn("--vision-reader", out)


if __name__ == "__main__":
    unittest.main()
