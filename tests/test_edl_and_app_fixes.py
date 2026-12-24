"""Unit tests for EDL/XML/Marker exports and app playback/cleanup/state bug fixes."""

import csv
import os
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from autoedit.edl_export import (
    export_audacity_labels,
    export_cmx3600_edl,
    export_premiere_xml,
    export_reaper_markers,
    export_timeline,
    seconds_to_smpte,
)
from autoedit.main_window import start_pygame_fallback_playback


class _FakeMusic:
    def __init__(self, fail_play_start=False, fail_set_pos=False):
        self.calls = []
        self.fail_play_start = fail_play_start
        self.fail_set_pos = fail_set_pos

    def load(self, path):
        self.calls.append(("load", path))

    def play(self, *args, **kwargs):
        if "start" in kwargs and self.fail_play_start:
            self.calls.append(("play_start_fail", kwargs["start"]))
            raise RuntimeError("start unsupported")
        self.calls.append(("play", kwargs.get("start", 0.0)))

    def set_pos(self, pos):
        if self.fail_set_pos:
            self.calls.append(("set_pos_fail", pos))
            raise RuntimeError("set_pos unsupported")
        self.calls.append(("set_pos", pos))


class TestEDLAndMarkerExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="autoedit_test_edl_")
        self.cuts = [0.0, 1.0, 2.5, 4.0]
        self.clips = ["C:/media/clipA.mp4", "C:/media/clipB.mp4"]
        self.beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_seconds_to_smpte(self):
        self.assertEqual(seconds_to_smpte(0.0, fps=60, start_hour=1), "01:00:00:00")
        self.assertEqual(seconds_to_smpte(1.5, fps=60, start_hour=1), "01:00:01:30")
        self.assertEqual(seconds_to_smpte(61.0, fps=30, start_hour=0), "00:01:01:00")

    def test_export_cmx3600_edl(self):
        out = os.path.join(self.tmp, "timeline.edl")
        info = export_cmx3600_edl(
            out,
            title="Test Edit",
            cut_times=self.cuts,
            total_duration=4.0,
            fps=60,
            clip_paths=self.clips,
            drop_time=2.5,
            beat_times=self.beats,
        )
        self.assertEqual(info["format"], "edl")
        self.assertEqual(info["events"], 3)
        with open(out, "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("TITLE: Test Edit", txt)
        self.assertIn("FCM: NON-DROP FRAME", txt)
        self.assertIn("* FROM CLIP NAME: clipA.mp4", txt)
        self.assertIn("BEAT DROP", txt)

    def test_export_premiere_xml_valid_xmeml(self):
        out = os.path.join(self.tmp, "timeline.xml")
        info = export_premiere_xml(
            out,
            title="PremiereSeq",
            cut_times=self.cuts,
            total_duration=4.0,
            fps=60,
            width=1080,
            height=1920,
            clip_paths=self.clips,
            audio_path="C:/media/song.mp3",
            audio_start=5.0,
            drop_time=2.5,
            beat_times=self.beats,
        )
        self.assertEqual(info["format"], "xml")
        root = ET.parse(out).getroot()
        self.assertEqual(root.tag, "xmeml")
        self.assertEqual(root.attrib.get("version"), "5")
        clipitems = root.findall(".//video/track/clipitem")
        self.assertEqual(len(clipitems), 3)
        markers = root.findall("./sequence/marker")
        self.assertGreaterEqual(len(markers), 3)

    def test_export_audacity_and_reaper(self):
        aud_out = os.path.join(self.tmp, "labels.txt")
        rpr_out = os.path.join(self.tmp, "markers.csv")

        res_a = export_audacity_labels(
            aud_out, self.cuts, 4.0, drop_time=2.5, beat_times=self.beats, time_offset=10.0
        )
        self.assertEqual(res_a["format"], "audacity")
        with open(aud_out, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        self.assertEqual(len(lines), res_a["markers"])
        self.assertIn("12.500000\t12.500000\tBEAT DROP", lines)

        res_r = export_reaper_markers(
            rpr_out, self.cuts, 4.0, drop_time=2.5, beat_times=self.beats, time_offset=60.0
        )
        self.assertEqual(res_r["format"], "reaper")
        with open(rpr_out, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["#", "Name", "Start", "End", "Length", "Color"])
        self.assertEqual(len(rows) - 1, res_r["markers"])

        # Dispatch check
        self.assertEqual(
            export_timeline(os.path.join(self.tmp, "auto.xml"), "Auto", self.cuts, 4.0)["format"], "xml"
        )


class TestPygameFallbackOrder(unittest.TestCase):
    def test_play_with_start_kwarg_preferred(self):
        fake = _FakeMusic(fail_play_start=False)
        base_t, ok = start_pygame_fallback_playback(fake, "song.mp3", 12.5)
        self.assertTrue(ok)
        self.assertAlmostEqual(base_t, 12.5)
        self.assertEqual(fake.calls, [("load", "song.mp3"), ("play", 12.5)])

    def test_set_pos_is_called_after_play_not_before(self):
        fake = _FakeMusic(fail_play_start=True, fail_set_pos=False)
        base_t, ok = start_pygame_fallback_playback(fake, "song.ogg", 8.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(base_t, 8.0)
        call_names = [c[0] for c in fake.calls]
        self.assertLess(call_names.index("play"), call_names.index("set_pos"))

    def test_failed_seek_reports_zero_base_time(self):
        fake = _FakeMusic(fail_play_start=True, fail_set_pos=True)
        base_t, ok = start_pygame_fallback_playback(fake, "song.wav", 15.0)
        self.assertFalse(ok)
        self.assertEqual(base_t, 0.0)


class TestAppFacadeAndLifecycle(unittest.TestCase):
    def test_app_facade_reexports_core_symbols(self):
        import app

        for name in (
            "EditMakerApp",
            "ImageCache",
            "build_effect_plan",
            "compute_preroll_offset",
            "snap_beats_to_transients",
            "resolve_target_resolution",
            "export_timeline",
            "render_effect_preview_frames",
            "main",
        ):
            self.assertTrue(hasattr(app, name), f"app.py missing facade symbol {name}")

    def test_missing_project_audio_resets_state_and_closes_temp_dirs(self):
        import json
        from unittest.mock import patch
        import numpy as np
        from scipy.io import wavfile
        from autoedit.main_window import EditMakerApp

        tmp = tempfile.mkdtemp(prefix="autoedit_test_ui_")
        leaked_manual = tempfile.mkdtemp(prefix="autoedit_manual_")
        leaked_render = tempfile.mkdtemp(prefix="autoedit_render_")
        try:
            sr = 22050
            wav_path = os.path.join(tmp, "existing.wav")
            wavfile.write(wav_path, sr, np.zeros((sr * 2, 2), dtype=np.int16))

            proj_path = os.path.join(tmp, "missing_audio.aep")
            with open(proj_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "format": "autoedit_project",
                        "version": 3,
                        "settings": {"fps": 60, "mode": "auto"},
                        "videos": [],
                        "audio": os.path.join(tmp, "does_not_exist.mp3"),
                        "manual_cuts": {
                            "cuts": [0.0, 1.0, 2.0],
                            "audio": os.path.join(tmp, "does_not_exist.mp3"),
                            "range": [0.0, 2.0],
                            "use": True,
                        },
                    },
                    f,
                )

            app_inst = EditMakerApp()
            app_inst.withdraw()
            errors = []
            app_inst.show_error = lambda title, msg: errors.append((title, msg))
            app_inst.show_info = lambda title, msg: None
            app_inst.register_temp_dir(leaked_manual)
            app_inst.register_temp_dir(leaked_render)

            with patch.object(app_inst, "analyze_waveform_async", return_value=None):
                self.assertTrue(app_inst.load_audio_into_ui(wav_path))
                self.assertEqual(app_inst.audio_path, wav_path)

                app_inst.load_project(proj_path)

                # Previous audio MUST be reset (not left dangling!) and only ONE error popup shown
                self.assertIsNone(app_inst.audio_path)
                self.assertEqual(app_inst.audio_duration, 0.0)
                self.assertEqual(len(errors), 1)
                self.assertIsNone(app_inst.effective_manual_cuts())

            app_inst._on_app_close()
            self.assertFalse(os.path.exists(leaked_manual))
            self.assertFalse(os.path.exists(leaked_render))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(leaked_manual, ignore_errors=True)
            shutil.rmtree(leaked_render, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
