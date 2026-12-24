"""Unit & integration tests for ImageCache, resolution/proxy logic, FFmpeg fast-path, preview, and mini render."""

import os
import shutil
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
import PIL.Image
from scipy.io import wavfile

from autoedit.render_pipeline import (
    ImageCache,
    build_ffmpeg_filtergraph,
    can_use_ffmpeg_fastpath,
    execute_render_pipeline,
    probe_media_info,
    render_effect_preview_frames,
    resolve_target_resolution,
)


class TestImageCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="autoedit_test_cache_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cache_isolates_target_resolutions(self):
        img_path = os.path.join(self.tmp, "highres.png")
        PIL.Image.new("RGB", (3000, 2000), color=(40, 120, 200)).save(img_path)

        cache = ImageCache(max_entries=8)
        proxy_arr = cache.get_or_load(img_path, 480, 854)
        hd_arr = cache.get_or_load(img_path, 2560, 1440)

        # Proxy render was downscaled, whereas subsequent 1440p render MUST NOT reuse proxy
        self.assertLess(proxy_arr.shape[1], 1500)
        self.assertGreaterEqual(hd_arr.shape[1], 2560)
        self.assertEqual(len(cache), 2)

        # Second call at same resolution hits cache (same array object)
        hd_arr2 = cache.get_or_load(img_path, 2560, 1440)
        self.assertIs(hd_arr, hd_arr2)

    def test_cache_lru_eviction(self):
        cache = ImageCache(max_entries=2)
        paths = []
        for idx in range(3):
            p = os.path.join(self.tmp, f"img_{idx}.png")
            PIL.Image.new("RGB", (200, 200), color=(idx * 50, 10, 10)).save(p)
            paths.append(p)
            cache.get_or_load(p, 200, 200)
        self.assertEqual(len(cache), 2)


class TestResolutionAndProxy(unittest.TestCase):
    def test_proxy_respects_480p_for_original_orientation(self):
        # 4K landscape in 'original' proxy mode -> downscaled to 854x480
        tw, th = resolve_target_resolution([(3840, 2160)], "Originalgröße der Dateien", "original", proxy=True)
        self.assertEqual((tw, th), (854, 480))

        # 4K portrait in 'original' proxy mode -> downscaled to 480x854
        tw2, th2 = resolve_target_resolution([(2160, 3840)], "Auto (Quell-Auflösung)", "original", proxy=True)
        self.assertEqual((tw2, th2), (480, 854))

        # Square 2000x2000 in 'original' proxy mode -> 480x480
        tw3, th3 = resolve_target_resolution([(2000, 2000)], "Auto (Quell-Auflösung)", "original", proxy=True)
        self.assertEqual((tw3, th3), (480, 480))

    def test_auto_resolution_is_shuffle_invariant(self):
        sizes_a = [(1280, 720), (2560, 1440), (1920, 1080)]
        sizes_b = [(1920, 1080), (1280, 720), (2560, 1440)]
        sizes_c = [(2560, 1440), (1920, 1080), (1280, 720)]

        res_a = resolve_target_resolution(sizes_a, "Auto (Quell-Auflösung)", "landscape", proxy=False)
        res_b = resolve_target_resolution(sizes_b, "Auto (Quell-Auflösung)", "landscape", proxy=False)
        res_c = resolve_target_resolution(sizes_c, "Auto (Quell-Auflösung)", "landscape", proxy=False)
        self.assertEqual(res_a, (2560, 1440))
        self.assertEqual(res_a, res_b)
        self.assertEqual(res_b, res_c)


class TestFFmpegFastPath(unittest.TestCase):
    def test_can_use_ffmpeg_fastpath_gating(self):
        clean_task = {
            "kind": "cut",
            "has_overlay": False,
            "freeze_on_drop": False,
            "needs_loop": False,
            "plan": {"transform": "none", "flash": 0.0, "shake": 0.0, "zoom_blur": 0.0},
        }
        self.assertTrue(can_use_ffmpeg_fastpath(clean_task, grain_amount=0.0, enable_auto_reframe=False))
        self.assertFalse(can_use_ffmpeg_fastpath(clean_task, grain_amount=0.01, enable_auto_reframe=False))
        self.assertFalse(can_use_ffmpeg_fastpath(clean_task, grain_amount=0.0, enable_auto_reframe=True))

        fx_task = dict(clean_task)
        fx_task["plan"] = {"transform": "punch_in", "flash": 0.0, "shake": 0.0, "zoom_blur": 0.0}
        self.assertFalse(can_use_ffmpeg_fastpath(fx_task, grain_amount=0.0, enable_auto_reframe=False))

    def test_build_ffmpeg_filtergraph_contains_expected_filters(self):
        vf = build_ffmpeg_filtergraph(
            1080, 1920, fps=60, scale_mode="fill", speed_mult=1.3, allow_vignette=True, apply_cinematic_lut=True
        )
        self.assertIn("scale=1080:1920", vf)
        self.assertIn("crop=1080:1920", vf)
        self.assertIn("setpts=PTS/1.3000", vf)
        self.assertIn("fps=60", vf)
        self.assertIn("vignette=", vf)
        self.assertIn("curves=", vf)
        self.assertIn("yuv420p", vf)


class TestPreviewAndMiniRender(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="autoedit_test_render_")
        self.img1 = os.path.join(self.tmp, "clip1.png")
        self.img2 = os.path.join(self.tmp, "clip2.png")
        PIL.Image.new("RGB", (640, 480), color=(30, 80, 180)).save(self.img1)
        PIL.Image.new("RGB", (640, 480), color=(180, 60, 40)).save(self.img2)

        # Synthesize a 2.5s WAV with rhythmic beats
        sr = 44100
        dur = 2.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = 0.25 * np.sin(2 * np.pi * 220 * t)
        for bt in (0.5, 1.0, 1.5, 2.0):
            idx = int(bt * sr)
            burst = np.exp(-np.linspace(0, 1, 2000) * 15) * 0.7
            sig[idx : idx + len(burst)] += burst
        stereo = np.stack([sig, sig], axis=1)
        self.wav_path = os.path.join(self.tmp, "beat.wav")
        wavfile.write(self.wav_path, sr, (np.clip(stereo, -1, 1) * 32767).astype(np.int16))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_render_effect_preview_frames_3s_loop(self):
        settings = {
            "video_paths": [self.img1, self.img2],
            "audio_path": self.wav_path,
            "orientation": "portrait",
            "scale_mode": "fill",
            "effect_set": "CapCut Kinetic (Empfohlen)",
            "fx_cadence": "Jeder Cut (Maximal)",
            "fx_intensity": 1.1,
            "allow_shake": True,
            "allow_bloom": True,
            "allow_punch": True,
            "allow_vignette": True,
            "apply_cinematic_lut": True,
            "fx_grain": True,
            "fx_zoom_blur": True,
            "fx_collage": False,
            "fx_spin": False,
            "enable_overlay": False,
        }
        res = render_effect_preview_frames(
            settings, drop_abs_time=1.0, audio_start=0.0, audio_end=2.5, preview_dur=3.0, preview_fps=12, max_dim=180
        )
        self.assertGreaterEqual(len(res["frames"]), 34)
        self.assertEqual(res["frames"][0].shape, (res["th"], res["tw"], 3))
        self.assertTrue(any(p["is_drop"] for p in res["plan_summary"]))

    def test_execute_render_pipeline_fastpath_and_cleanup(self):
        out_mp4 = os.path.join(self.tmp, "out_fast.mp4")
        tracked = []
        cleaned = []
        settings = {
            "audio_path": self.wav_path,
            "video_paths": [self.img1, self.img2],
            "overlay_img_path": None,
            "manual_cuts": [0.0, 0.8, 1.6, 2.2],
            "orientation": "original",
            "scale_mode": "fill",
            "pace_choice": "1x (Jeder Takt)",
            "fps": 30,
            "clip_audio_setting": "Stumm (100% Musik)",
            "enable_fade_out": True,
            "apply_cinematic_lut": True,
            "enable_auto_loudness": False,
            "quality_str": "Ultra-Fast (CRF 20 Schnell)",
            "res_choice": "Auto (Quell-Auflösung)",
            "fx_intensity": 1.0,
            "allow_shake": False,
            "allow_bloom": False,
            "allow_punch": False,
            "allow_vignette": True,
            "allow_speedramp": False,
            "fx_cadence": "Jeder 2. Cut (Sauberer Takt)",
            "effect_set": "Keine Effekte (Clean Cut)",
            "fx_grain": False,
            "fx_collage": False,
            "fx_spin": False,
            "fx_zoom_blur": False,
            "enable_snap": True,
            "preroll_choice": "Aus (Edit startet am Drop)",
            "ai_audio_analysis": False,
            "ai_reframe": False,
            "enable_overlay": False,
            "overlay_start_type": "drop",
            "overlay_corner_mode": "In der Mitte (Zentriert)",
            "overlay_size_str": "Mittel (30% - Standard)",
            "overlay_speed_val": 1.2,
            "overlay_opacity_val": 1.0,
            "overlay_circular": True,
            "overlay_manual_sec": 0.0,
        }
        ok = execute_render_pipeline(
            start_t=0.0,
            end_t=2.2,
            out_path=out_mp4,
            settings=settings,
            ffmpeg_exe=imageio_ffmpeg.get_ffmpeg_exe(),
            image_cache=ImageCache(),
            custom_beat_times=[0.0, 0.8, 1.6, 2.2],
            mode="manual",
            proxy=True,
            register_temp_dir=lambda d: tracked.append(d),
            cleanup_temp_dir=lambda d: (cleaned.append(d), shutil.rmtree(d, ignore_errors=True)),
        )
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(out_mp4))
        self.assertGreater(os.path.getsize(out_mp4), 1000)
        w, h, _dur = probe_media_info(out_mp4)
        # Proxy on 640x480 original -> <= 480p while preserving 4:3
        self.assertEqual((w, h), (640, 480))
        self.assertEqual(tracked, cleaned)
        for d in tracked:
            self.assertFalse(os.path.exists(d))


if __name__ == "__main__":
    unittest.main()
