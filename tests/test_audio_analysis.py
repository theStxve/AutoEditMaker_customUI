"""Unit tests for audio analysis: beat snapping, pre-roll offset, frame quantization, and mixer sample rate."""

import unittest
from unittest.mock import patch

import numpy as np

from autoedit.audio_analysis import (
    compute_preroll_offset,
    parse_preroll_beats,
    quantize_beats_to_frames,
    snap_beats_to_transients,
    snap_candidate_to_transient,
)
from autoedit.config import PREROLL_OPTIONS, get_mixer_sample_rate


class TestBeatSnapping(unittest.TestCase):
    def test_snap_beats_pulls_to_strongest_transient_within_window(self):
        sr = 22050
        hop = 512
        hop_sec = hop / float(sr)
        onset_env = np.zeros(200, dtype=np.float32)

        # Place sharp peaks at exact frame indices
        peak_frames = [20, 45, 70]
        for pf in peak_frames:
            onset_env[pf] = 10.0

        # Slightly offset beat guesses (+25ms, -30ms, +15ms)
        raw_beats = [
            peak_frames[0] * hop_sec + 0.025,
            peak_frames[1] * hop_sec - 0.030,
            peak_frames[2] * hop_sec + 0.015,
        ]
        snapped = snap_beats_to_transients(raw_beats, onset_env, sr=sr, hop=hop, max_shift=0.06)

        self.assertEqual(len(snapped), 3)
        for got, pf in zip(snapped, peak_frames):
            self.assertAlmostEqual(got, pf * hop_sec, places=5)

    def test_snap_beats_does_not_exceed_max_shift(self):
        sr = 22050
        hop = 512
        hop_sec = hop / float(sr)
        onset_env = np.zeros(200, dtype=np.float32)
        # Peak far away from beat
        onset_env[80] = 10.0
        beat_t = 30 * hop_sec
        snapped = snap_beats_to_transients([beat_t], onset_env, sr=sr, hop=hop, max_shift=0.05)
        self.assertLessEqual(abs(snapped[0] - beat_t), 0.05 + 1e-6)

    def test_snap_beats_handles_empty_inputs(self):
        self.assertEqual(snap_beats_to_transients([], np.ones(10), 22050), [])
        self.assertEqual(snap_beats_to_transients([1.0, 2.0], None, 22050), [1.0, 2.0])

    def test_snap_candidate_to_transient_finds_attack_peak(self):
        frames_t = np.linspace(0.0, 10.0, 101)
        spec_p = np.zeros_like(frames_t)
        rms_p = np.zeros_like(frames_t)
        spec_p[52] = 1.0
        rms_p[52] = 0.8
        snapped = snap_candidate_to_transient(5.0, spec_p, rms_p, frames_t, radius_frames=4)
        self.assertAlmostEqual(snapped, float(frames_t[52]), places=5)


class TestPreRollOffset(unittest.TestCase):
    def test_parse_preroll_beats_all_options(self):
        expected = [0, 2, 4, 8, 16, 32]
        for opt, exp in zip(PREROLL_OPTIONS, expected):
            self.assertEqual(parse_preroll_beats(opt), exp)
        self.assertEqual(parse_preroll_beats("unknown"), 0)

    def test_compute_preroll_offset_shifts_beats_and_drop(self):
        # 120 BPM -> 0.5s per beat, 20s song, drop at 10.0s
        beats = [i * 0.5 for i in range(41)]
        offset, shifted, shifted_drop = compute_preroll_offset(
            beats, drop_timestamp=10.0, total_duration=20.0, preroll_choice="4 Beats davor (1 Takt)"
        )
        self.assertAlmostEqual(offset, 8.0, places=4)
        self.assertAlmostEqual(shifted_drop, 2.0, places=4)
        self.assertEqual(shifted[0], 0.0)
        self.assertAlmostEqual(shifted[1], 0.5, places=4)
        self.assertAlmostEqual(shifted[-1], 12.0, places=4)

    def test_compute_preroll_disabled_in_manual_mode(self):
        beats = [i * 0.5 for i in range(41)]
        offset, shifted, shifted_drop = compute_preroll_offset(
            beats,
            drop_timestamp=10.0,
            total_duration=20.0,
            preroll_choice="8 Beats davor (2 Takte)",
            is_manual=True,
        )
        self.assertEqual(offset, 0.0)
        self.assertEqual(shifted, beats)
        self.assertEqual(shifted_drop, 10.0)

    def test_compute_preroll_ignores_when_target_near_start(self):
        beats = [i * 0.5 for i in range(21)]
        offset, shifted, shifted_drop = compute_preroll_offset(
            beats, drop_timestamp=1.5, total_duration=10.0, preroll_choice="8 Beats davor (2 Takte)"
        )
        self.assertEqual(offset, 0.0)
        self.assertEqual(shifted_drop, 1.5)


class TestFrameQuantizationAndMixer(unittest.TestCase):
    def test_quantize_beats_to_frames_drift_free_and_min_gap(self):
        beats = [0.0, 0.02, 0.5, 1.0, 1.01, 1.98, 2.0]
        indices, counts, durations = quantize_beats_to_frames(beats, effective_duration=2.0, fps=60)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 120)
        self.assertEqual(sum(counts), 120)
        self.assertAlmostEqual(sum(durations), 2.0, places=6)
        # Too-short cuts (<5 frames at 60fps) must be filtered out
        for fc in counts:
            self.assertGreaterEqual(fc, 5)

    def test_get_mixer_sample_rate_uses_pygame_init_value(self):
        with patch("autoedit.config.pygame.mixer.get_init", return_value=(48000, -16, 2)):
            self.assertEqual(get_mixer_sample_rate(44100), 48000)
        with patch("autoedit.config.pygame.mixer.get_init", return_value=None):
            self.assertEqual(get_mixer_sample_rate(44100), 44100)


if __name__ == "__main__":
    unittest.main()
