"""Unit tests for effects_engine: config resolution, effect planning, and frame processing."""

import random
import unittest

import numpy as np

from autoedit.effects_engine import (
    EFFECT_SETS,
    _build_vignette_mask,
    apply_frame_effects,
    build_effect_plan,
    build_grain_field,
    resolve_effect_config,
)


class TestEffectsPlanning(unittest.TestCase):
    def test_resolve_effect_config_respects_cadence_and_toggles(self):
        cfg = resolve_effect_config(
            {
                "effect_set": "Maximal (Volle Power)",
                "fx_cadence": "Jeder 4. Cut (Nur Akzente)",
                "allow_shake": False,
                "allow_bloom": False,
                "allow_punch": False,
                "fx_grain": False,
                "allow_vignette": False,
                "fx_zoom_blur": False,
                "fx_collage": False,
                "fx_spin": False,
            }
        )
        self.assertEqual(cfg["cadence"], 4)
        self.assertFalse(cfg["shake_on_accent"])
        self.assertFalse(cfg["flash_on_accent"])
        self.assertEqual(cfg["punch"], 0.0)
        self.assertEqual(cfg["whip_prob"], 0.0)
        self.assertEqual(cfg["grain"], 0.0)
        self.assertFalse(cfg["vignette"])
        self.assertFalse(cfg["zoom_blur_on_drop"])
        self.assertFalse(cfg["freeze_on_drop"])
        self.assertEqual(cfg["collage_prob"], 0.0)
        self.assertEqual(cfg["spin_prob"], 0.0)

    def test_drop_cut_gets_zoom_blur_punch_and_flash(self):
        cfg = resolve_effect_config({"effect_set": "CapCut Kinetic (Empfohlen)", "fx_cadence": "Jeder Cut (Maximal)"})
        cfg["whip_prob"] = 0.0
        plan = build_effect_plan(
            cut_idx=2,
            total_cuts=10,
            cut_global_start=2.0,
            kick_strength=0.9,
            is_drop_cut=True,
            cfg=cfg,
            intensity=1.0,
            rng=random.Random(1),
        )
        self.assertEqual(plan["transform"], "punch_in")
        self.assertGreater(plan["zoom_blur"], 0.0)
        self.assertGreater(plan["flash"], 0.0)
        self.assertGreater(plan["amount"], 0.0)

    def test_cadence_blocks_non_accent_cuts(self):
        cfg = resolve_effect_config(
            {"effect_set": "Beat Edit (Dynamisch)", "fx_cadence": "Jeder 2. Cut (Sauberer Takt)"}
        )
        plan_odd = build_effect_plan(
            cut_idx=1,
            total_cuts=10,
            cut_global_start=0.5,
            kick_strength=0.95,
            is_drop_cut=False,
            cfg=cfg,
            intensity=1.2,
            rng=random.Random(42),
        )
        self.assertEqual(plan_odd["transform"], "none")
        self.assertEqual(plan_odd["flash"], 0.0)
        self.assertEqual(plan_odd["shake"], 0.0)

    def test_clean_cut_preset_produces_empty_plan(self):
        cfg = resolve_effect_config({"effect_set": "Keine Effekte (Clean Cut)", "fx_cadence": "Jeder Cut (Maximal)"})
        plan = build_effect_plan(
            cut_idx=0,
            total_cuts=10,
            cut_global_start=0.0,
            kick_strength=1.0,
            is_drop_cut=True,
            cfg=cfg,
            intensity=1.5,
            rng=random.Random(7),
        )
        self.assertEqual(plan["transform"], "none")
        self.assertEqual(plan["flash"], 0.0)
        self.assertEqual(plan["shake"], 0.0)
        self.assertEqual(plan["zoom_blur"], 0.0)

    def test_intensity_scales_punch_and_shake(self):
        cfg = dict(EFFECT_SETS["Beat Edit (Dynamisch)"])
        cfg["cadence"] = 1
        cfg["whip_prob"] = 0.0
        low = build_effect_plan(0, 10, 0.0, 0.9, False, cfg, intensity=0.4, rng=random.Random(9))
        high = build_effect_plan(0, 10, 0.0, 0.9, False, cfg, intensity=1.8, rng=random.Random(9))
        self.assertGreater(high["amount"], low["amount"])
        self.assertGreater(high["shake"], low["shake"])

    def test_apply_frame_effects_preserves_shape_and_dtype(self):
        tw, th = 160, 240
        frame = np.full((th, tw, 3), 120, dtype=np.uint8)
        vig = _build_vignette_mask(tw, th)
        grain = build_grain_field(th, tw, 0.015, seed=123)
        plan = {
            "transform": "whip_pan",
            "amount": 0.06,
            "duration": 0.16,
            "angle": 0.0,
            "flash": 0.3,
            "shake": 4.0,
            "zoom_blur": 0.08,
            "blur_len": 7,
        }
        out = apply_frame_effects(
            frame,
            t=0.02,
            plan=plan,
            tw=tw,
            th=th,
            allow_vignette=True,
            vignette_mask=vig,
            apply_cinematic_lut=True,
            grain_field=grain,
            frame_index=1,
        )
        self.assertEqual(out.shape, (th, tw, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(np.array_equal(out, frame))


if __name__ == "__main__":
    unittest.main()
