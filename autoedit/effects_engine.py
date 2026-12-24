"""Visual effects engine: effect presets, planning, transforms, LUT, vignette, film grain, FaceReframer, and overlay."""

import glob
import os

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw

from autoedit.config import APP_DIR

# Pre-generate Cinematic S-Curve Contrast LUT
_x_lut = np.linspace(0, 1, 256)
_y_lut = 1.0 / (1.0 + np.exp(-9.0 * (_x_lut - 0.5)))
_y_lut = (_y_lut - _y_lut.min()) / (_y_lut.max() - _y_lut.min())
CINEMATIC_LUT = np.clip(_y_lut * 255.0, 0, 255).astype(np.uint8)


def _build_vignette_mask(w, h):
    X = cv2.getGaussianKernel(w, w * 0.48)
    Y = cv2.getGaussianKernel(h, h * 0.48)
    kernel = Y * X.T
    kernel = kernel / kernel.max()
    vig = np.clip(0.68 + 0.32 * kernel, 0, 1)
    vig_u8 = np.clip(vig * 255.0, 0, 255).astype(np.uint8)
    return cv2.merge([vig_u8, vig_u8, vig_u8])


class FaceReframer:
    """
    KI-Auto-Reframe: haelt das Subject im 9:16-Crop.

    Backends (in dieser Reihenfolge):
      1. OpenCV YuNet DNN-Gesichtserkennung (falls ONNX-Modell neben app.py)
      2. Hautton-Segmentierung (YCrCb) groesster Person-Blob
      3. Bewegungszentrum (Frame-Differenz) als Reserve
    """

    DETECT_W = 320
    MODEL_PATTERNS = ("face_detection_yunet_*.onnx", "yunet_*.onnx")

    def __init__(self):
        self.yn = None
        self._prev_gray = None
        self._smooth_x = None
        self.backend = "none"

        for pattern in self.MODEL_PATTERNS:
            try:
                matches = glob.glob(os.path.join(APP_DIR, pattern))
                if matches and hasattr(cv2, "FaceDetectorYN"):
                    self.yn = cv2.FaceDetectorYN.create(matches[0], "", (320, 320), 0.6, 0.3, 5000)
                    self.backend = "yunet"
                    break
            except Exception as e:
                print(f"[Auto-Reframe] YuNet konnte nicht geladen werden: {e}")
                self.yn = None

        if self.yn is None:
            self.backend = "skin"
        self._skin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _detect_yunet(self, small_bgr):
        try:
            h, w = small_bgr.shape[:2]
            self.yn.setInputSize((w, h))
            _, faces = self.yn.detect(small_bgr)
            if faces is None or len(faces) == 0:
                return None
            best = max(faces, key=lambda f: f[2] * f[3])
            return float(np.clip((best[0] + best[2] / 2.0) / w, 0.0, 1.0))
        except Exception:
            return None

    def _detect_skin(self, small_bgr, orig_w):
        try:
            ycc = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycc, (0, 133, 77), (255, 182, 128))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._skin_kernel)
            mask = cv2.dilate(mask, self._skin_kernel, iterations=2)
            h, w = mask.shape[:2]
            min_area = max(40, int(w * h * 0.004))
            count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
            best_area = 0
            best_x = None
            for i in range(1, count):
                x, y, bw, bh, area = stats[i]
                if area < min_area or bh < h * 0.12:
                    continue
                fill = area / float(max(1, bw * bh))
                if fill < 0.32:
                    continue
                if area > best_area:
                    best_area = area
                    best_x = centroids[i][0]
            if best_x is None:
                return None
            return float(np.clip(best_x / w, 0.0, 1.0))
        except Exception:
            return None

    def _detect_motion(self, gray):
        try:
            if self._prev_gray is None or self._prev_gray.shape != gray.shape:
                self._prev_gray = gray
                return None
            diff = cv2.absdiff(gray, self._prev_gray)
            self._prev_gray = gray
            if float(diff.mean()) < 2.0:
                return None
            col = diff.astype(np.float32).mean(axis=0)
            total = float(col.sum())
            if total < 1.0:
                return None
            xs = np.arange(len(col), dtype=np.float32)
            return float(np.clip((xs * col).sum() / total / max(1, len(col) - 1), 0.0, 1.0))
        except Exception:
            return None

    def center_ratio(self, frame_bgr):
        try:
            h, w = frame_bgr.shape[:2]
            scale = self.DETECT_W / float(w)
            sw = self.DETECT_W
            sh = max(1, int(h * scale))
            small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

            if self.yn is not None:
                ratio = self._detect_yunet(small)
                if ratio is not None:
                    return ratio

            ratio = self._detect_skin(small, w)
            if ratio is not None:
                return ratio

            return self._detect_motion(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        except Exception:
            return None

    def track_center(self, frame_bgr, alpha=0.28):
        raw = self.center_ratio(frame_bgr)
        if raw is None:
            return self._smooth_x
        if self._smooth_x is None:
            self._smooth_x = raw
        else:
            self._smooth_x = (1.0 - alpha) * self._smooth_x + alpha * raw
        return self._smooth_x


# =====================================================================
# Effekt-Engine: Bausteine & Stil-Profile
# =====================================================================

EFFECT_SETS = {
    "CapCut Kinetic (Empfohlen)": {
        "punch": 0.045, "punch_dur": 0.16,
        "whip_prob": 0.10, "whip_px": 0.055,
        "flash_on_accent": True, "flash_max": 0.22,
        "shake_on_accent": True, "shake_px": 3.0,
        "zoom_blur_on_drop": True,
        "freeze_on_drop": True,
        "grain": 0.010,
        "vignette": True,
        "collage_prob": 0.05,
        "spin_prob": 0.010,
    },
    "Cinematic (Zurückhaltend)": {
        "punch": 0.028, "punch_dur": 0.14,
        "whip_prob": 0.05, "whip_px": 0.035,
        "flash_on_accent": True, "flash_max": 0.14,
        "shake_on_accent": False, "shake_px": 0.0,
        "zoom_blur_on_drop": True,
        "freeze_on_drop": False,
        "grain": 0.014,
        "vignette": True,
        "collage_prob": 0.02,
        "spin_prob": 0.0,
    },
    "Beat Edit (Dynamisch)": {
        "punch": 0.070, "punch_dur": 0.18,
        "whip_prob": 0.22, "whip_px": 0.075,
        "flash_on_accent": True, "flash_max": 0.34,
        "shake_on_accent": True, "shake_px": 5.0,
        "zoom_blur_on_drop": True,
        "freeze_on_drop": True,
        "grain": 0.008,
        "vignette": True,
        "collage_prob": 0.09,
        "spin_prob": 0.018,
    },
    "Maximal (Volle Power)": {
        "punch": 0.095, "punch_dur": 0.20,
        "whip_prob": 0.34, "whip_px": 0.095,
        "flash_on_accent": True, "flash_max": 0.48,
        "shake_on_accent": True, "shake_px": 8.0,
        "zoom_blur_on_drop": True,
        "freeze_on_drop": True,
        "grain": 0.006,
        "vignette": True,
        "collage_prob": 0.14,
        "spin_prob": 0.028,
    },
    "Keine Effekte (Clean Cut)": {
        "punch": 0.0, "punch_dur": 0.0,
        "whip_prob": 0.0, "whip_px": 0.0,
        "flash_on_accent": False, "flash_max": 0.0,
        "shake_on_accent": False, "shake_px": 0.0,
        "zoom_blur_on_drop": False,
        "freeze_on_drop": False,
        "grain": 0.006,
        "vignette": True,
        "collage_prob": 0.0,
        "spin_prob": 0.0,
    },
}


def get_effect_set(name):
    base = EFFECT_SETS.get(name)
    if base is None:
        base = EFFECT_SETS["CapCut Kinetic (Empfohlen)"]
    return dict(base)


def resolve_effect_config(render_cfg):
    """Erstellt die effektive FX-Konfiguration aus Render-Settings und Effekt-Set."""
    cadence_step = 1
    fx_cadence = str(render_cfg.get("fx_cadence", ""))
    if "Jeder 2. Cut" in fx_cadence:
        cadence_step = 2
    elif "Jeder 4. Cut" in fx_cadence:
        cadence_step = 4

    fx_cfg = get_effect_set(render_cfg.get("effect_set"))
    fx_cfg["cadence"] = cadence_step
    if not render_cfg.get("allow_shake", True):
        fx_cfg["shake_on_accent"] = False
    if not render_cfg.get("allow_bloom", True):
        fx_cfg["flash_on_accent"] = False
    if not render_cfg.get("allow_punch", True):
        fx_cfg["punch"] = 0.0
        fx_cfg["whip_prob"] = 0.0
    if not render_cfg.get("fx_grain", True):
        fx_cfg["grain"] = 0.0
    if not render_cfg.get("allow_vignette", True):
        fx_cfg["vignette"] = False
    if not render_cfg.get("fx_zoom_blur", True):
        fx_cfg["zoom_blur_on_drop"] = False
        fx_cfg["freeze_on_drop"] = False
    if not render_cfg.get("fx_collage", True):
        fx_cfg["collage_prob"] = 0.0
    if not render_cfg.get("fx_spin", True):
        fx_cfg["spin_prob"] = 0.0
    return fx_cfg


def build_motion_blur_kernel(length, angle_deg):
    """Lineare Bewegungsunschaerfe als Kernel fuer cv2.filter2D."""
    length = max(3, int(length) | 1)
    if length % 2 == 0:
        length += 1
    k = np.zeros((length, length), np.float32)
    c = length // 2
    rad = np.deg2rad(float(angle_deg))
    dx, dy = np.cos(rad), np.sin(rad)
    for i in range(length):
        step = (i - c) / float(max(1, c))
        x = int(round(c + dx * step * c))
        y = int(round(c + dy * step * c))
        if 0 <= x < length and 0 <= y < length:
            k[y, x] += 1.0
    total = float(k.sum())
    if total <= 0:
        return np.full((length, length), 1.0 / (length * length), np.float32)
    return k / total


def motion_blur_frame(frame, length, angle_deg):
    if length < 3:
        return frame
    kernel = build_motion_blur_kernel(length, angle_deg)
    return cv2.filter2D(frame, -1, kernel, borderType=cv2.BORDER_REFLECT)


def radial_zoom_blur(frame, amount):
    """Radialer Zoom-Blur - sieht nach Geschwindigkeit aus, nicht nach Filter."""
    if amount <= 0.002:
        return frame
    h, w = frame.shape[:2]
    s = 1.0 + amount
    nh, nw = max(h, int(round(h * s))), max(w, int(round(w * s)))
    big = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    zoomed = big[y0: y0 + h, x0: x0 + w]
    if zoomed.shape[0] != h or zoomed.shape[1] != w:
        return frame
    a = min(0.8, amount * 1.25)
    return cv2.addWeighted(frame, 1.0 - a, zoomed, a, 0.0)


def build_grain_field(h, w, amount, seed):
    """
    Statisches Filmkorn-Feld.

    Wichtig: das Korn bleibt ueber die Frames gleich, um die
    Interframe-Kompression nicht zu zerstoeren.
    """
    if amount <= 0.0:
        return None
    rng = np.random.default_rng(seed)
    tile = rng.normal(0.0, 255.0 * amount, (256, 256)).astype(np.float32)
    reps_y = int(np.ceil(h / 256)) + 1
    reps_x = int(np.ceil(w / 256)) + 1
    field = np.tile(tile, (reps_y, reps_x))
    return np.ascontiguousarray(field[: h + 256, : w + 256])


def apply_film_grain(frame, field, frame_index=0):
    """Statisches Filmkorn anwenden."""
    if field is None:
        return frame
    h, w = frame.shape[:2]
    noise = field[:h, :w]
    if noise.shape[0] != h or noise.shape[1] != w:
        noise = np.resize(noise, (h, w))
    out = frame.astype(np.float32)
    out += noise[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def build_effect_plan(
    cut_idx, total_cuts, cut_global_start, kick_strength, is_drop_cut, cfg, intensity, rng
):
    """
    Legt fest, was EIN Cut bekommt - bewusst sparsam.

    Effekte landen auf musikalischen Positionen (Drop, Akzente) und nicht
    auf jedem Schnitt.
    """
    punch = cfg["punch"] * (0.55 + 0.45 * intensity)
    whip_px = cfg["whip_px"] * (0.55 + 0.45 * intensity)
    shake_px = cfg["shake_px"] * (0.55 + 0.45 * intensity)
    punch_dur = cfg["punch_dur"]

    plan = {
        "transform": "none",
        "amount": 0.0,
        "duration": 0.0,
        "angle": 0.0,
        "flash": 0.0,
        "shake": 0.0,
        "zoom_blur": 0.0,
        "blur_len": 0,
    }

    cadence = max(1, int(cfg.get("cadence", 1)))
    accent_gate = (cut_idx % cadence) == 0

    if whip_px > 0.0 and accent_gate and rng.random() < cfg["whip_prob"]:
        plan["transform"] = "whip_pan"
        plan["amount"] = whip_px
        plan["duration"] = min(0.16, punch_dur + 0.04)
        plan["angle"] = 0.0 if (cut_idx % 2 == 0) else 180.0
        plan["blur_len"] = 9
        return plan

    if is_drop_cut and cfg["zoom_blur_on_drop"]:
        plan["transform"] = "punch_in"
        plan["amount"] = max(punch * 1.4, 0.03)
        plan["duration"] = max(0.12, punch_dur * 0.8)
        plan["zoom_blur"] = 0.10
        plan["flash"] = min(0.5, max(0.10, kick_strength * 0.45))
        return plan

    accent = accent_gate and kick_strength >= 0.45
    if accent and punch > 0.0:
        plan["transform"] = "punch_in" if (cut_idx // 4) % 2 == 0 else "punch_out"
        plan["amount"] = punch * (0.75 + 0.35 * kick_strength)
        plan["duration"] = min(punch_dur, 0.45 * punch_dur + 0.4 * kick_strength * punch_dur)

    if cfg["flash_on_accent"] and accent and kick_strength >= 0.5:
        plan["flash"] = min(cfg["flash_max"], kick_strength * cfg["flash_max"])

    if cfg["shake_on_accent"] and accent and shake_px > 0.0 and kick_strength >= 0.75:
        plan["shake"] = shake_px * kick_strength

    return plan


def apply_frame_effects(
    frame,
    t,
    plan,
    tw,
    th,
    allow_vignette=False,
    vignette_mask=None,
    apply_cinematic_lut=False,
    grain_field=None,
    frame_index=0,
):
    """Wendet Effekt-Plan + Finishing (Vignette, LUT, Filmkorn) auf einen einzelnen RGB-Frame an."""
    punch_amt = plan["amount"]
    punch_dur = max(0.01, plan["duration"])
    whip_amt = plan["amount"] if plan["transform"] == "whip_pan" else 0.0
    whip_dur = max(0.01, plan["duration"])
    whip_angle = plan["angle"]
    flash_amt = plan["flash"]
    shake_amt = plan["shake"]
    zoom_blur_amt = plan["zoom_blur"]

    need_margin = whip_amt > 0.0 or punch_amt > 0.02 or shake_amt > 0.05
    margin_until = 0.0
    if need_margin:
        margin_until = max(
            punch_dur if punch_amt > 0.02 else 0.0,
            whip_dur if whip_amt > 0.0 else 0.0,
            0.10 if shake_amt > 0.05 else 0.0,
        )

    if need_margin and t < margin_until:
        margin = 1.0 + max(whip_amt * 1.6, punch_amt * 1.4, shake_amt / 60.0 + 0.02)
        if margin > 1.005:
            mw = max(tw, int(round(tw * margin)))
            mh = max(th, int(round(th * margin)))
            frame = cv2.resize(frame, (mw, mh), interpolation=cv2.INTER_LINEAR)
            xo = (mw - tw) // 2
            yo = (mh - th) // 2
            frame = frame[yo: yo + th, xo: xo + tw]
            if frame.shape[0] != th or frame.shape[1] != tw:
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)

    zoom = 1.0
    dx = 0.0
    dy = 0.0
    ang = 0.0

    if punch_amt > 0.0005 and t < punch_dur:
        prog = max(0.0, 1.0 - t / punch_dur)
        ease = prog * prog * (3.0 - 2.0 * prog)
        if plan["transform"] == "punch_out":
            zoom = 1.0 - (punch_amt * ease)
        else:
            zoom = 1.0 + (punch_amt * ease)

    if whip_amt > 0.0 and t < whip_dur:
        prog = max(0.0, 1.0 - t / whip_dur)
        ease = prog * prog * (3.0 - 2.0 * prog)
        sign = 1.0 if whip_angle == 0.0 else -1.0
        dx = sign * whip_amt * tw * ease

    if shake_amt > 0.05 and t < 0.10:
        decay = (max(0.0, 1.0 - t / 0.10)) ** 2.2
        dx += np.sin(t * 52.0) * shake_amt * decay
        dy += np.cos(t * 44.0) * shake_amt * 0.7 * decay

    if abs(zoom - 1.0) > 0.0008 or abs(dx) > 0.4 or abs(dy) > 0.4 or abs(ang) > 0.01:
        M = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), ang, zoom)
        M[0, 2] += dx
        M[1, 2] += dy
        frame = cv2.warpAffine(
            frame, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

    if whip_amt > 0.0 and 0.0 <= t < whip_dur:
        prog = max(0.0, 1.0 - t / whip_dur)
        blur_len = int(round(3 + 9 * prog))
        if blur_len >= 3:
            frame = motion_blur_frame(frame, blur_len, whip_angle)

    if zoom_blur_amt > 0.0 and t < 0.22:
        prog = max(0.0, 1.0 - t / 0.22)
        frame = radial_zoom_blur(frame, zoom_blur_amt * prog)

    if flash_amt > 0.0 and t < 0.05:
        prog = max(0.0, 1.0 - t / 0.05)
        gain = flash_amt * (prog ** 1.6)
        if gain > 0.004:
            frame = np.clip(
                frame.astype(np.float32) * (1.0 + gain * 1.6) + (255.0 * gain * 0.30),
                0,
                255,
            ).astype(np.uint8)

    if allow_vignette and vignette_mask is not None:
        frame = cv2.multiply(frame, vignette_mask, scale=1.0 / 255.0)

    if apply_cinematic_lut:
        frame = cv2.LUT(frame, CINEMATIC_LUT)

    if grain_field is not None:
        frame = apply_film_grain(frame, grain_field, frame_index)

    return frame


def prepare_spinning_token(overlay_img, tw, th, overlay_size_str, overlay_circular, overlay_opacity_val):
    """Laedt und bereitet das Spinning-Overlay-Token (RGBA PIL Image) + Positionen vor."""
    if "Groß" in overlay_size_str or "Gross" in overlay_size_str:
        token_ratio = 0.45
    elif "Mittel" in overlay_size_str:
        token_ratio = 0.30
    else:
        token_ratio = 0.20

    token_size = max(8, int(round(min(tw, th) * token_ratio)))
    margin_x = int(round(tw * 0.035))
    margin_y = int(round(th * 0.035))

    center_pos = ((tw - token_size) // 2, (th - token_size) // 2)
    corners = [
        (margin_x, margin_y),
        (tw - token_size - margin_x, margin_y),
        (tw - token_size - margin_x, th - token_size - margin_y),
        (margin_x, th - token_size - margin_y),
    ]

    prepared_token = None
    if overlay_img and os.path.exists(overlay_img):
        try:
            raw_ov = PIL.Image.open(overlay_img).convert("RGBA")
            if overlay_circular:
                min_dim = min(raw_ov.width, raw_ov.height)
                left = (raw_ov.width - min_dim) // 2
                top = (raw_ov.height - min_dim) // 2
                sq = raw_ov.crop((left, top, left + min_dim, top + min_dim)).resize(
                    (token_size, token_size), PIL.Image.LANCZOS
                )
                mask = PIL.Image.new("L", (token_size, token_size), 0)
                d = PIL.ImageDraw.Draw(mask)
                d.ellipse((3, 3, token_size - 3, token_size - 3), fill=255)
                prepared_token = PIL.Image.new("RGBA", (token_size, token_size), (0, 0, 0, 0))
                prepared_token.paste(sq, (0, 0), mask)
                d_out = PIL.ImageDraw.Draw(prepared_token)
                d_out.ellipse((3, 3, token_size - 3, token_size - 3), outline=(255, 255, 255, 220), width=3)
            else:
                prepared_token = raw_ov.resize((token_size, token_size), PIL.Image.LANCZOS)
            raw_ov.close()

            if overlay_opacity_val < 0.999 and prepared_token is not None:
                r_ch, g_ch, b_ch, a_ch = prepared_token.split()
                a_ch = a_ch.point(lambda p: int(p * overlay_opacity_val))
                prepared_token = PIL.Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
        except Exception as e:
            print(f"Overlay preparation error: {e}")
            prepared_token = None

    return prepared_token, center_pos, corners
