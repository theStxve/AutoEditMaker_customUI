"""Shared configuration, runtime compatibility patches, presets, and FFmpeg helpers."""

import os
import subprocess
import sys
import warnings

import cv2
import numpy as np
import PIL.Image
import pygame

warnings.filterwarnings("ignore")

# Ordner fuer Presets/Einstellungen: neben der .exe (gebaut) bzw. neben app.py.
FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN:
    APP_DIR = os.path.dirname(sys.executable)
else:
    # autoedit/config.py -> parent dir is the project root where app.py lives
    APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
AUDIO_EXTS = (".mp3", ".wav", ".ogg", ".aac", ".flac", ".m4a", ".opus")
PROJECT_EXTS = (".aep",)

# Kein aufblitzendes Konsolenfenster pro ffmpeg-Aufruf (Windows).
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_PATCHES_INSTALLED = False


def install_runtime_patches():
    """Install one-time Windows subprocess, Pillow, and MoviePy compatibility patches."""
    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return
    _PATCHES_INSTALLED = True

    if FROZEN:
        if sys.stdout is None or sys.stderr is None:
            try:
                _log = open(os.path.join(APP_DIR, "autoedit.log"), "a", encoding="utf-8", buffering=1)
            except Exception:
                _log = open(os.devnull, "w")
            if sys.stdout is None:
                sys.stdout = _log
            if sys.stderr is None:
                sys.stderr = _log
        os.environ.setdefault(
            "NUMBA_CACHE_DIR",
            os.path.join(os.environ.get("LOCALAPPDATA", APP_DIR), "AutoEditMaker", "numba_cache"),
        )

    if os.name == "nt":
        _orig_popen_init = subprocess.Popen.__init__

        def _popen_no_window(self, *args, **kwargs):
            if not kwargs.get("creationflags"):
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            _orig_popen_init(self, *args, **kwargs)

        subprocess.Popen.__init__ = _popen_no_window

    if not hasattr(PIL.Image, "ANTIALIAS"):
        try:
            PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS
        except AttributeError:
            PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

    import moviepy.video.io.ffmpeg_reader as ffr

    _orig_read_frame = ffr.FFMPEG_VideoReader.read_frame

    def _robust_read_frame(self):
        try:
            return _orig_read_frame(self)
        except IOError as e:
            if "failed to read the first frame" in str(e):
                try:
                    self.initialize(0.1)
                    self.pos = int(self.fps * 0.1 + 0.00001) + 1
                    return _orig_read_frame(self)
                except Exception:
                    pass
                w, h = self.size
                depth = getattr(self, "depth", 3)
                blank = np.zeros((h, w, depth), dtype="uint8")
                self.lastread = blank
                return blank
            raise

    ffr.FFMPEG_VideoReader.read_frame = _robust_read_frame

    import moviepy.video.fx.crop as mpy_crop

    def _safe_moviepy_crop(
        clip, x1=None, y1=None, x2=None, y2=None, width=None, height=None, x_center=None, y_center=None
    ):
        cw, ch = clip.size
        if width is not None and x1 is not None:
            x2 = x1 + width
        elif width is not None and x2 is not None:
            x1 = x2 - width
        if height is not None and y1 is not None:
            y2 = y1 + height
        elif height is not None and y2 is not None:
            y1 = y2 - height

        if x_center is not None and width is not None:
            x1 = x_center - width / 2.0
            x2 = x_center + width / 2.0
        if y_center is not None and height is not None:
            y1 = y_center - height / 2.0
            y2 = y_center + height / 2.0

        if x1 is None:
            x1 = 0
        if y1 is None:
            y1 = 0
        if x2 is None:
            x2 = cw
        if y2 is None:
            y2 = ch

        tw_req = int(round(x2 - x1)) if width is None else int(round(width))
        th_req = int(round(y2 - y1)) if height is None else int(round(height))
        tw_req = max(1, min(cw, tw_req))
        th_req = max(1, min(ch, th_req))

        ix1 = max(0, min(cw - tw_req, int(round(x1))))
        iy1 = max(0, min(ch - th_req, int(round(y1))))
        ix2 = ix1 + tw_req
        iy2 = iy1 + th_req

        newclip = clip.fl_image(lambda pic: pic[iy1:iy2, ix1:ix2], apply_to=["mask"])
        newclip.size = (tw_req, th_req)
        newclip.w = tw_req
        newclip.h = th_req
        return newclip

    mpy_crop.crop = _safe_moviepy_crop

    import moviepy.video.fx.resize as mpy_resize

    def _cv2_resizer(pic, newsize):
        lx, ly = max(1, int(round(newsize[0]))), max(1, int(round(newsize[1])))
        return cv2.resize(pic.astype(np.uint8), (lx, ly), interpolation=cv2.INTER_LINEAR)

    mpy_resize.resizer = _cv2_resizer


def _ffmpeg_tail(stderr_bytes, lines=8):
    """Die letzten Zeilen der ffmpeg-Ausgabe - dort steht der eigentliche Fehler."""
    try:
        text = (stderr_bytes or b"").decode("utf-8", errors="replace")
    except Exception:
        return ""
    rows = [r for r in text.strip().splitlines() if r.strip()]
    return "\n".join(rows[-lines:])


def run_ffmpeg(cmd):
    """ffmpeg ausfuehren; bei Fehler RuntimeError mit lesbarer Ursache."""
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg ist fehlgeschlagen:\n" + _ffmpeg_tail(res.stderr))
    return res


def get_mixer_sample_rate(default=44100):
    """Ermittelt die tatsaechliche Abtastrate von pygame.mixer (z. B. 44100 oder 48000 Hz)."""
    try:
        info = pygame.mixer.get_init()
        if info and info[0] and int(info[0]) > 0:
            return int(info[0])
    except Exception:
        pass
    return int(default)


def format_eta(seconds):
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m {seconds % 60:02d}s"


# =====================================================================
# Auswahl-Optionen (eine Quelle fuer UI, Presets und Normalisierung)
# =====================================================================
PACE_OPTIONS = ["1x (Jeder Takt)", "2x Schnell (Halber Takt)", "0.5x Entspannt (Doppel-Takt)"]
QUALITY_OPTIONS = [
    "High Quality (CRF 16 Studio)",
    "Maximal (CRF 14 Glasklar)",
    "Ultra-Fast (CRF 20 Schnell)",
]
RES_OPTIONS = [
    "Auto (Quell-Auflösung)",
    "1080p (Full HD)",
    "1440p (2K Ultra Sharp)",
    "Originalgröße der Dateien",
]
CLIP_AUDIO_OPTIONS = [
    "Stumm (100% Musik)",
    "Dezent 15% (Killsounds/SFX)",
    "Mittel 35% (Dialoge/SFX)",
]
PREROLL_OPTIONS = [
    "Aus (Edit startet am Drop)",
    "2 Beats davor",
    "4 Beats davor (1 Takt)",
    "8 Beats davor (2 Takte)",
    "16 Beats davor (4 Takte)",
    "32 Beats davor (8 Takte)",
]
CADENCE_OPTIONS = [
    "Jeder Cut (Maximal)",
    "Jeder 2. Cut (Sauberer Takt)",
    "Jeder 4. Cut (Nur Akzente)",
]
OVERLAY_CORNER_OPTIONS = [
    "Wechselt zum Takt (Animiert)",
    "In der Mitte (Zentriert)",
    "Oben Links",
    "Oben Rechts",
    "Unten Links",
    "Unten Rechts",
]
OVERLAY_SIZE_OPTIONS = [
    "Kompakt (20% - Dezent)",
    "Mittel (30% - Standard)",
    "Groß (45% - Fett & Dominant)",
]
BEST_MOMENT_OPTIONS = ["15s", "30s", "60s", "90s"]

EFFECT_SET_NAMES = [
    "CapCut Kinetic (Empfohlen)",
    "Cinematic (Zurückhaltend)",
    "Beat Edit (Dynamisch)",
    "Maximal (Volle Power)",
    "Keine Effekte (Clean Cut)",
]


def _match_option(value, options, keywords=None, default=None):
    """Bringt einen gespeicherten Wert auf eine aktuell gueltige Option."""
    if value in options:
        return value
    text = str(value or "").lower()
    for kw, opt in (keywords or []):
        if kw in text:
            return opt
    return default if default is not None else options[0]


def normalize_preset(data):
    """Validiert ein Preset-Dict; unbekannte Werte werden sinnvoll ersetzt."""
    if not isinstance(data, dict):
        return {}
    d = dict(data)
    if "pace" in d:
        d["pace"] = _match_option(
            d["pace"], PACE_OPTIONS, [("2x", PACE_OPTIONS[1]), ("0.5", PACE_OPTIONS[2])]
        )
    if "quality" in d:
        d["quality"] = _match_option(
            d["quality"],
            QUALITY_OPTIONS,
            [
                ("crf 14", QUALITY_OPTIONS[1]),
                ("maximal", QUALITY_OPTIONS[1]),
                ("ultra", QUALITY_OPTIONS[2]),
                ("crf 20", QUALITY_OPTIONS[2]),
            ],
        )
    if "resolution" in d:
        d["resolution"] = _match_option(
            d["resolution"],
            RES_OPTIONS,
            [
                ("auto", RES_OPTIONS[0]),
                ("1440", RES_OPTIONS[2]),
                ("1080", RES_OPTIONS[1]),
                ("original", RES_OPTIONS[3]),
            ],
        )
    if "clip_audio" in d:
        d["clip_audio"] = _match_option(
            d["clip_audio"],
            CLIP_AUDIO_OPTIONS,
            [("15", CLIP_AUDIO_OPTIONS[1]), ("35", CLIP_AUDIO_OPTIONS[2])],
        )
    if "preroll" in d:
        d["preroll"] = _match_option(
            d["preroll"],
            PREROLL_OPTIONS,
            [
                ("32", PREROLL_OPTIONS[5]),
                ("16", PREROLL_OPTIONS[4]),
                ("8 ", PREROLL_OPTIONS[3]),
                ("4 ", PREROLL_OPTIONS[2]),
                ("2 ", PREROLL_OPTIONS[1]),
                ("aus", PREROLL_OPTIONS[0]),
            ],
        )
    if "fx_cadence" in d:
        d["fx_cadence"] = _match_option(
            d["fx_cadence"],
            CADENCE_OPTIONS,
            [
                ("4.", CADENCE_OPTIONS[2]),
                ("2.", CADENCE_OPTIONS[1]),
                ("jeder cut", CADENCE_OPTIONS[0]),
            ],
            default=CADENCE_OPTIONS[1],
        )
    if "effect_set" in d:
        d["effect_set"] = _match_option(
            d["effect_set"],
            EFFECT_SET_NAMES,
            [
                ("keine", "Keine Effekte (Clean Cut)"),
                ("cinematic", "Cinematic (Zurückhaltend)"),
                ("maximal", "Maximal (Volle Power)"),
                ("beat", "Beat Edit (Dynamisch)"),
            ],
            default="CapCut Kinetic (Empfohlen)",
        )
    if "overlay_corner" in d:
        d["overlay_corner"] = _match_option(
            d["overlay_corner"],
            OVERLAY_CORNER_OPTIONS,
            [("wechsel", OVERLAY_CORNER_OPTIONS[0]), ("mitte", OVERLAY_CORNER_OPTIONS[1])],
        )
    if "overlay_size" in d:
        d["overlay_size"] = _match_option(
            d["overlay_size"],
            OVERLAY_SIZE_OPTIONS,
            [
                ("kompakt", OVERLAY_SIZE_OPTIONS[0]),
                ("20%", OVERLAY_SIZE_OPTIONS[0]),
                ("mittel", OVERLAY_SIZE_OPTIONS[1]),
                ("30%", OVERLAY_SIZE_OPTIONS[1]),
                ("gro", OVERLAY_SIZE_OPTIONS[2]),
                ("45%", OVERLAY_SIZE_OPTIONS[2]),
            ],
            default=OVERLAY_SIZE_OPTIONS[1],
        )
    if d.get("overlay_start_mode") not in (None, "start", "drop", "custom"):
        d["overlay_start_mode"] = "drop"
    if d.get("mode") not in (None, "auto", "onsets", "manual"):
        d["mode"] = "auto"
    if d.get("orientation") not in (None, "original", "portrait", "landscape"):
        d["orientation"] = "portrait"
    if d.get("scale_mode") not in (None, "fit", "fill"):
        d["scale_mode"] = "fill"
    if "fps" in d:
        try:
            d["fps"] = 30 if int(d["fps"]) <= 30 else 60
        except Exception:
            d["fps"] = 60
    return d


def _preset(**kw):
    base = {
        "mode": "auto",
        "pace": PACE_OPTIONS[0],
        "orientation": "portrait",
        "scale_mode": "fill",
        "fps": 60,
        "quality": QUALITY_OPTIONS[0],
        "resolution": RES_OPTIONS[0],
        "clip_audio": CLIP_AUDIO_OPTIONS[0],
        "fade_out": True,
        "auto_loudness": True,
        "snap_jitter": True,
        "ai_reframe": False,
        "preroll": PREROLL_OPTIONS[3],
        "effect_set": "CapCut Kinetic (Empfohlen)",
        "fx_cadence": CADENCE_OPTIONS[1],
        "fx_intensity": 100,
        "fx_shake": True,
        "fx_bloom_flash": True,
        "fx_punch_zoom": True,
        "fx_speedramp": True,
        "fx_zoom_blur": True,
        "fx_cinematic_lut": True,
        "fx_vignette": True,
        "fx_grain": True,
        "fx_collage": True,
        "fx_spin": True,
        "enable_overlay": False,
        "overlay_corner": OVERLAY_CORNER_OPTIONS[1],
        "overlay_size": OVERLAY_SIZE_OPTIONS[1],
        "overlay_speed": 1.2,
        "overlay_opacity": 100,
        "overlay_start_mode": "drop",
        "overlay_circle": True,
    }
    base.update(kw)
    return base


DEFAULT_PRESETS = {
    "TikTok Montage / Beat Drop": _preset(
        fx_intensity=130,
        overlay_size=OVERLAY_SIZE_OPTIONS[2],
        overlay_speed=1.8,
    ),
    "Velocity / Action Edit": _preset(
        mode="onsets",
        pace=PACE_OPTIONS[1],
        clip_audio=CLIP_AUDIO_OPTIONS[1],
        preroll=PREROLL_OPTIONS[2],
        effect_set="Beat Edit (Dynamisch)",
        fx_cadence=CADENCE_OPTIONS[0],
        overlay_corner=OVERLAY_CORNER_OPTIONS[0],
    ),
    "Cinematic Flow & Aesthetic": _preset(
        orientation="landscape",
        quality=QUALITY_OPTIONS[1],
        preroll=PREROLL_OPTIONS[4],
        effect_set="Cinematic (Zurückhaltend)",
        fx_intensity=70,
        fx_shake=False,
        fx_punch_zoom=False,
        fx_speedramp=False,
        fx_spin=False,
        overlay_corner="Oben Rechts",
        overlay_size=OVERLAY_SIZE_OPTIONS[0],
        overlay_speed=1.0,
        overlay_opacity=85,
        overlay_start_mode="start",
    ),
    "Clean & Minimal (Pure Cuts)": _preset(
        preroll=PREROLL_OPTIONS[0],
        effect_set="Keine Effekte (Clean Cut)",
        fx_cadence=CADENCE_OPTIONS[2],
        fx_intensity=40,
        fx_shake=False,
        fx_bloom_flash=False,
        fx_punch_zoom=False,
        fx_speedramp=False,
        fx_zoom_blur=False,
        fx_cinematic_lut=False,
        fx_vignette=False,
        fx_grain=False,
        fx_collage=False,
        fx_spin=False,
        overlay_start_mode="start",
    ),
}
