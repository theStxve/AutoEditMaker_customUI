"""Main application window, project/preset management, waveform UI, async audio preview, and export workflows."""

import atexit
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from tkinter import Canvas, filedialog, messagebox

import customtkinter as ctk
import imageio_ffmpeg
import librosa
from moviepy.editor import AudioFileClip, VideoFileClip
import numpy as np
import pygame

from autoedit.audio_analysis import (
    ai_detect_beat_drop,
    ai_find_best_moment,
    ai_find_drop_candidates,
    analyze_cuts_for_range,
)
from autoedit.config import (
    APP_DIR,
    AUDIO_EXTS,
    CADENCE_OPTIONS,
    CLIP_AUDIO_OPTIONS,
    DEFAULT_PRESETS,
    IMAGE_EXTS,
    OVERLAY_CORNER_OPTIONS,
    OVERLAY_SIZE_OPTIONS,
    PACE_OPTIONS,
    PREROLL_OPTIONS,
    PROJECT_EXTS,
    QUALITY_OPTIONS,
    RES_OPTIONS,
    VIDEO_EXTS,
    _NO_WINDOW,
    _preset,
    format_eta,
    get_mixer_sample_rate,
    install_runtime_patches,
    normalize_preset,
)
from autoedit.edl_export import export_timeline
from autoedit.effects_engine import EFFECT_SETS
from autoedit.manual_review_ui import ManualReviewMixin
from autoedit.render_pipeline import (
    ImageCache,
    execute_render_pipeline,
    probe_media_info,
    resolve_target_resolution,
)

install_runtime_patches()

# Drag & Drop ist optional: ohne tkinterdnd2 laeuft alles wie gehabt.
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    _DND_AVAILABLE = True
except Exception:
    TkinterDnD = None
    DND_FILES = None
    _DND_AVAILABLE = False

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

_APP_BASES = (ctk.CTk, TkinterDnD.DnDWrapper) if _DND_AVAILABLE else (ctk.CTk,)


def start_pygame_fallback_playback(music_mod, audio_path, start_t):
    """
    Startet Pygame-Fallback-Wiedergabe in korrekter Reihenfolge:
    erst play(), dann (falls noetig) set_pos() nach play().

    Rueckgabe: (effective_start_t, seek_ok)
    """
    start_t = max(0.0, float(start_t or 0.0))
    music_mod.load(audio_path)

    if start_t <= 0.01:
        music_mod.play()
        return 0.0, True

    # Bevorzugt play(start=start_t) direkt (funktioniert fuer MP3/OGG/FLAC in SDL_mixer)
    try:
        music_mod.play(start=start_t)
        return start_t, True
    except Exception:
        pass

    # Fallback: erst play(), DANACH set_pos() (vor play() wird set_pos von Pygame ignoriert)
    music_mod.play()
    try:
        music_mod.set_pos(start_t)
        return start_t, True
    except Exception:
        return 0.0, False


class EditMakerApp(ManualReviewMixin, *_APP_BASES):
    def __init__(self):
        super().__init__()

        self.title("Auto Beat-Sync Edit Maker (Pro Studio Edition)")

        self.dnd_enabled = False
        if _DND_AVAILABLE:
            try:
                self.TkdndVersion = TkinterDnD._require(self)
                self.dnd_enabled = True
            except Exception as e:
                print(f"[Drag & Drop] nicht verfuegbar: {e}")

        self.video_paths = []
        self.audio_path = None
        self.audio_duration = 0.0
        self.is_preview_playing = False
        self._audio_preview_loading = False
        self._audio_preview_req_id = 0
        self._preview_check_job = None
        self._closing = False

        self.manual_times = []
        self.manual_cuts = []
        self.manual_cuts_audio = None
        self.manual_cuts_range = None
        self.manual_cuts_info = {}
        self.manual_review_source = None
        self.is_cancelled = False
        self.last_rendered_path = None
        self.overlay_img_path = None
        self.source_image_cache = ImageCache(max_entries=32, max_bytes=256 * 1024 * 1024)
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.current_preview_file = None

        self._active_temp_dirs = set()
        self._temp_dirs_lock = threading.Lock()
        atexit.register(self.cleanup_all_temp_dirs)

        self.undo_stack = []
        self.redo_stack = []
        self._suspend_history = False
        self._history_job = None

        self.render_finished = threading.Event()
        self.render_finished.set()

        self.wave_analysis_running = False
        self._done_win = None
        self._fx_preview_win = None

        self.presets_file = os.path.join(APP_DIR, "presets.json")
        self.all_presets = self._load_presets_from_disk()
        self.app_settings_file = os.path.join(APP_DIR, "app_settings.json")
        self.app_settings = self._load_app_settings()

        self.batch_running = False
        self._media_info_cache = {}

        self.audio_ok = True
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(16)
        except Exception as e:
            self.audio_ok = False
            print(f"[Audio] pygame.mixer nicht verfuegbar: {e}")

        self._ui_queue = queue.Queue()
        self._build_ui()
        self._last_state = self.capture_full_state()
        self._register_history_traces()
        self._bind_shortcuts()
        self._setup_drag_and_drop()
        self.after(40, self._drain_ui_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)

    # =====================================================================
    # Temp-Ordner-Verwaltung (verhindert Leaks beim Beenden)
    # =====================================================================
    def register_temp_dir(self, path):
        if not path:
            return
        with self._temp_dirs_lock:
            self._active_temp_dirs.add(path)

    def cleanup_temp_dir(self, path):
        if not path:
            return
        with self._temp_dirs_lock:
            self._active_temp_dirs.discard(path)
        shutil.rmtree(path, ignore_errors=True)

    def cleanup_all_temp_dirs(self):
        with self._temp_dirs_lock:
            dirs = list(self._active_temp_dirs)
            self._active_temp_dirs.clear()
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)

    # =====================================================================
    # Presets & App-Einstellungen
    # =====================================================================
    def _load_presets_from_disk(self):
        presets = {k: dict(v) for k, v in DEFAULT_PRESETS.items()}
        if os.path.exists(self.presets_file):
            try:
                with open(self.presets_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for name, values in data.items():
                        if not isinstance(values, dict):
                            continue
                        merged = dict(DEFAULT_PRESETS.get(name) or _preset())
                        merged.update(values)
                        presets[name] = normalize_preset(merged)
            except Exception as e:
                print(f"Fehler beim Laden von presets.json: {e}")
        else:
            try:
                with open(self.presets_file, "w", encoding="utf-8") as f:
                    json.dump(presets, f, indent=4, ensure_ascii=False)
            except Exception:
                pass
        return presets

    def _save_presets_to_disk(self):
        try:
            with open(self.presets_file, "w", encoding="utf-8") as f:
                json.dump(self.all_presets, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Fehler beim Speichern von presets.json: {e}")

    def _load_app_settings(self):
        defaults = {
            "manual_latency_ms": 70.0,
            "last_media_dir": "",
            "last_audio_dir": "",
            "last_output_dir": "",
            "last_project_dir": "",
        }
        try:
            if os.path.exists(self.app_settings_file):
                with open(self.app_settings_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    defaults.update({k: v for k, v in data.items() if k in defaults})
        except Exception as e:
            print(f"Fehler beim Laden von app_settings.json: {e}")
        return defaults

    def _save_app_settings(self):
        try:
            with open(self.app_settings_file, "w", encoding="utf-8") as f:
                json.dump(self.app_settings, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Fehler beim Speichern von app_settings.json: {e}")

    def get_manual_latency_ms(self):
        try:
            return float(self.app_settings.get("manual_latency_ms", 70.0))
        except Exception:
            return 70.0

    def set_manual_latency_ms(self, value_ms):
        self.app_settings["manual_latency_ms"] = float(max(0.0, min(600.0, value_ms)))
        self._save_app_settings()

    def _last_dir(self, key):
        d = self.app_settings.get(key) or ""
        return d if d and os.path.isdir(d) else ""

    def _remember_dir(self, key, path):
        if not path:
            return
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if folder and self.app_settings.get(key) != folder:
            self.app_settings[key] = folder
            self._save_app_settings()

    def _suggest_output_name(self, suffix=""):
        base = "edit"
        if self.audio_path:
            base = os.path.splitext(os.path.basename(self.audio_path))[0][:40].strip() or "edit"
        return f"{base}_edit{suffix}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"

    def _ask_output_path(self, title, suffix=""):
        initial_dir = self._last_dir("last_output_dir") or (
            os.path.dirname(self.audio_path) if self.audio_path else ""
        )
        path = filedialog.asksaveasfilename(
            title=title,
            initialdir=initial_dir or None,
            initialfile=self._suggest_output_name(suffix),
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4")],
        )
        if path:
            self._remember_dir("last_output_dir", path)
        return path

    # =====================================================================
    # Shortcuts, Drag & Drop, Fenster
    # =====================================================================
    def _window_scaling(self, win=None):
        try:
            return float(ctk.ScalingTracker.get_window_scaling(win or self)) or 1.0
        except Exception:
            return 1.0

    def _fit_main_window(self):
        """Hauptfenster an den Bildschirm anpassen (auch bei 125/150 % Skalierung)."""
        scale = self._window_scaling()
        screen_w = self.winfo_screenwidth() / scale
        screen_h = self.winfo_screenheight() / scale
        w = int(min(1460, screen_w * 0.94))
        h = int(min(940, screen_h * 0.88))
        self.minsize(min(1000, w), min(640, h))
        x = int(max(0, (self.winfo_screenwidth() - w * scale) / 2))
        y = int(max(0, (self.winfo_screenheight() - h * scale) / 2 - 20 * scale))
        self.geometry(f"{w}x{h}+{x}+{y}")
        if screen_w < 1100 or screen_h < 700:
            try:
                self.state("zoomed")
            except Exception:
                pass

    def _bind_shortcuts(self):
        def guard(fn):
            def _handler(event=None):
                fn()
                return "break"

            return _handler

        self.bind("<Control-z>", guard(self.undo_action))
        self.bind("<Control-y>", guard(self.redo_action))
        self.bind("<Control-Z>", guard(self.redo_action))
        self.bind("<Control-s>", guard(self.save_project))
        self.bind("<Control-o>", guard(self.load_project))
        self.bind("<Control-Return>", guard(self.start_generation))
        self.bind("<Control-p>", guard(self.toggle_audio_preview))

    def _setup_drag_and_drop(self):
        if not self.dnd_enabled:
            return
        targets = [self, self.media_list_frame, self.wave_canvas, self.column_left, self.column_right]
        for widget in targets:
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_files_dropped)
            except Exception as e:
                print(f"[Drag & Drop] Ziel nicht registrierbar: {e}")

    def _on_files_dropped(self, event):
        try:
            paths = list(self.tk.splitlist(event.data))
        except Exception:
            paths = [event.data]
        self.handle_dropped_paths(paths)
        return getattr(event, "action", None)

    def handle_dropped_paths(self, paths):
        """Dateien sortieren: Videos/Bilder -> Medien, Audio -> Song, .aep -> Projekt."""
        media, audio, project = [], None, None
        for p in paths:
            if os.path.isdir(p):
                for name in sorted(os.listdir(p)):
                    full = os.path.join(p, name)
                    if os.path.splitext(name)[1].lower() in VIDEO_EXTS + IMAGE_EXTS:
                        media.append(full)
                continue
            ext = os.path.splitext(p)[1].lower()
            if ext in VIDEO_EXTS + IMAGE_EXTS:
                media.append(p)
            elif ext in AUDIO_EXTS and audio is None:
                audio = p
            elif ext in PROJECT_EXTS and project is None:
                project = p
        if project:
            self.load_project(project)
            return
        if media:
            self.add_media_paths(media)
        if audio:
            self._flush_history()
            if self.load_audio_into_ui(audio):
                self.note_change()
        if not media and not audio:
            self.set_status("Keine passenden Dateien im Drop (Video, Bild, Audio oder .aep).", None)

    def _on_app_close(self):
        self._closing = True
        self.is_cancelled = True
        self.stop_audio_preview()
        try:
            if self.audio_ok:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
                pygame.mixer.stop()
        except Exception:
            pass
        if getattr(self, "current_preview_file", None):
            try:
                os.remove(self.current_preview_file)
            except Exception:
                pass
            self.current_preview_file = None
        self.source_image_cache.clear()
        self.cleanup_all_temp_dirs()
        self.destroy()

    # =====================================================================
    # UI Building
    # =====================================================================
    def _build_ui(self):
        self._fit_main_window()

        self.root_container = ctk.CTkFrame(self, fg_color="transparent")
        self.root_container.pack(fill="both", expand=True, padx=14, pady=(12, 10))

        self._build_header(self.root_container)
        self._build_profile_bar(self.root_container)

        body = ctk.CTkFrame(self.root_container, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1, uniform="cols")
        body.grid_columnconfigure(1, weight=1, uniform="cols")
        body.grid_rowconfigure(0, weight=1)

        self.column_left = ctk.CTkScrollableFrame(
            body, corner_radius=12, scrollbar_button_color="#334155", fg_color="#0f172a"
        )
        self.column_left.grid(row=0, column=0, sticky="nsew", padx=(0, 7))

        self.column_right = ctk.CTkScrollableFrame(
            body, corner_radius=12, scrollbar_button_color="#334155", fg_color="#0f172a"
        )
        self.column_right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))

        self._build_media_section(self.column_left)
        self._build_audio_section(self.column_left)
        self._build_sync_section(self.column_left)
        self._build_format_section(self.column_left)

        self._build_audio_mix_section(self.column_right)
        self._build_effects_section(self.column_right)
        self._build_overlay_section(self.column_right)

        self._build_footer(self.root_container)

    def _build_header(self, parent):
        header = ctk.CTkFrame(parent, corner_radius=12, fg_color="#111c33")
        header.pack(fill="x", pady=(0, 9))

        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left", padx=16, pady=10)

        ctk.CTkLabel(left, text="Auto Beat-Sync Edit Maker", font=("Arial", 22, "bold")).pack(anchor="w")

        ctk.CTkLabel(
            left,
            text="Clips + Song rein  ->  Bereich waehlen  ->  Rendern."
            + ("  Dateien einfach ins Fenster ziehen." if self.dnd_enabled else ""),
            text_color="#38bdf8",
            font=("Arial", 11),
        ).pack(anchor="w")

        right = ctk.CTkFrame(header, fg_color="transparent")
        right.pack(side="right", padx=16, pady=10)

        ctk.CTkLabel(
            right,
            text="Strg+Z / Strg+Y  |  Strg+S Projekt  |  Strg+Enter Rendern",
            font=("Arial", 10),
            text_color="#94a3b8",
        ).pack(anchor="e", pady=(0, 3))

        hist_row = ctk.CTkFrame(right, fg_color="transparent")
        hist_row.pack(anchor="e")

        self.btn_undo = ctk.CTkButton(
            hist_row,
            text="Undo",
            command=self.undo_action,
            width=80,
            height=28,
            fg_color="#334155",
            hover_color="#475569",
        )
        self.btn_undo.pack(side="left", padx=3)

        self.btn_redo = ctk.CTkButton(
            hist_row,
            text="Redo",
            command=self.redo_action,
            width=80,
            height=28,
            fg_color="#334155",
            hover_color="#475569",
        )
        self.btn_redo.pack(side="left", padx=3)

    def _build_profile_bar(self, parent):
        profile_frame = ctk.CTkFrame(parent, corner_radius=12, fg_color="#111c33")
        profile_frame.pack(fill="x", pady=(0, 9))

        row = ctk.CTkFrame(profile_frame, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=8)

        ctk.CTkLabel(row, text="Profil", font=("Arial", 13, "bold")).pack(side="left", padx=(0, 8))

        self.preset_names = list(self.all_presets.keys())
        self.profile_var = ctk.StringVar(value="Profil wählen...")
        self.combo_profile = ctk.CTkOptionMenu(
            row,
            values=self.preset_names,
            variable=self.profile_var,
            command=self.on_profile_selected,
            width=260,
            dynamic_resizing=False,
        )
        self.combo_profile.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row, text="Projekt", font=("Arial", 13, "bold")).pack(side="left", padx=(22, 8))

        self.btn_save_project = ctk.CTkButton(
            row,
            text="Speichern",
            command=self.save_project,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            width=110,
            height=30,
        )
        self.btn_save_project.pack(side="left", padx=3)

        self.btn_load_project = ctk.CTkButton(
            row,
            text="Laden",
            command=self.load_project,
            fg_color="#1f6f8a",
            hover_color="#165266",
            width=90,
            height=30,
        )
        self.btn_load_project.pack(side="left", padx=3)

        ctk.CTkLabel(row, text="Preset", font=("Arial", 13, "bold")).pack(side="left", padx=(22, 8))

        self.btn_save_profile = ctk.CTkButton(
            row,
            text="Speichern",
            command=self.save_current_as_profile,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            width=110,
            height=30,
        )
        self.btn_save_profile.pack(side="left", padx=3)

        self.btn_load_json = ctk.CTkButton(
            row,
            text="JSON laden",
            command=self.import_profile_json,
            fg_color="#2b719e",
            hover_color="#1f5375",
            width=100,
            height=30,
        )
        self.btn_load_json.pack(side="left", padx=3)

        self.btn_export_json = ctk.CTkButton(
            row,
            text="Export",
            command=self.export_profile_json,
            fg_color="#444444",
            hover_color="#555555",
            width=80,
            height=30,
        )
        self.btn_export_json.pack(side="left", padx=3)

        self.btn_delete_prof = ctk.CTkButton(
            row,
            text="Loeschen",
            command=self.delete_current_profile,
            fg_color="#8b1e1e",
            hover_color="#631414",
            width=90,
            height=30,
        )
        self.btn_delete_prof.pack(side="left", padx=3)

    def _build_media_section(self, parent):
        media_frame = ctk.CTkFrame(parent, corner_radius=12)
        media_frame.pack(fill="x", pady=(0, 9))

        header_media = ctk.CTkFrame(media_frame, fg_color="transparent")
        header_media.pack(fill="x", padx=14, pady=(10, 2))

        ctk.CTkLabel(header_media, text="1. Medien (Videos & Bilder)", font=("Arial", 14, "bold")).pack(side="left")
        self.lbl_videos_count = ctk.CTkLabel(header_media, text="0 Dateien ausgewählt", text_color="gray")
        self.lbl_videos_count.pack(side="right")

        btn_row_media = ctk.CTkFrame(media_frame, fg_color="transparent")
        btn_row_media.pack(fill="x", padx=14, pady=4)

        self.btn_select_videos = ctk.CTkButton(
            btn_row_media, text="Clips / Bilder wählen", command=self.select_videos, width=170, height=32
        )
        self.btn_select_videos.pack(side="left", padx=(0, 8))

        self.btn_clear_videos = ctk.CTkButton(
            btn_row_media,
            text="Zurücksetzen",
            command=self.clear_videos,
            fg_color="#444444",
            hover_color="#555555",
            width=110,
            height=32,
        )
        self.btn_clear_videos.pack(side="left", padx=(0, 10))

        self.shuffle_var = ctk.BooleanVar(value=True)
        self.chk_shuffle = ctk.CTkCheckBox(btn_row_media, text="Zufällige Reihenfolge", variable=self.shuffle_var)
        self.chk_shuffle.pack(side="left", padx=5)

        self.media_list_frame = ctk.CTkScrollableFrame(media_frame, height=120, fg_color="#0b1220", corner_radius=8)
        self.media_list_frame.pack(fill="x", padx=14, pady=(2, 10))
        self._media_rows = []
        self._update_media_listbox()

    def _build_audio_section(self, parent):
        audio_frame = ctk.CTkFrame(parent, corner_radius=12)
        audio_frame.pack(fill="x", pady=(0, 9))

        header_audio = ctk.CTkFrame(audio_frame, fg_color="transparent")
        header_audio.pack(fill="x", padx=14, pady=(10, 2))

        ctk.CTkLabel(header_audio, text="2. Musik (Beat & Song)", font=("Arial", 14, "bold")).pack(side="left")
        self.lbl_audio_status = ctk.CTkLabel(header_audio, text="Kein Song gewählt", text_color="gray")
        self.lbl_audio_status.pack(side="right")

        btn_row_audio = ctk.CTkFrame(audio_frame, fg_color="transparent")
        btn_row_audio.pack(fill="x", padx=14, pady=4)

        self.btn_select_audio = ctk.CTkButton(
            btn_row_audio, text="Song auswählen", command=self.select_audio, width=160, height=32
        )
        self.btn_select_audio.pack(side="left", padx=(0, 8))

        self.btn_audio_preview = ctk.CTkButton(
            btn_row_audio,
            text="Vorhören",
            command=self.toggle_audio_preview,
            fg_color="#2b719e",
            hover_color="#1f5375",
            width=120,
            height=32,
            state="disabled",
        )
        self.btn_audio_preview.pack(side="left", padx=5)

        slider_frame = ctk.CTkFrame(audio_frame, fg_color="transparent")
        slider_frame.pack(fill="x", padx=14, pady=(4, 4))

        start_row = ctk.CTkFrame(slider_frame, fg_color="transparent")
        start_row.pack(fill="x", pady=2)
        self.lbl_start = ctk.CTkLabel(start_row, text="Start: 0.0s", width=90, anchor="w", font=("Arial", 12))
        self.lbl_start.pack(side="left")
        self.slider_start = ctk.CTkSlider(start_row, from_=0, to=100, command=self.update_start_lbl)
        self.slider_start.set(0)
        self.slider_start.pack(side="right", fill="x", expand=True, padx=5)

        end_row = ctk.CTkFrame(slider_frame, fg_color="transparent")
        end_row.pack(fill="x", pady=2)
        self.lbl_end = ctk.CTkLabel(end_row, text="Ende: 0.0s", width=90, anchor="w", font=("Arial", 12))
        self.lbl_end.pack(side="left")
        self.slider_end = ctk.CTkSlider(end_row, from_=0, to=100, command=self.update_end_lbl)
        self.slider_end.set(0)
        self.slider_end.pack(side="right", fill="x", expand=True, padx=5)

        waveform_wrap = ctk.CTkFrame(audio_frame, fg_color="transparent")
        waveform_wrap.pack(fill="x", padx=14, pady=(2, 4))

        hint_row = ctk.CTkFrame(waveform_wrap, fg_color="transparent")
        hint_row.pack(fill="x")

        self.lbl_waveform_hint = ctk.CTkLabel(
            hint_row,
            text="Links: Start | Rechts: Ende | Mausrad: Zoom | Mitte: Verschieben",
            font=("Arial", 10),
            text_color="#94a3b8",
        )
        self.lbl_waveform_hint.pack(side="left")

        self.lbl_playback_time = ctk.CTkLabel(hint_row, text="", font=("Consolas", 10, "bold"), text_color="#facc15")
        self.lbl_playback_time.pack(side="right")

        self.wave_canvas = Canvas(
            waveform_wrap,
            height=int(96 * self._window_scaling()),
            bg="#0b1220",
            highlightthickness=1,
            highlightbackground="#1e293b",
            cursor="hand2",
        )
        self.wave_canvas.pack(fill="x", pady=(2, 8))
        self.wave_canvas.bind("<Configure>", lambda e: self.draw_waveform())
        self.wave_canvas.bind("<Button-1>", self.on_waveform_click)
        self.wave_canvas.bind("<Button-3>", self.on_waveform_right_click)
        self.wave_canvas.bind("<MouseWheel>", self.on_waveform_wheel)
        self.wave_canvas.bind("<ButtonPress-2>", self.on_waveform_pan_start)
        self.wave_canvas.bind("<B2-Motion>", self.on_waveform_pan)
        self.wave_canvas.bind("<Double-Button-1>", self.on_waveform_reset_view)
        self.wave_env = None
        self.wave_hop = 0.0
        self.wave_beats = []
        self.wave_drop = 0.0
        self.wave_playhead = None
        self.wave_view = (0.0, 1.0)
        self._pan_last_x = 0
        self.drop_candidates = []
        self.drop_scan_offset = 0.0
        self._candidate_win = None

    def _build_sync_section(self, parent):
        sync_frame = ctk.CTkFrame(parent, corner_radius=12)
        sync_frame.pack(fill="x", pady=(0, 9))

        ctk.CTkLabel(sync_frame, text="3. Beat-Sync & Multi-Band Timing", font=("Arial", 14, "bold")).pack(
            anchor="w", padx=14, pady=(10, 3)
        )

        mode_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        mode_row.pack(fill="x", padx=14, pady=2)

        self.mode_var = ctk.StringVar(value="auto")
        ctk.CTkRadioButton(mode_row, text="Auto Takt (Kick & Snare)", variable=self.mode_var, value="auto").pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkRadioButton(mode_row, text="Dynamisch (Alle Onsets)", variable=self.mode_var, value="onsets").pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkRadioButton(mode_row, text="Manuell (Takt-Magnet)", variable=self.mode_var, value="manual").pack(
            side="left"
        )

        pace_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        pace_row.pack(fill="x", padx=14, pady=2)

        ctk.CTkLabel(pace_row, text="Schnitt-Tempo:").pack(side="left", padx=(0, 8))
        self.pace_var = ctk.StringVar(value=PACE_OPTIONS[0])
        self.combo_pace = ctk.CTkOptionMenu(pace_row, values=PACE_OPTIONS, variable=self.pace_var, width=200)
        self.combo_pace.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(pace_row, text="Framerate:").pack(side="left", padx=(0, 6))
        self.fps_var = ctk.IntVar(value=60)
        ctk.CTkRadioButton(pace_row, text="60", variable=self.fps_var, value=60).pack(side="left", padx=(0, 8))
        ctk.CTkRadioButton(pace_row, text="30", variable=self.fps_var, value=30).pack(side="left")

        opt_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        opt_row.pack(fill="x", padx=14, pady=(2, 4))

        self.ai_audio_analysis_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            opt_row, text="KI-Struktur (ML-Cluster)", variable=self.ai_audio_analysis_var, font=("Arial", 11)
        ).pack(side="left", padx=(0, 16))

        self.snap_jitter_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(opt_row, text="Jitter-Korrektur", variable=self.snap_jitter_var, font=("Arial", 11)).pack(
            side="left"
        )

        preroll_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        preroll_row.pack(fill="x", padx=14, pady=2)

        ctk.CTkLabel(preroll_row, text="Drop-Pre-Roll / Intro:").pack(side="left", padx=(0, 8))
        self.preroll_var = ctk.StringVar(value=PREROLL_OPTIONS[4])
        ctk.CTkOptionMenu(preroll_row, values=PREROLL_OPTIONS, variable=self.preroll_var, width=215).pack(side="left")
        ctk.CTkLabel(preroll_row, text="nur Auto/Dynamisch", font=("Arial", 10), text_color="#64748b").pack(
            side="left", padx=(8, 0)
        )

        cuts_frame = ctk.CTkFrame(sync_frame, fg_color="#0d1526", corner_radius=8)
        cuts_frame.pack(fill="x", padx=14, pady=(8, 4))

        cuts_row = ctk.CTkFrame(cuts_frame, fg_color="transparent")
        cuts_row.pack(fill="x", padx=10, pady=(8, 2))

        ctk.CTkLabel(cuts_row, text="Manuelle Cuts", font=("Arial", 12, "bold")).pack(side="left", padx=(0, 10))

        self.use_manual_cuts_var = ctk.BooleanVar(value=False)
        self.chk_manual_cuts = ctk.CTkCheckBox(
            cuts_row,
            text="Beim Rendern verwenden",
            variable=self.use_manual_cuts_var,
            font=("Arial", 11),
            command=self._on_manual_cuts_toggle,
        )
        self.chk_manual_cuts.pack(side="left", padx=(0, 10))

        cuts_btn_row = ctk.CTkFrame(cuts_frame, fg_color="transparent")
        cuts_btn_row.pack(fill="x", padx=10, pady=(4, 2))

        self.btn_record = ctk.CTkButton(
            cuts_btn_row,
            text="Jetzt aufnehmen",
            command=self.start_manual_recording,
            fg_color="#b45309",
            hover_color="#92400e",
            width=130,
            height=30,
        )
        self.btn_record.pack(side="left", padx=(0, 6))

        self.btn_manual_cuts_view = ctk.CTkButton(
            cuts_btn_row,
            text="Cuts ansehen",
            command=self.open_saved_cuts_review,
            fg_color="#2b719e",
            hover_color="#1f5375",
            width=110,
            height=30,
            state="disabled",
        )
        self.btn_manual_cuts_view.pack(side="left", padx=6)

        self.btn_manual_cuts_range = ctk.CTkButton(
            cuts_btn_row,
            text="Bereich laden",
            command=self.apply_manual_cuts_range,
            fg_color="#4b5563",
            hover_color="#374151",
            width=110,
            height=30,
            state="disabled",
        )
        self.btn_manual_cuts_range.pack(side="left", padx=6)

        self.btn_manual_cuts_clear = ctk.CTkButton(
            cuts_btn_row,
            text="Verwerfen",
            command=lambda: self.clear_manual_cuts(confirm=True),
            fg_color="#8b1e1e",
            hover_color="#631414",
            width=90,
            height=30,
            state="disabled",
        )
        self.btn_manual_cuts_clear.pack(side="left", padx=6)

        self.lbl_manual_cuts = ctk.CTkLabel(
            cuts_frame,
            text="Keine Cuts gespeichert - 'Jetzt aufnehmen' tippt die Schnitte live zur Musik.",
            font=("Arial", 10),
            text_color="#64748b",
            anchor="w",
            justify="left",
            wraplength=560,
        )
        self.lbl_manual_cuts.pack(fill="x", padx=10, pady=(0, 8))

        candidate_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        candidate_row.pack(fill="x", padx=14, pady=(2, 4))

        self.btn_candidates = ctk.CTkButton(
            candidate_row,
            text="Drop-Kandidaten suchen",
            width=190,
            height=32,
            fg_color="#db2777",
            hover_color="#9d174d",
            command=self.scan_drop_candidates_ui,
        )
        self.btn_candidates.pack(side="left", padx=(0, 8))

        self.lbl_candidate_hint = ctk.CTkLabel(
            candidate_row,
            text="KI durchsucht den Auswahlbereich nach allen Drops",
            font=("Arial", 10),
            text_color="#94a3b8",
        )
        self.lbl_candidate_hint.pack(side="left")

        best_row = ctk.CTkFrame(sync_frame, fg_color="transparent")
        best_row.pack(fill="x", padx=14, pady=(2, 10))

        ctk.CTkLabel(best_row, text="Best-Moment-Länge:").pack(side="left", padx=(0, 8))
        self.best_moment_len_var = ctk.StringVar(value="30s")
        ctk.CTkOptionMenu(best_row, values=["15s", "30s", "60s", "90s"], variable=self.best_moment_len_var, width=70).pack(
            side="left", padx=(0, 8)
        )

        self.btn_best_moment = ctk.CTkButton(
            best_row,
            text="Besten Hook finden",
            width=160,
            height=32,
            fg_color="#7c3aed",
            hover_color="#5b21b6",
            command=self.find_best_moment_ui,
        )
        self.btn_best_moment.pack(side="left")

    def _build_format_section(self, parent):
        format_frame = ctk.CTkFrame(parent, corner_radius=12)
        format_frame.pack(fill="x", pady=(0, 9))

        ctk.CTkLabel(format_frame, text="4. Format, Auflösung & Qualität", font=("Arial", 14, "bold")).pack(
            anchor="w", padx=14, pady=(10, 3)
        )

        row_fmt = ctk.CTkFrame(format_frame, fg_color="transparent")
        row_fmt.pack(fill="x", padx=14, pady=2)

        ctk.CTkLabel(row_fmt, text="Format:").pack(side="left", padx=(0, 8))
        self.orient_var = ctk.StringVar(value="portrait")
        ctk.CTkRadioButton(row_fmt, text="Original", variable=self.orient_var, value="original").pack(
            side="left", padx=(0, 10)
        )
        ctk.CTkRadioButton(row_fmt, text="Hochkant 9:16", variable=self.orient_var, value="portrait").pack(
            side="left", padx=(0, 10)
        )
        ctk.CTkRadioButton(row_fmt, text="Quer 16:9", variable=self.orient_var, value="landscape").pack(side="left")

        row_scale = ctk.CTkFrame(format_frame, fg_color="transparent")
        row_scale.pack(fill="x", padx=14, pady=2)

        ctk.CTkLabel(row_scale, text="Einpassung:").pack(side="left", padx=(0, 8))
        self.scale_mode_var = ctk.StringVar(value="fit")
        ctk.CTkRadioButton(row_scale, text="Ganzes Bild (Fit)", variable=self.scale_mode_var, value="fit").pack(
            side="left", padx=(0, 12)
        )
        ctk.CTkRadioButton(row_scale, text="Vollbild (Crop)", variable=self.scale_mode_var, value="fill").pack(
            side="left"
        )

        row_quality = ctk.CTkFrame(format_frame, fg_color="transparent")
        row_quality.pack(fill="x", padx=14, pady=(2, 2))

        ctk.CTkLabel(row_quality, text="Qualität:").pack(side="left", padx=(0, 8))
        self.quality_var = ctk.StringVar(value=QUALITY_OPTIONS[0])
        ctk.CTkOptionMenu(row_quality, values=QUALITY_OPTIONS, variable=self.quality_var, width=215).pack(
            side="left", padx=(0, 12)
        )

        ctk.CTkLabel(row_quality, text="Auflösung:").pack(side="left", padx=(0, 8))
        self.res_var = ctk.StringVar(value=RES_OPTIONS[0])
        self.combo_res = ctk.CTkOptionMenu(
            row_quality,
            values=RES_OPTIONS,
            variable=self.res_var,
            width=185,
            command=lambda _v: self.refresh_resolution_warning(),
        )
        self.combo_res.pack(side="left", padx=(0, 10))

        self.lbl_res_warn = ctk.CTkLabel(format_frame, text="", font=("Arial", 10), text_color="#f59e0b", anchor="w")
        self.lbl_res_warn.pack(fill="x", padx=14)

        row_reframe = ctk.CTkFrame(format_frame, fg_color="transparent")
        row_reframe.pack(fill="x", padx=14, pady=(4, 10))

        self.ai_reframe_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            row_reframe, text="KI-Auto-Reframe (Gesicht im 9:16-Crop halten)", variable=self.ai_reframe_var
        ).pack(side="left")

    def _build_audio_mix_section(self, parent):
        audio_opt_frame = ctk.CTkFrame(parent, corner_radius=12)
        audio_opt_frame.pack(fill="x", pady=(0, 9))

        ctk.CTkLabel(audio_opt_frame, text="5. Audio-Mixing & Ausblenden", font=("Arial", 14, "bold")).pack(
            anchor="w", padx=14, pady=(10, 3)
        )

        row_mix = ctk.CTkFrame(audio_opt_frame, fg_color="transparent")
        row_mix.pack(fill="x", padx=14, pady=(2, 2))

        ctk.CTkLabel(row_mix, text="Original Clip-Sound:").pack(side="left", padx=(0, 8))
        self.clip_audio_var = ctk.StringVar(value=CLIP_AUDIO_OPTIONS[0])
        ctk.CTkOptionMenu(row_mix, values=CLIP_AUDIO_OPTIONS, variable=self.clip_audio_var, width=230).pack(side="left")

        row_audio_flags = ctk.CTkFrame(audio_opt_frame, fg_color="transparent")
        row_audio_flags.pack(fill="x", padx=14, pady=(2, 10))

        self.fade_out_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(row_audio_flags, text="Fade-Out am Ende (0.8s)", variable=self.fade_out_var).pack(
            side="left", padx=(0, 18)
        )

        self.auto_loudness_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            row_audio_flags, text="Auto-Loudness (EBU R128, -14 LUFS)", variable=self.auto_loudness_var
        ).pack(side="left")

    def _build_effects_section(self, parent):
        effects_frame = ctk.CTkFrame(parent, corner_radius=12)
        effects_frame.pack(fill="x", pady=(0, 9))

        header_fx = ctk.CTkFrame(effects_frame, fg_color="transparent")
        header_fx.pack(fill="x", padx=14, pady=(10, 0))

        ctk.CTkLabel(
            header_fx, text="6. Impact-Effekte & Cinematic Look", font=("Arial", 14, "bold")
        ).pack(side="left")

        self.btn_fx_preview = ctk.CTkButton(
            header_fx,
            text="3s Effekt-Vorschau (Drop)",
            command=self.open_effect_preview_dialog,
            fg_color="#0284c7",
            hover_color="#0369a1",
            width=190,
            height=28,
            font=("Arial", 11, "bold"),
        )
        self.btn_fx_preview.pack(side="right")

        ctk.CTkLabel(
            effects_frame,
            text="Das Effekt-Set bestimmt Staerke und Haeufigkeit. Die Haekchen schalten einzelne Effekte ab.",
            font=("Arial", 10),
            text_color="#64748b",
            anchor="w",
        ).pack(fill="x", padx=14, pady=(2, 4))

        cadence_row = ctk.CTkFrame(effects_frame, fg_color="transparent")
        cadence_row.pack(fill="x", padx=14, pady=2)

        ctk.CTkLabel(cadence_row, text="Effekt-Set:").pack(side="left", padx=(0, 8))
        self.effect_set_var = ctk.StringVar(value="CapCut Kinetic (Empfohlen)")
        ctk.CTkOptionMenu(
            cadence_row, values=list(EFFECT_SETS.keys()), variable=self.effect_set_var, width=225
        ).pack(side="left")

        ctk.CTkLabel(cadence_row, text="Akzente:").pack(side="left", padx=(16, 8))
        self.fx_cadence_var = ctk.StringVar(value=CADENCE_OPTIONS[1])
        ctk.CTkOptionMenu(cadence_row, values=CADENCE_OPTIONS, variable=self.fx_cadence_var, width=185).pack(side="left")

        intensity_row = ctk.CTkFrame(effects_frame, fg_color="transparent")
        intensity_row.pack(fill="x", padx=14, pady=(6, 2))

        self.lbl_fx_intensity = ctk.CTkLabel(
            intensity_row, text="Effekt-Intensität: 100%", width=170, anchor="w", font=("Arial", 11)
        )
        self.lbl_fx_intensity.pack(side="left", padx=(0, 10))

        self.slider_fx_intensity = ctk.CTkSlider(
            intensity_row,
            from_=20,
            to=200,
            command=lambda v: (
                self.lbl_fx_intensity.configure(text=f"Effekt-Intensität: {int(v)}%"),
                self.note_change(),
            ),
        )
        self.slider_fx_intensity.set(100)
        self.slider_fx_intensity.pack(side="left", fill="x", expand=True)

        eff_grid = ctk.CTkFrame(effects_frame, fg_color="transparent")
        eff_grid.pack(fill="x", padx=14, pady=(6, 10))
        for col in range(3):
            eff_grid.grid_columnconfigure(col, weight=1)

        self.fx_punch_zoom = ctk.BooleanVar(value=True)
        self.fx_bloom_flash = ctk.BooleanVar(value=True)
        self.fx_shake = ctk.BooleanVar(value=True)
        self.fx_speedramp = ctk.BooleanVar(value=True)
        self.fx_zoom_blur = ctk.BooleanVar(value=True)
        self.fx_collage = ctk.BooleanVar(value=True)
        self.fx_spin = ctk.BooleanVar(value=True)
        self.fx_cinematic_lut = ctk.BooleanVar(value=True)
        self.fx_vignette = ctk.BooleanVar(value=True)
        self.fx_grain = ctk.BooleanVar(value=True)

        boxes = [
            (self.fx_punch_zoom, "Punch In/Out + Whip"),
            (self.fx_bloom_flash, "Flash auf Akzenten"),
            (self.fx_shake, "Shake auf Akzenten"),
            (self.fx_zoom_blur, "Zoom-Blur am Drop"),
            (self.fx_speedramp, "Speed-Ramp"),
            (self.fx_collage, "Collage (Raster)"),
            (self.fx_spin, "Spin (360°)"),
            (self.fx_cinematic_lut, "Cinematic LUT"),
            (self.fx_vignette, "Vignette"),
            (self.fx_grain, "Filmkorn"),
        ]
        for idx, (var, label) in enumerate(boxes):
            ctk.CTkCheckBox(eff_grid, text=label, variable=var, font=("Arial", 11)).grid(
                row=idx // 3, column=idx % 3, sticky="w", padx=(0, 10), pady=2
            )

    def _build_overlay_section(self, parent):
        overlay_frame = ctk.CTkFrame(parent, corner_radius=12)
        overlay_frame.pack(fill="x", pady=(0, 9))

        overlay_header = ctk.CTkFrame(overlay_frame, fg_color="transparent")
        overlay_header.pack(fill="x", padx=14, pady=(10, 2))

        self.enable_overlay_var = ctk.BooleanVar(value=False)
        self.chk_overlay = ctk.CTkCheckBox(
            overlay_header,
            text="7. Spinning Bild-Overlay",
            variable=self.enable_overlay_var,
            command=self._toggle_overlay_ui,
            font=("Arial", 14, "bold"),
        )
        self.chk_overlay.pack(side="left")

        self.overlay_options_frame = ctk.CTkFrame(overlay_frame, fg_color="transparent")

        row_ov1 = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        row_ov1.pack(fill="x", padx=14, pady=4)

        self.btn_select_overlay = ctk.CTkButton(
            row_ov1, text="Overlay-Bild wählen", command=self.select_overlay_image, width=170, height=30
        )
        self.btn_select_overlay.pack(side="left", padx=(0, 10))

        self.lbl_overlay_name = ctk.CTkLabel(row_ov1, text="Kein Bild ausgewählt", text_color="gray")
        self.lbl_overlay_name.pack(side="left")

        row_ov2 = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        row_ov2.pack(fill="x", padx=14, pady=4)

        ctk.CTkLabel(row_ov2, text="Start:").pack(side="left", padx=(0, 8))
        self.overlay_start_mode = ctk.StringVar(value="drop")
        for text, value in (("Am erkannten Drop", "drop"), ("Ab Sekunde", "custom"), ("Von Anfang an", "start")):
            ctk.CTkRadioButton(row_ov2, text=text, variable=self.overlay_start_mode, value=value).pack(
                side="left", padx=(0, 10)
            )

        self.row_ov_slider = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        self.row_ov_slider.pack(fill="x", padx=14, pady=2)

        self.lbl_overlay_sec = ctk.CTkLabel(
            self.row_ov_slider, text="Ab Sekunde: 0.0s", width=120, anchor="w", font=("Arial", 11)
        )
        self.lbl_overlay_sec.pack(side="left")

        self.btn_detect_drop = ctk.CTkButton(
            self.row_ov_slider,
            text="Drop finden",
            width=110,
            height=28,
            fg_color="#334155",
            hover_color="#475569",
            command=self.auto_detect_drop_ui,
        )
        self.btn_detect_drop.pack(side="right", padx=(8, 0))

        self.slider_overlay_sec = ctk.CTkSlider(
            self.row_ov_slider,
            from_=0,
            to=120,
            command=lambda v: (
                self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {v:.1f}s"),
                self.overlay_start_mode.set("custom"),
                self.note_change(),
            ),
        )
        self.slider_overlay_sec.set(0.0)
        self.slider_overlay_sec.pack(side="right", fill="x", expand=True, padx=8)

        row_ov3 = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        row_ov3.pack(fill="x", padx=14, pady=4)

        ctk.CTkLabel(row_ov3, text="Platzierung:").pack(side="left", padx=(0, 8))
        self.overlay_corner_var = ctk.StringVar(value=OVERLAY_CORNER_OPTIONS[0])
        ctk.CTkOptionMenu(
            row_ov3, values=OVERLAY_CORNER_OPTIONS, variable=self.overlay_corner_var, width=215
        ).pack(side="left")

        row_ov4 = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        row_ov4.pack(fill="x", padx=14, pady=4)

        ctk.CTkLabel(row_ov4, text="Größe:").pack(side="left", padx=(0, 8))
        self.overlay_size_var = ctk.StringVar(value=OVERLAY_SIZE_OPTIONS[1])
        ctk.CTkOptionMenu(row_ov4, values=OVERLAY_SIZE_OPTIONS, variable=self.overlay_size_var, width=210).pack(
            side="left", padx=(0, 14)
        )

        self.overlay_circle_cut_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(row_ov4, text="Kreis-Zuschnitt", variable=self.overlay_circle_cut_var).pack(side="left")

        row_ov5 = ctk.CTkFrame(self.overlay_options_frame, fg_color="transparent")
        row_ov5.pack(fill="x", padx=14, pady=(4, 10))

        speed_col = ctk.CTkFrame(row_ov5, fg_color="transparent")
        speed_col.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.lbl_ov_speed = ctk.CTkLabel(speed_col, text="Dreh-Speed: 1.2x", anchor="w", font=("Arial", 11))
        self.lbl_ov_speed.pack(fill="x")
        self.slider_ov_speed = ctk.CTkSlider(
            speed_col,
            from_=0.2,
            to=4.0,
            command=lambda v: (self.lbl_ov_speed.configure(text=f"Dreh-Speed: {v:.1f}x"), self.note_change()),
        )
        self.slider_ov_speed.set(1.2)
        self.slider_ov_speed.pack(fill="x", pady=2)

        opacity_col = ctk.CTkFrame(row_ov5, fg_color="transparent")
        opacity_col.pack(side="right", fill="x", expand=True, padx=(8, 0))
        self.lbl_ov_opacity = ctk.CTkLabel(opacity_col, text="Deckkraft: 100%", anchor="w", font=("Arial", 11))
        self.lbl_ov_opacity.pack(fill="x")
        self.slider_ov_opacity = ctk.CTkSlider(
            opacity_col,
            from_=10,
            to=100,
            command=lambda v: (self.lbl_ov_opacity.configure(text=f"Deckkraft: {int(v)}%"), self.note_change()),
        )
        self.slider_ov_opacity.set(100.0)
        self.slider_ov_opacity.pack(fill="x", pady=2)

    def _build_footer(self, parent):
        bottom_frame = ctk.CTkFrame(parent, corner_radius=12, fg_color="#111c33")
        bottom_frame.pack(fill="x", pady=(9, 0))

        btn_row_action = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        btn_row_action.pack(fill="x", padx=16, pady=(10, 4))

        self.btn_generate = ctk.CTkButton(
            btn_row_action,
            text="Video Rendern",
            command=self.start_generation,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            height=44,
            width=200,
            font=("Arial", 15, "bold"),
        )
        self.btn_generate.pack(side="left", padx=(0, 8))

        self.btn_proxy = ctk.CTkButton(
            btn_row_action,
            text="Schnell-Vorschau",
            command=self.start_proxy_render,
            fg_color="#7c3aed",
            hover_color="#5b21b6",
            height=44,
            width=155,
            font=("Arial", 13, "bold"),
        )
        self.btn_proxy.pack(side="left", padx=(0, 8))

        self.btn_batch = ctk.CTkButton(
            btn_row_action,
            text="Batch-Export",
            command=self.start_batch_export,
            fg_color="#b45309",
            hover_color="#92400e",
            height=44,
            width=135,
            font=("Arial", 13, "bold"),
        )
        self.btn_batch.pack(side="left", padx=(0, 8))

        self.btn_export_timeline = ctk.CTkButton(
            btn_row_action,
            text="EDL / Marker",
            command=self.export_timeline_ui,
            fg_color="#0f766e",
            hover_color="#115e59",
            height=44,
            width=135,
            font=("Arial", 13, "bold"),
        )
        self.btn_export_timeline.pack(side="left", padx=(0, 8))

        self.post_action_frame = ctk.CTkFrame(btn_row_action, fg_color="transparent")
        self.post_action_frame.pack_forget()
        self.btn_open_folder = ctk.CTkButton(
            self.post_action_frame,
            text="Öffnen",
            command=self.open_output_folder,
            fg_color="#2b719e",
            hover_color="#1f5375",
            width=110,
            height=44,
        )
        self.btn_open_folder.pack(side="left", padx=(0, 8))

        self.btn_play_video = ctk.CTkButton(
            self.post_action_frame,
            text="Ansehen",
            command=self.play_output_video,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            width=120,
            height=44,
        )
        self.btn_play_video.pack(side="left", padx=(0, 8))

        self.btn_cancel = ctk.CTkButton(
            btn_row_action,
            text="Abbrechen",
            command=self.cancel_generation,
            fg_color="#8b1e1e",
            hover_color="#631414",
            height=44,
            width=115,
            font=("Arial", 13, "bold"),
            state="disabled",
        )
        self.btn_cancel.pack(side="right")

        self.progress_bar = ctk.CTkProgressBar(bottom_frame, height=14)
        self.progress_bar.pack(fill="x", padx=16, pady=(6, 4))
        self.progress_bar.set(0.0)

        status_row = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        status_row.pack(fill="x", padx=16, pady=(0, 8))

        self.lbl_status = ctk.CTkLabel(status_row, text="Bereit für Schnitt", font=("Arial", 12), text_color="yellow")
        self.lbl_status.pack(side="left")

        self.lbl_eta = ctk.CTkLabel(status_row, text="", font=("Arial", 11), text_color="#94a3b8")
        self.lbl_eta.pack(side="left", padx=(16, 0))

        self.lbl_pct = ctk.CTkLabel(status_row, text="0%", font=("Arial", 13, "bold"))
        self.lbl_pct.pack(side="right")

    def _toggle_overlay_ui(self):
        if self.enable_overlay_var.get():
            self.overlay_options_frame.pack(fill="x", padx=5, pady=(0, 8))
        else:
            self.overlay_options_frame.pack_forget()

    def select_overlay_image(self):
        path = filedialog.askopenfilename(
            title="Wähle Bild für Spinning Overlay",
            filetypes=[("Bilder", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Alle Dateien", "*.*")],
        )
        if path:
            self.overlay_img_path = path
            self.enable_overlay_var.set(True)
            self._toggle_overlay_ui()
            self.lbl_overlay_name.configure(text=os.path.basename(path), text_color="#38bdf8")

    def auto_detect_drop_ui(self):
        if not self.audio_path or not os.path.exists(self.audio_path):
            self.show_error("Hinweis", "Bitte zuerst eine Audio-Datei auswählen.")
            return

        start_t = self.slider_start.get()
        end_t = self.slider_end.get()
        dur = max(1.0, end_t - start_t)

        def _worker():
            try:
                t0 = time.time()
                self.set_status("KI analysiert Musikstruktur & Drop-Cluster...", 0.3)
                y, sr = librosa.load(self.audio_path, offset=start_t, duration=dur, sr=22050)
                best_time = ai_detect_beat_drop(y, sr, len(y) / sr)
                elapsed = time.time() - t0

                def _apply():
                    clamped_t = max(0.0, min(dur, best_time))
                    self.slider_overlay_sec.set(clamped_t)
                    self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {clamped_t:.1f}s")
                    self.overlay_start_mode.set("custom")
                    if best_time <= 0.05:
                        self.set_status("KI: Kein eindeutiger Drop gefunden - bitte manuell setzen.", 0.0)
                    else:
                        self.set_status(
                            f"KI: Beat-Drop erkannt bei {clamped_t:.1f}s ({elapsed:.1f}s Analyse)", 0.0
                        )

                self._ui_after(0, _apply)
            except Exception as e:
                self._ui_after(0, lambda: self.set_status(f"Fehler bei Drop-Erkennung: {e}", 0.0))

        threading.Thread(target=_worker, daemon=True).start()

    # =====================================================================
    # Preset & Profile Management
    # =====================================================================
    def on_profile_selected(self, choice):
        if choice in self.all_presets:
            self.apply_preset_dict(self.all_presets[choice])
            self.set_status(f"Profil '{choice}' geladen.", None)

    def _setting_vars(self):
        return {
            "mode": self.mode_var,
            "pace": self.pace_var,
            "orientation": self.orient_var,
            "scale_mode": self.scale_mode_var,
            "quality": self.quality_var,
            "resolution": self.res_var,
            "clip_audio": self.clip_audio_var,
            "fade_out": self.fade_out_var,
            "auto_loudness": self.auto_loudness_var,
            "snap_jitter": self.snap_jitter_var,
            "ai_audio_analysis": self.ai_audio_analysis_var,
            "ai_reframe": self.ai_reframe_var,
            "preroll": self.preroll_var,
            "effect_set": self.effect_set_var,
            "fx_cadence": self.fx_cadence_var,
            "fx_shake": self.fx_shake,
            "fx_bloom_flash": self.fx_bloom_flash,
            "fx_punch_zoom": self.fx_punch_zoom,
            "fx_speedramp": self.fx_speedramp,
            "fx_zoom_blur": self.fx_zoom_blur,
            "fx_cinematic_lut": self.fx_cinematic_lut,
            "fx_vignette": self.fx_vignette,
            "fx_grain": self.fx_grain,
            "fx_collage": self.fx_collage,
            "fx_spin": self.fx_spin,
            "enable_overlay": self.enable_overlay_var,
            "overlay_corner": self.overlay_corner_var,
            "overlay_size": self.overlay_size_var,
            "overlay_start_mode": self.overlay_start_mode,
            "overlay_circle": self.overlay_circle_cut_var,
            "shuffle": self.shuffle_var,
        }

    def get_current_settings_dict(self):
        data = {key: var.get() for key, var in self._setting_vars().items()}
        data["fps"] = int(self.fps_var.get())
        data["fx_intensity"] = int(self.slider_fx_intensity.get())
        data["overlay_speed"] = round(float(self.slider_ov_speed.get()), 2)
        data["overlay_opacity"] = int(self.slider_ov_opacity.get())
        return data

    def get_manual_cuts_state(self):
        if not self.manual_cuts:
            return None
        return {
            "cuts": [round(float(c), 4) for c in self.manual_cuts],
            "audio": self.manual_cuts_audio or "",
            "range": list(self.manual_cuts_range or (0.0, 0.0)),
            "info": dict(self.manual_cuts_info or {}),
            "use": bool(self.use_manual_cuts_var.get()),
        }

    def apply_manual_cuts_state(self, block):
        if not isinstance(block, dict):
            self.clear_manual_cuts()
            return
        cuts = block.get("cuts") or []
        try:
            cuts = [float(c) for c in cuts]
        except Exception:
            cuts = []
        if len(cuts) < 2:
            self.clear_manual_cuts()
            return
        self.manual_cuts = cuts
        self.manual_cuts_audio = block.get("audio") or None
        rng = block.get("range") or [0.0, 0.0]
        try:
            self.manual_cuts_range = (float(rng[0]), float(rng[1]))
        except Exception:
            self.manual_cuts_range = (0.0, 0.0)
        self.manual_cuts_info = block.get("info") or {}
        self.use_manual_cuts_var.set(bool(block.get("use", False)))
        self.refresh_manual_cuts_ui()

    def apply_preset_dict(self, data):
        if not isinstance(data, dict):
            return
        data = normalize_preset(data)
        for key, var in self._setting_vars().items():
            if key not in data:
                continue
            try:
                if isinstance(var, ctk.BooleanVar):
                    var.set(bool(data[key]))
                else:
                    var.set(data[key])
            except Exception as e:
                print(f"[Preset] '{key}' nicht uebernommen: {e}")
        if "fps" in data:
            self.fps_var.set(int(data["fps"]))
        if "fx_intensity" in data:
            val = max(20.0, min(200.0, float(data["fx_intensity"])))
            self.slider_fx_intensity.set(val)
            self.lbl_fx_intensity.configure(text=f"Effekt-Intensität: {int(val)}%")
        if "overlay_speed" in data:
            spd = max(0.2, min(4.0, float(data["overlay_speed"])))
            self.slider_ov_speed.set(spd)
            self.lbl_ov_speed.configure(text=f"Dreh-Speed: {spd:.1f}x")
        if "overlay_opacity" in data:
            op = max(10.0, min(100.0, float(data["overlay_opacity"])))
            self.slider_ov_opacity.set(op)
            self.lbl_ov_opacity.configure(text=f"Deckkraft: {int(op)}%")
        self._toggle_overlay_ui()
        self.refresh_resolution_warning()

    def _refresh_profile_menu(self, select=None):
        values = list(self.all_presets.keys())
        self.combo_profile.configure(values=values)
        if select is not None:
            self.profile_var.set(select)

    def save_current_as_profile(self):
        current = self.profile_var.get()
        suggestion = current if current in self.all_presets and current not in DEFAULT_PRESETS else ""
        hint = f"\n(leer lassen = '{suggestion}' überschreiben)" if suggestion else ""
        dialog = ctk.CTkInputDialog(title="Profil speichern", text="Name für das Profil:" + hint)
        name = dialog.get_input()
        if name is None:
            return
        name = name.strip() or suggestion
        if not name:
            return
        if name in self.all_presets and name != suggestion:
            if not messagebox.askyesno(
                "Profil überschreiben?", f"Das Profil '{name}' existiert schon. Überschreiben?"
            ):
                return
        self.all_presets[name] = self.get_current_settings_dict()
        self._save_presets_to_disk()
        self._refresh_profile_menu(select=name)
        self.set_status(f"Profil '{name}' gespeichert.", None)

    def import_profile_json(self):
        path = filedialog.askopenfilename(
            title="Profil aus JSON-Datei laden",
            filetypes=[("JSON-Dateien", "*.json"), ("Alle Dateien", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Die Datei enthaelt kein Profil.")
            if "mode" in data or "fps" in data or "effect_set" in data:
                base_name = os.path.splitext(os.path.basename(path))[0]
                self.all_presets[base_name] = normalize_preset(data)
                self._save_presets_to_disk()
                self._refresh_profile_menu(select=base_name)
                self.apply_preset_dict(data)
                self.set_status(f"Profil aus '{os.path.basename(path)}' geladen.", None)
            else:
                count = 0
                for name, values in data.items():
                    if isinstance(values, dict):
                        self.all_presets[name] = normalize_preset(values)
                        count += 1
                if not count:
                    raise ValueError("Keine Profile in der Datei gefunden.")
                self._save_presets_to_disk()
                self._refresh_profile_menu()
                self.set_status(f"{count} Profil(e) importiert.", None)
        except Exception as e:
            self.show_error("Fehler", f"Konnte Profil nicht laden:\n{e}")

    def export_profile_json(self):
        path = filedialog.asksaveasfilename(
            title="Aktuelles Profil exportieren",
            defaultextension=".json",
            filetypes=[("JSON-Dateien", "*.json")],
        )
        if path:
            try:
                current_data = self.get_current_settings_dict()
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(current_data, f, indent=4, ensure_ascii=False)
                self.set_status(f"Profil nach '{os.path.basename(path)}' exportiert.", None)
            except Exception as e:
                self.show_error("Fehler", f"Export fehlgeschlagen:\n{e}")

    def delete_current_profile(self):
        cur = self.profile_var.get()
        if cur in DEFAULT_PRESETS:
            messagebox.showinfo("Hinweis", f"Das Standard-Profil '{cur}' kann nicht gelöscht werden.")
            return
        if cur not in self.all_presets:
            messagebox.showinfo("Hinweis", "Bitte zuerst ein eigenes Profil im Dropdown wählen.")
            return
        if not messagebox.askyesno("Profil löschen?", f"Profil '{cur}' wirklich löschen?"):
            return
        del self.all_presets[cur]
        self._save_presets_to_disk()
        self._refresh_profile_menu(select="Profil wählen...")
        self.set_status(f"Profil '{cur}' gelöscht.", None)

    # =====================================================================
    # Undo / Redo
    # =====================================================================
    def _register_history_traces(self):
        tracked = list(self._setting_vars().values()) + [self.fps_var, self.best_moment_len_var]
        for var in tracked:
            try:
                var.trace_add("write", self.note_change)
            except Exception:
                pass

    def capture_full_state(self):
        return {
            "settings": self.get_current_settings_dict(),
            "video_paths": list(self.video_paths),
            "audio_path": self.audio_path,
            "audio_duration": self.audio_duration,
            "start": float(self.slider_start.get()) if self.audio_duration else 0.0,
            "end": float(self.slider_end.get()) if self.audio_duration else 0.0,
            "overlay_img": self.overlay_img_path,
            "overlay_sec": float(self.slider_overlay_sec.get()),
            "manual_cuts": self.get_manual_cuts_state(),
        }

    def apply_full_state(self, state, silent_audio_error=False):
        if not isinstance(state, dict):
            return
        self._suspend_history = True
        try:
            self.apply_preset_dict(state.get("settings", {}))
            self.video_paths = list(state.get("video_paths", []))
            self._update_media_listbox()

            ov = state.get("overlay_img")
            if ov and os.path.exists(ov):
                self.overlay_img_path = ov
                self.lbl_overlay_name.configure(text=os.path.basename(ov), text_color="#38bdf8")
            else:
                self.overlay_img_path = None
                self.lbl_overlay_name.configure(text="Kein Bild ausgewählt", text_color="gray")

            audio = state.get("audio_path")
            if not audio:
                if self.audio_path is not None or self.audio_duration > 0:
                    self.reset_audio_ui()
            elif not os.path.exists(audio):
                # Fehlende Projekt-Audio immer sauber zuruecksetzen statt alte Musik stehen zu lassen
                self.reset_audio_ui()
                if not silent_audio_error:
                    self.show_error("Fehler", f"Audiodatei nicht gefunden:\n{audio}")
            elif audio != self.audio_path:
                if not self.load_audio_into_ui(audio, silent=silent_audio_error):
                    self.reset_audio_ui()

            if self.audio_duration > 0:
                s_val = max(0.0, min(self.audio_duration, float(state.get("start", 0.0) or 0.0)))
                e_raw = state.get("end", self.audio_duration)
                e_val = max(s_val, min(self.audio_duration, float(e_raw if e_raw else self.audio_duration)))
                self.slider_start.set(s_val)
                self.slider_end.set(e_val)
                self.lbl_start.configure(text=f"Start: {self.slider_start.get():.1f}s")
                self.lbl_end.configure(text=f"Ende: {self.slider_end.get():.1f}s")

            sec = float(state.get("overlay_sec", 0.0))
            if hasattr(self, "slider_overlay_sec"):
                self.slider_overlay_sec.set(sec)
                self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {sec:.1f}s")

            if "manual_cuts" in state:
                self.apply_manual_cuts_state(state.get("manual_cuts"))

            self.refresh_resolution_warning()
            self.draw_waveform()
        finally:
            self._suspend_history = False
        self._last_state = self.capture_full_state()

    def note_change(self, *_args):
        if getattr(self, "_suspend_history", False):
            return
        if self._history_job is not None:
            return
        if hasattr(self, "_last_state"):
            self.undo_stack.append(self._last_state)
            if len(self.undo_stack) > 60:
                self.undo_stack.pop(0)
            self.redo_stack.clear()
        self._history_job = self.after(600, self._refresh_last_state)

    def _refresh_last_state(self):
        self._history_job = None
        self._last_state = self.capture_full_state()

    def _flush_history(self):
        if getattr(self, "_suspend_history", False):
            return
        if self._history_job is not None:
            try:
                self.after_cancel(self._history_job)
            except Exception:
                pass
            self._history_job = None
            self._last_state = self.capture_full_state()

    def undo_action(self):
        if not self.undo_stack:
            self.set_status("Nichts zum Rückgängigmachen.", 0.0)
            return
        self.redo_stack.append(self.capture_full_state())
        self.apply_full_state(self.undo_stack.pop())
        self.set_status(f"Rückgängig ({len(self.undo_stack)} Schritte im Verlauf).", 0.0)

    def redo_action(self):
        if not self.redo_stack:
            self.set_status("Nichts zum Wiederholen.", 0.0)
            return
        self.undo_stack.append(self.capture_full_state())
        self.apply_full_state(self.redo_stack.pop())
        self.set_status("Wiederhergestellt.", 0.0)

    # =====================================================================
    # Project Save / Load
    # =====================================================================
    def save_project(self):
        current = getattr(self, "current_project_path", None)
        initial_name = (
            os.path.basename(current)
            if current
            else (os.path.splitext(self._suggest_output_name())[0].replace("_edit_", "_") + ".aep")
        )
        path = filedialog.asksaveasfilename(
            title="Projekt speichern",
            initialdir=(os.path.dirname(current) if current else self._last_dir("last_project_dir")) or None,
            initialfile=initial_name,
            defaultextension=".aep",
            filetypes=[("AutoEdit Projekt", "*.aep *.json"), ("JSON-Dateien", "*.json")],
        )
        if not path:
            return
        self._remember_dir("last_project_dir", path)
        self.current_project_path = path
        try:
            base = os.path.dirname(os.path.abspath(path))

            def _rel(p):
                if not p:
                    return None
                try:
                    return os.path.relpath(os.path.abspath(p), base)
                except Exception:
                    return p

            data = {
                "format": "autoedit_project",
                "version": 3,
                "settings": self.get_current_settings_dict(),
                "videos": [_rel(p) for p in self.video_paths],
                "audio": _rel(self.audio_path),
                "overlay_img": _rel(self.overlay_img_path),
                "start": float(self.slider_start.get()) if self.audio_duration else 0.0,
                "end": float(self.slider_end.get()) if self.audio_duration else 0.0,
                "overlay_sec": float(self.slider_overlay_sec.get()),
                "manual_cuts": self.get_manual_cuts_state(),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            self.set_status(f"Projekt gespeichert: {os.path.basename(path)}", 0.0)
        except Exception as e:
            self.show_error("Fehler", f"Projekt konnte nicht gespeichert werden:\n{e}")

    def load_project(self, path=None):
        if not path:
            path = filedialog.askopenfilename(
                title="Projekt laden",
                initialdir=self._last_dir("last_project_dir") or None,
                filetypes=[("AutoEdit Projekt", "*.aep *.json"), ("JSON-Dateien", "*.json")],
            )
        if not path:
            return
        self._remember_dir("last_project_dir", path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "settings" not in data:
                self.show_error("Fehler", "Das ist keine gültige Projektdatei.")
                return

            base = os.path.dirname(os.path.abspath(path))

            def _abs(p):
                if not p:
                    return None
                return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

            videos = [_abs(p) for p in data.get("videos", []) if _abs(p)]
            missing = [v for v in videos if not os.path.exists(v)]
            videos = [v for v in videos if os.path.exists(v)]

            audio_abs = _abs(data.get("audio"))
            audio_missing = bool(audio_abs and not os.path.exists(audio_abs))

            cuts_block = data.get("manual_cuts")
            if isinstance(cuts_block, dict):
                cuts_block = dict(cuts_block)
                audio_ref = cuts_block.get("audio") or ""
                cuts_block["audio"] = _abs(audio_ref) or audio_ref

            self.undo_stack.append(self.capture_full_state())
            self.redo_stack.clear()
            self.current_project_path = path
            self.apply_full_state(
                {
                    "settings": data.get("settings", {}),
                    "video_paths": videos,
                    "audio_path": audio_abs,
                    "overlay_img": _abs(data.get("overlay_img")),
                    "overlay_sec": data.get("overlay_sec", 0.0),
                    "start": data.get("start", 0.0),
                    "end": data.get("end", 0.0),
                    "manual_cuts": cuts_block,
                },
                silent_audio_error=True,
            )

            # Maximal ein einzelner Hinweis-Dialog bei fehlenden Dateien
            if audio_missing and missing:
                self.show_error(
                    "Hinweis",
                    f"Die Audiodatei des Projekts wurde nicht gefunden:\n{audio_abs}\n\n"
                    f"Zudem fehlten {len(missing)} Mediendatei(en) und wurden übersprungen.\n"
                    "Der vorherige Audio-Zustand wurde zurückgesetzt.",
                )
            elif audio_missing:
                self.show_error(
                    "Hinweis",
                    f"Die Audiodatei des Projekts wurde nicht gefunden:\n{audio_abs}\n\n"
                    "Der vorherige Audio-Zustand wurde zurückgesetzt.",
                )
            elif missing:
                self.show_info(
                    "Projekt geladen", f"{len(missing)} Mediendatei(en) fehlten und wurden übersprungen."
                )
            else:
                self.set_status(f"Projekt geladen: {os.path.basename(path)}", 0.0)
        except Exception as e:
            self.show_error("Fehler", f"Projekt konnte nicht geladen werden:\n{e}")

    # =====================================================================
    # Thread-Safe UI Update Helpers
    # =====================================================================
    def _ui_after(self, delay_ms, func):
        if threading.current_thread() is threading.main_thread():
            try:
                return self.after(delay_ms, func)
            except Exception:
                pass
        else:
            self._ui_queue.put((delay_ms, func))
            return None
        try:
            func()
        except Exception:
            pass
        return None

    def _drain_ui_queue(self):
        try:
            while True:
                _delay, func = self._ui_queue.get_nowait()
                try:
                    func()
                except Exception as e:
                    print(f"[UI-Queue] {e}")
        except queue.Empty:
            pass
        if not self._closing:
            try:
                self.after(40, self._drain_ui_queue)
            except Exception:
                pass

    def set_eta(self, text):
        self._ui_after(0, lambda: self.lbl_eta.configure(text=text))

    def set_status(self, text, progress=None):
        def _update():
            self.lbl_status.configure(text=text)
            if progress is not None:
                p_clamped = max(0.0, min(1.0, progress))
                self.progress_bar.set(p_clamped)
                self.lbl_pct.configure(text=f"{int(p_clamped * 100)}%")

        self._ui_after(0, _update)

    def show_error(self, title, msg):
        self._ui_after(0, lambda: messagebox.showerror(title, msg))

    def show_info(self, title, msg):
        self._ui_after(0, lambda: messagebox.showinfo(title, msg))

    def _center_window(self, win, min_w=0, min_h=0, max_w=1200):
        try:
            win.update_idletasks()
            scale = self._window_scaling(win)
            w = max(min_w, win.winfo_reqwidth() / scale, win.winfo_width() / scale)
            h = max(min_h, win.winfo_reqheight() / scale, win.winfo_height() / scale)
            if max_w and w > max_w:
                w = max_w
            sw = win.winfo_screenwidth()
            sh = win.winfo_screenheight()
            w = min(w, sw / scale * 0.96)
            h = min(h, sh / scale * 0.92)
            x = max(0, int((sw - w * scale) / 2))
            y = max(0, int((sh - h * scale) / 2))
            win.geometry(f"{int(w)}x{int(h)}+{x}+{y}")
        except Exception as e:
            print(f"[UI] Zentrieren fehlgeschlagen: {e}")

    def show_render_done(self, out_path, extra_msg=""):
        def _build():
            if self._done_win is not None and self._done_win.winfo_exists():
                try:
                    self._done_win.destroy()
                except Exception:
                    pass

            win = ctk.CTkToplevel(self)
            self._done_win = win
            win.title("Fertig")
            win.resizable(False, False)
            win.transient(self)
            win.attributes("-topmost", True)

            ctk.CTkLabel(
                win, text="Video erfolgreich gespeichert", font=("Arial", 16, "bold"), text_color="#22c55e"
            ).pack(pady=(18, 6))

            ctk.CTkLabel(win, text=os.path.basename(out_path), font=("Arial", 12, "bold")).pack(pady=(0, 2))

            ctk.CTkLabel(
                win,
                text=os.path.dirname(out_path),
                text_color="#94a3b8",
                font=("Arial", 10),
                wraplength=520,
                justify="center",
            ).pack(pady=(0, 4))

            if extra_msg:
                ctk.CTkLabel(win, text=extra_msg, text_color="#38bdf8", font=("Arial", 11)).pack(pady=(0, 6))

            try:
                probe = VideoFileClip(out_path)
                dur_txt = f"Länge: {probe.duration:.1f}s | {probe.size[0]}x{probe.size[1]}"
                probe.close()
                ctk.CTkLabel(win, text=dur_txt, text_color="#94a3b8", font=("Arial", 11)).pack(pady=(0, 8))
            except Exception:
                pass

            btn_row = ctk.CTkFrame(win, fg_color="transparent")
            btn_row.pack(pady=(10, 4))

            def _play():
                win.destroy()
                self._done_win = None
                try:
                    os.startfile(out_path)
                except Exception as e:
                    self.show_error("Fehler", f"Video konnte nicht geoeffnet werden:\n{e}")

            def _open_folder():
                try:
                    subprocess.Popen(f'explorer /select,"{os.path.normpath(out_path)}"')
                except Exception:
                    os.startfile(os.path.dirname(out_path))

            def _close():
                win.destroy()
                self._done_win = None

            ctk.CTkButton(
                btn_row,
                text="Direkt ansehen",
                command=_play,
                fg_color="#2563eb",
                hover_color="#1d4ed8",
                width=170,
                height=40,
                font=("Arial", 14, "bold"),
            ).pack(side="left", padx=8)

            ctk.CTkButton(
                btn_row,
                text="Öffnen",
                command=_open_folder,
                fg_color="#2b719e",
                hover_color="#1f5375",
                width=150,
                height=40,
            ).pack(side="left", padx=8)

            ctk.CTkButton(
                btn_row,
                text="Schliessen",
                command=_close,
                fg_color="#444444",
                hover_color="#555555",
                width=120,
                height=40,
            ).pack(side="left", padx=8)

            win.protocol("WM_DELETE_WINDOW", _close)
            self._center_window(win, min_w=520, min_h=260)
            win.after(250, lambda: win.attributes("-topmost", False))
            return win

        self._ui_after(0, _build)

    # =====================================================================
    # Media Selection & Info
    # =====================================================================
    def select_videos(self):
        vid = " ".join(f"*{e}" for e in VIDEO_EXTS)
        img = " ".join(f"*{e}" for e in IMAGE_EXTS)
        paths = filedialog.askopenfilenames(
            title="Wähle Videos oder Bilder aus",
            initialdir=self._last_dir("last_media_dir") or None,
            filetypes=[
                ("Medien-Dateien", f"{vid} {img}"),
                ("Video-Dateien", vid),
                ("Bilder", img),
                ("Alle Dateien", "*.*"),
            ],
        )
        if paths:
            self._remember_dir("last_media_dir", paths[0])
            self.add_media_paths(list(paths))

    def clear_videos(self):
        if not self.video_paths:
            return
        self._flush_history()
        self.video_paths = []
        self._update_media_listbox()
        self.refresh_resolution_warning()
        self.note_change()
        self.set_status("Medienliste geleert (Strg+Z holt sie zurueck).", None)

    def source_max_resolution(self):
        best = (0, 0)
        for path in list(self.video_paths)[:40]:
            w, h, _ = self.media_info(path)
            if w * h > best[0] * best[1]:
                best = (int(w), int(h))
        return best

    def refresh_resolution_warning(self):
        lbl = getattr(self, "lbl_res_warn", None)
        if lbl is None:
            return
        choice = self.res_var.get()
        if "Auto" in choice:
            lbl.configure(text="")
            return
        src_w, src_h = self.source_max_resolution()
        if src_w <= 0:
            lbl.configure(text="")
            return
        src_px = src_w * src_h
        if "1440p" in choice:
            want_px = 2560 * 1440
        elif "1080p" in choice:
            want_px = 1920 * 1080
        else:
            lbl.configure(text="")
            return
        if want_px > src_px * 1.02:
            lbl.configure(
                text=f"Achtung: Quellen sind nur {src_w}x{src_h} - "
                f"{'1440p' if '1440p' in choice else '1080p'} erzwingt Hochskalierung "
                "(sieht weicher aus)."
            )
        else:
            lbl.configure(text="")

    def media_info(self, path):
        return probe_media_info(path, cache=self._media_info_cache)

    def add_media_paths(self, paths):
        self._flush_history()
        known = {os.path.normcase(os.path.abspath(p)) for p in self.video_paths}
        added = 0
        skipped = 0
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext not in VIDEO_EXTS + IMAGE_EXTS:
                skipped += 1
                continue
            key = os.path.normcase(os.path.abspath(p))
            if key in known or not os.path.exists(p):
                continue
            known.add(key)
            self.video_paths.append(p)
            added += 1
        if added:
            self._update_media_listbox()
            self.refresh_resolution_warning()
            self.note_change()
            msg = f"{added} Datei(en) hinzugefuegt."
            if skipped:
                msg += f" {skipped} nicht unterstuetzte uebersprungen."
            self.set_status(msg, None)
        elif skipped:
            self.set_status(
                f"{skipped} Datei(en) nicht unterstuetzt (Videos: MP4/MOV/MKV/AVI/WEBM, Bilder: PNG/JPG/WEBP/BMP).",
                None,
            )
        return added

    def remove_media_path(self, path):
        self._flush_history()
        if path in self.video_paths:
            self.video_paths.remove(path)
            self._update_media_listbox()
            self.refresh_resolution_warning()
            self.note_change()

    def _update_media_listbox(self):
        for row in getattr(self, "_media_rows", []):
            try:
                row.destroy()
            except Exception:
                pass
        self._media_rows = []
        count = len(self.video_paths)
        if count == 0:
            hint = ctk.CTkLabel(
                self.media_list_frame,
                text="Noch keine Dateien.\n'Clips / Bilder wählen'"
                + (" oder Dateien hierher ziehen." if self.dnd_enabled else "")
                + "\nMP4, MOV, MKV, AVI, WEBM, PNG, JPG, WEBP",
                text_color="#64748b",
                font=("Arial", 11),
                justify="left",
                anchor="w",
            )
            hint.pack(fill="x", padx=6, pady=6)
            self._media_rows.append(hint)
            self.lbl_videos_count.configure(text="0 Dateien ausgewählt", text_color="gray")
            return

        n_img = 0
        for i, p in enumerate(self.video_paths):
            is_img = os.path.splitext(p)[1].lower() in IMAGE_EXTS
            n_img += int(is_img)
            row = ctk.CTkFrame(self.media_list_frame, fg_color="transparent", height=24)
            row.pack(fill="x", pady=1)
            ctk.CTkLabel(
                row, text=f"{i + 1:>2}", width=24, anchor="e", font=("Consolas", 11), text_color="#475569"
            ).pack(side="left")
            ctk.CTkLabel(
                row,
                text="BILD" if is_img else "VIDEO",
                width=46,
                font=("Arial", 9, "bold"),
                text_color="#a855f7" if is_img else "#38bdf8",
            ).pack(side="left", padx=(4, 4))
            ctk.CTkLabel(row, text=os.path.basename(p), anchor="w", font=("Arial", 11)).pack(
                side="left", fill="x", expand=True
            )
            ctk.CTkButton(
                row,
                text="x",
                width=26,
                height=22,
                fg_color="#334155",
                hover_color="#8b1e1e",
                command=lambda path=p: self.remove_media_path(path),
            ).pack(side="right", padx=(4, 2))
            self._media_rows.append(row)

        n_vid = count - n_img
        parts = []
        if n_vid:
            parts.append(f"{n_vid} Video{'s' if n_vid != 1 else ''}")
        if n_img:
            parts.append(f"{n_img} Bild{'er' if n_img != 1 else ''}")
        self.lbl_videos_count.configure(text=" + ".join(parts) + " bereit", text_color="#38bdf8")

    # =====================================================================
    # Audio Loading & Waveform
    # =====================================================================
    def select_audio(self):
        exts = " ".join(f"*{e}" for e in AUDIO_EXTS)
        path = filedialog.askopenfilename(
            title="Wähle eine Musik-Datei",
            initialdir=self._last_dir("last_audio_dir") or None,
            filetypes=[("Audio-Dateien", exts), ("Alle Dateien", "*.*")],
        )
        if path:
            self._remember_dir("last_audio_dir", path)
            self._flush_history()
            if self.load_audio_into_ui(path):
                self.note_change()

    def reset_audio_ui(self):
        self.stop_audio_preview()
        self.audio_path = None
        self.audio_duration = 0.0
        self.wave_env = None
        self.wave_beats = []
        self.wave_drop = 0.0
        self.drop_candidates = []
        self.wave_view = (0.0, 1.0)
        self.slider_start.configure(to=100)
        self.slider_end.configure(to=100)
        self.slider_start.set(0)
        self.slider_end.set(0)
        self.lbl_start.configure(text="Start: 0.0s")
        self.lbl_end.configure(text="Ende: 0.0s")
        self.lbl_audio_status.configure(text="Kein Song gewählt", text_color="gray")
        self.btn_audio_preview.configure(state="disabled")
        self.refresh_manual_cuts_ui()
        self.draw_waveform()

    def load_audio_into_ui(self, path, silent=False):
        if not path or not os.path.exists(path):
            if path and not silent:
                self.show_error("Fehler", f"Audiodatei nicht gefunden:\n{path}")
            return False
        self.stop_audio_preview()
        duration = 0.0
        try:
            duration = float(librosa.get_duration(path=path))
        except Exception:
            try:
                probe = AudioFileClip(path)
                duration = float(probe.duration)
                probe.close()
            except Exception as e:
                if not silent:
                    self.show_error("Fehler", f"Konnte die Audiodatei nicht lesen:\n{os.path.basename(path)}\n\n{e}")
                return False
        if duration < 1.0:
            if not silent:
                self.show_error("Fehler", "Die Audiodatei ist kürzer als eine Sekunde.")
            return False

        self.audio_path = path
        self.audio_duration = duration
        self.slider_start.configure(to=self.audio_duration)
        self.slider_end.configure(to=self.audio_duration)
        self.slider_start.set(0)
        self.slider_end.set(self.audio_duration)
        self.wave_view = (0.0, self.audio_duration)
        self.lbl_start.configure(text="Start: 0.0s")
        self.lbl_end.configure(text=f"Ende: {self.audio_duration:.1f}s")
        if hasattr(self, "slider_overlay_sec"):
            self.slider_overlay_sec.configure(to=max(1.0, self.audio_duration))
        mins, secs = divmod(int(round(self.audio_duration)), 60)
        self.lbl_audio_status.configure(text=f"{os.path.basename(path)} ({mins}:{secs:02d})", text_color="#38bdf8")
        self.refresh_manual_cuts_ui()
        self.btn_audio_preview.configure(state="normal" if self.audio_ok else "disabled")

        self.wave_env = None
        self.wave_beats = []
        self.wave_drop = 0.0
        self.drop_candidates = []
        self.drop_scan_offset = 0.0
        self.draw_waveform()
        self.analyze_waveform_async()
        self.set_status(f"Song geladen: {os.path.basename(path)} - Wellenform wird analysiert...", None)
        return True

    def _range_changed(self):
        self.lbl_start.configure(text=f"Start: {self.slider_start.get():.1f}s")
        self.lbl_end.configure(text=f"Ende: {self.slider_end.get():.1f}s")
        self.draw_waveform()
        self.refresh_manual_cuts_ui()
        self.note_change()

    def set_range(self, start=None, end=None):
        if not self.audio_duration:
            return
        s = float(self.slider_start.get()) if start is None else float(start)
        e = float(self.slider_end.get()) if end is None else float(end)
        s = max(0.0, min(self.audio_duration, s))
        e = max(0.0, min(self.audio_duration, e))
        if e - s < 0.5:
            if end is not None and start is None:
                s = max(0.0, e - 0.5)
            else:
                e = min(self.audio_duration, s + 0.5)
                s = min(s, max(0.0, e - 0.5))
        self.slider_start.set(s)
        self.slider_end.set(e)
        self._range_changed()

    def update_start_lbl(self, val):
        self.set_range(start=float(val))

    def update_end_lbl(self, val):
        self.set_range(end=float(val))

    def analyze_waveform_async(self):
        if not self.audio_path:
            return
        path = self.audio_path
        self.wave_analysis_running = True
        self.wave_status = "Wellenform wird geladen..."

        def _hint(drop):
            base = "Links: Start | Rechts: Ende | Mausrad: Zoom | Mitte: Verschieben"
            if drop > 0:
                self.lbl_waveform_hint.configure(
                    text=f"Links: Start | Rechts: Ende | Mausrad: Zoom | KI-Drop bei {drop:.1f}s",
                    text_color="#f97316",
                )
            else:
                self.lbl_waveform_hint.configure(text=base, text_color="#94a3b8")

        def _worker():
            sr = 22050
            try:
                y, _ = librosa.load(path, sr=sr, duration=1200.0, mono=True)
            except Exception as e:
                print(f"[Waveform Error] {e}")
                y = None

            env, hop = None, 0.0
            if y is not None and len(y) >= sr // 2:
                block = max(256, int(sr * 0.02))
                n_blocks = len(y) // block
                if n_blocks >= 4:
                    env = np.abs(y[: n_blocks * block].reshape(n_blocks, block)).max(axis=1)
                    hop = block / float(sr)

            def _apply_env():
                if path != self.audio_path:
                    return
                self.wave_env = env
                self.wave_hop = hop
                self.wave_status = "Wellenform nicht verfuegbar." if env is None else ""
                self.draw_waveform()

            self._ui_after(0, _apply_env)
            if env is None:
                self._ui_after(0, lambda: setattr(self, "wave_analysis_running", False))
                return

            beats, drop = [], 0.0
            try:
                onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
                _, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=512)
                beats = [float(b) for b in librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)]
            except Exception as e:
                print(f"[Waveform Beats] {e}")
            try:
                drop = float(ai_detect_beat_drop(y, sr, len(y) / float(sr)))
            except Exception as e:
                print(f"[Waveform Drop] {e}")
            del y

            def _apply_beats():
                if path != self.audio_path:
                    return
                self.wave_analysis_running = False
                self.wave_beats = beats
                self.wave_drop = drop
                self.draw_waveform()
                _hint(drop)
                self.set_status(
                    f"Analyse fertig: {len(beats)} Beats"
                    + (f", KI-Drop bei {drop:.1f}s" if drop > 0 else "")
                    + ". Bereich in der Wellenform waehlen.",
                    None,
                )

            self._ui_after(0, _apply_beats)

        threading.Thread(target=_worker, daemon=True).start()

    def _wave_view(self):
        dur = self.audio_duration
        v0, v1 = getattr(self, "wave_view", (0.0, dur))
        if not dur:
            return 0.0, 1.0
        span = max(0.05, min(dur, v1 - v0))
        v0 = max(0.0, min(dur - span, v0))
        return v0, v0 + span

    def _wave_set_view(self, v0, v1):
        dur = self.audio_duration
        if not dur:
            return
        span = max(0.05, min(dur, v1 - v0))
        v0 = max(0.0, min(dur - span, v0))
        self.wave_view = (v0, v0 + span)
        self.draw_waveform()

    def on_waveform_wheel(self, event):
        if not self.audio_duration:
            return
        v0, v1 = self._wave_view()
        t = self._wave_time_from_x(event)
        if t is None:
            return
        span = v1 - v0
        factor = 0.8 if event.delta > 0 else 1.25
        new_span = max(0.08, min(self.audio_duration, span * factor))
        ratio = (t - v0) / span if span > 0 else 0.5
        new_v0 = t - ratio * new_span
        self._wave_set_view(new_v0, new_v0 + new_span)

    def on_waveform_pan(self, event):
        if not self.audio_duration:
            return
        v0, v1 = self._wave_view()
        span = v1 - v0
        w = self._wave_width()
        delta_t = -(event.x - self._pan_last_x) / float(w) * span if w else 0
        self._pan_last_x = event.x
        self._wave_set_view(v0 + delta_t, v0 + delta_t + span)

    def on_waveform_pan_start(self, event):
        self._pan_last_x = event.x

    def on_waveform_reset_view(self, event=None):
        self.wave_view = (0.0, self.audio_duration)
        self.draw_waveform()

    def _wave_width(self):
        canvas = self.wave_canvas
        w = canvas.winfo_width()
        if w <= 2:
            w = canvas.winfo_reqwidth()
        return max(300, w)

    def draw_waveform(self):
        if not hasattr(self, "wave_canvas"):
            return
        canvas = self.wave_canvas
        canvas.delete("all")
        w = self._wave_width()
        h = canvas.winfo_height()
        if h <= 2:
            h = canvas.winfo_reqheight() or 70
        if w <= 2 or h <= 2:
            return

        dur = self.audio_duration
        if not dur or self.wave_env is None or len(self.wave_env) == 0:
            if not dur:
                msg = (
                    "Song wählen"
                    + (" oder hierher ziehen" if self.dnd_enabled else "")
                    + " - dann Bereich hier markieren"
                )
            else:
                msg = getattr(self, "wave_status", "") or "Wellenform wird analysiert..."
            canvas.create_text(w // 2, h // 2, text=msg, fill="#475569", font=("Arial", 10))
            return

        env = self.wave_env
        hop = max(1e-4, self.wave_hop)
        mid = h / 2.0
        max_v = float(np.percentile(env, 98)) or 1.0
        start_offset = self.drop_scan_offset or 0.0

        v0, v1 = self._wave_view()
        span = max(1e-6, v1 - v0)

        def x_of(t):
            return int((t - v0) / span * w)

        for b in self.wave_beats:
            x = x_of(b)
            if 0 <= x < w:
                canvas.create_line(x, 0, x, h, fill="#16243b")

        top_pts = []
        bot_pts = []
        for x in range(0, w, 1):
            t_a = v0 + (x / float(w)) * span
            t_b = v0 + ((x + 1) / float(w)) * span
            i0 = max(0, min(len(env) - 1, int(t_a / hop)))
            i1 = max(i0 + 1, min(len(env), int(t_b / hop) + 1))
            seg = env[i0:i1]
            v = float(np.max(seg)) / max_v if len(seg) else 0.0
            amp = min(1.0, v) * (mid - 2)
            top_pts.extend((x, mid - amp))
            bot_pts.extend((x, mid + amp))

        if top_pts:
            canvas.create_polygon(top_pts + list(reversed(bot_pts)), fill="#38bdf8", outline="")

        xs = x_of(self.slider_start.get())
        xe = x_of(self.slider_end.get())
        if xs > 0:
            canvas.create_rectangle(0, 0, xs, h, fill="#020617", stipple="gray50", outline="")
        if xe < w:
            canvas.create_rectangle(xe, 0, w, h, fill="#020617", stipple="gray50", outline="")

        canvas.create_line(xs, 0, xs, h, fill="#22c55e", width=2)
        canvas.create_line(xe, 0, xe, h, fill="#f97316", width=2)

        canvas.create_text(6, h - 9, text=f"{v0:.2f}s - {v1:.2f}s", fill="#475569", font=("Consolas", 9), anchor="w")

        if self.wave_drop > 0:
            xd = x_of(self.wave_drop)
            if 0 <= xd < w:
                canvas.create_line(xd, 0, xd, h, fill="#ef4444", width=2)
                label_x = xd + 4 if xd < w - 46 else xd - 4
                canvas.create_text(
                    label_x,
                    8,
                    text="DROP",
                    fill="#ef4444",
                    font=("Arial", 8, "bold"),
                    anchor="w" if label_x > xd else "e",
                )

        for cand in self.drop_candidates:
            t = start_offset + cand["time"]
            x = x_of(t)
            if not (0 <= x < w):
                continue
            if cand.get("is_best"):
                canvas.create_line(x, 0, x, h, fill="#f0abfc", width=3)
                canvas.create_oval(x - 5, 2, x + 5, 12, fill="#f0abfc", outline="")
                canvas.create_text(
                    x + 6 if x < w - 60 else x - 6,
                    h - 9,
                    text="BEST",
                    fill="#f0abfc",
                    font=("Arial", 8, "bold"),
                    anchor="w" if x < w - 60 else "e",
                )
            else:
                canvas.create_line(x, 0, x, h, fill="#a855f7", width=1, dash=(3, 3))
                canvas.create_oval(x - 3, 3, x + 3, 9, fill="#a855f7", outline="")

        if self.wave_playhead is not None:
            self._draw_playhead(self.wave_playhead)

    def _draw_playhead(self, t_abs):
        self.wave_playhead = t_abs
        if not hasattr(self, "wave_canvas"):
            return
        canvas = self.wave_canvas
        canvas.delete("playhead")
        self.wave_playhead = None
        if t_abs is None or not self.audio_duration:
            return
        w = self._wave_width()
        h = canvas.winfo_height()
        if h <= 2:
            h = canvas.winfo_reqheight() or 70
        if w <= 2 or h <= 2:
            return
        v0, v1 = self._wave_view()
        x = int((t_abs - v0) / max(1e-6, v1 - v0) * w)
        if not (0 <= x < w):
            return
        canvas.create_line(x, 0, x, h, fill="#facc15", width=2, tags="playhead")
        canvas.create_oval(x - 4, 0, x + 4, 8, fill="#facc15", outline="", tags="playhead")
        self.wave_playhead = t_abs

    def clear_playhead(self):
        self.wave_playhead = None
        if hasattr(self, "wave_canvas"):
            self.wave_canvas.delete("playhead")

    def _wave_time_from_x(self, event):
        if not self.audio_duration:
            return None
        v0, v1 = self._wave_view()
        frac = max(0.0, min(1.0, event.x / float(self._wave_width())))
        return max(0.0, min(self.audio_duration, v0 + frac * (v1 - v0)))

    def on_waveform_click(self, event):
        t = self._wave_time_from_x(event)
        if t is None:
            return
        self.set_range(start=t)
        if self.is_preview_playing or self._audio_preview_loading:
            self.start_audio_preview()

    def on_waveform_right_click(self, event):
        t = self._wave_time_from_x(event)
        if t is None:
            return
        self.set_range(end=t)

    # =====================================================================
    # Drop-Kandidaten & Best-Moment
    # =====================================================================
    def scan_drop_candidates_ui(self):
        if not self.audio_path or not os.path.exists(self.audio_path):
            self.show_error("Hinweis", "Bitte zuerst eine Audio-Datei auswählen.")
            return

        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        scan_len = max(1.0, end_t - start_t)
        if scan_len < 4.0:
            self.show_error("Hinweis", "Der Auswahlbereich ist zu kurz (mindestens 4 Sekunden).")
            return

        self.btn_candidates.configure(state="disabled", text="Analysiere...")
        self.set_status("KI durchsucht den Auswahlbereich nach Drop-Kandidaten...", 0.25)

        def _worker():
            t0 = time.time()
            try:
                y, sr = librosa.load(self.audio_path, offset=start_t, duration=scan_len, sr=22050)
                found = ai_find_drop_candidates(y, sr, len(y) / float(sr), max_candidates=8)
            except Exception as e:
                print(f"[Candidate Scan Error] {e}")
                found = []

            for item in found:
                item["abs_time"] = start_t + item["time"]

            def _apply():
                self.btn_candidates.configure(state="normal", text="Drop-Kandidaten suchen")
                self.drop_candidates = found
                self.drop_scan_offset = start_t
                self.draw_waveform()

                if not found:
                    self.set_status("Keine Drop-Kandidaten im Auswahlbereich gefunden.", 0.0)
                    return

                best = found[0]
                self.wave_drop = best["abs_time"]
                self.slider_overlay_sec.set(best["time"])
                self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {best['time']:.1f}s")
                self.overlay_start_mode.set("custom")
                self.set_status(
                    f"{len(found)} Drop-Kandidaten | bester bei {best['time']:.1f}s ({time.time() - t0:.1f}s)", 0.0
                )
                self.show_drop_candidates(start_t, scan_len)

            self._ui_after(0, _apply)

        threading.Thread(target=_worker, daemon=True).start()

    def show_drop_candidates(self, scan_start, scan_len):
        if self._candidate_win is not None:
            try:
                if self._candidate_win.winfo_exists():
                    self._candidate_win.destroy()
            except Exception:
                pass

        win = ctk.CTkToplevel(self)
        self._candidate_win = win
        win.title("Drop-Kandidaten")
        win.resizable(False, False)
        win.transient(self)

        ctk.CTkLabel(win, text="Drop-Kandidaten", font=("Arial", 17, "bold")).pack(pady=(16, 2))
        ctk.CTkLabel(
            win,
            text=f"Auswahlbereich: {scan_start:.1f}s - {scan_start + scan_len:.1f}s",
            font=("Arial", 11),
            text_color="#94a3b8",
        ).pack(pady=(0, 2))
        ctk.CTkLabel(
            win,
            text="Bester Kandidat ist bereits gesetzt. Zeile anklicken zum Uebernehmen.",
            font=("Arial", 11),
            text_color="#38bdf8",
        ).pack(pady=(0, 10))

        rows = ctk.CTkFrame(win, fg_color="transparent")
        rows.pack(fill="x", padx=16)

        for idx, cand in enumerate(self.drop_candidates):
            conf = float(cand.get("confidence", 0.0))
            is_best = bool(cand.get("is_best"))

            row = ctk.CTkFrame(rows, fg_color="transparent")
            row.pack(fill="x", pady=2)

            tag = "BEST" if is_best else f"#{idx + 1}"
            color = "#f0abfc" if is_best else "#e2e8f0"

            ctk.CTkButton(
                row,
                text=f"{tag:<5}",
                width=58,
                height=30,
                fg_color="#7e22ce" if is_best else "#334155",
                hover_color="#6b21a8" if is_best else "#475569",
                command=lambda c=cand: self._apply_drop_candidate(c),
            ).pack(side="left", padx=(0, 8))

            ctk.CTkLabel(
                row, text=f"{cand['time']:>6.2f}s", width=70, anchor="w", font=("Consolas", 13, "bold"), text_color=color
            ).pack(side="left")

            bar = ctk.CTkProgressBar(row, width=120, height=14, progress_color="#a855f7")
            bar.pack(side="left", padx=8)
            bar.set(conf)

            ctk.CTkLabel(
                row, text=f"{conf * 100:>3.0f}%", width=40, anchor="w", font=("Consolas", 11), text_color="#94a3b8"
            ).pack(side="left")

            note = "Intro-Regel" if cand.get("intro_promoted") else ""
            ctk.CTkLabel(row, text=note, width=90, anchor="w", font=("Arial", 10), text_color="#38bdf8").pack(
                side="left", padx=6
            )

            ctk.CTkLabel(
                row, text=f"Sprung {cand.get('jump', 0):.2f}", anchor="e", font=("Arial", 10), text_color="#475569"
            ).pack(side="right", padx=6)

        ctk.CTkButton(
            win,
            text="Schließen",
            command=lambda: (win.destroy(), setattr(self, "_candidate_win", None)),
            fg_color="#444444",
            hover_color="#555555",
            height=34,
            width=150,
        ).pack(pady=12)
        self._center_window(win, min_w=480)

    def _apply_drop_candidate(self, cand):
        t = float(cand["time"])
        self.slider_overlay_sec.set(t)
        self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {t:.1f}s")
        self.overlay_start_mode.set("custom")
        self.wave_drop = float(cand.get("abs_time", self.drop_scan_offset + t))
        self.draw_waveform()
        self.set_status(f"Drop-Kandidat bei {t:.1f}s uebernommen.", 0.0)

    def find_best_moment_ui(self):
        if not self.audio_path or not os.path.exists(self.audio_path):
            self.show_error("Hinweis", "Bitte zuerst eine Audio-Datei auswählen.")
            return

        target_len = float(self.best_moment_len_var.get().rstrip("s"))

        def _worker():
            t0 = time.time()
            self.set_status("KI sucht die energiereichste Passage...", 0.3)
            result = ai_find_best_moment(self.audio_path, target_len)

            def _apply():
                if not result:
                    self.set_status("Keine geeignete Passage gefunden.", 0.0)
                    return
                start, end, drop = result
                self.set_range(start=start, end=end)
                if start < drop < end:
                    rel = drop - start
                    self.slider_overlay_sec.set(rel)
                    self.lbl_overlay_sec.configure(text=f"Ab Sekunde: {rel:.1f}s")
                    self.wave_drop = drop
                    self.draw_waveform()
                self.set_status(f"Bester Hook: {start:.1f}s - {end:.1f}s ({time.time() - t0:.1f}s)", 0.0)

            self._ui_after(0, _apply)

        threading.Thread(target=_worker, daemon=True).start()

    # =====================================================================
    # Asynchrone Audio-Vorschau (blockiert niemals den UI-Thread)
    # =====================================================================
    def toggle_audio_preview(self):
        if self.is_preview_playing or self._audio_preview_loading:
            self.stop_audio_preview()
        else:
            self.start_audio_preview()

    def start_audio_preview(self):
        if not self.audio_ok or not self.audio_path or not os.path.exists(self.audio_path):
            return

        self.stop_audio_preview()

        self._audio_preview_req_id += 1
        req_id = self._audio_preview_req_id
        self._audio_preview_loading = True

        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        dur = max(0.5, end_t - start_t)
        audio_source_path = self.audio_path
        mixer_sr = get_mixer_sample_rate(44100)

        self.btn_audio_preview.configure(text="Lade...", fg_color="#7c3aed", hover_color="#5b21b6")

        def _extract_worker():
            temp_preview = None
            extracted_ok = False
            try:
                fd, temp_preview = tempfile.mkstemp(prefix="autoedit_prev_", suffix=".wav")
                os.close(fd)
            except Exception:
                temp_preview = os.path.join(
                    tempfile.gettempdir(), f"autoedit_prev_{int(time.time() * 1000)}_{req_id}.wav"
                )

            try:
                cmd = [
                    self.ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{start_t:.3f}",
                    "-i",
                    audio_source_path,
                    "-t",
                    f"{dur:.3f}",
                    "-vn",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    str(mixer_sr),
                    "-ac",
                    "2",
                    temp_preview,
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
                if res.returncode == 0 and os.path.exists(temp_preview) and os.path.getsize(temp_preview) > 44:
                    extracted_ok = True
                elif req_id == self._audio_preview_req_id and not self._closing:
                    cmd2 = [
                        self.ffmpeg_exe,
                        "-y",
                        "-i",
                        audio_source_path,
                        "-ss",
                        f"{start_t:.3f}",
                        "-t",
                        f"{dur:.3f}",
                        "-vn",
                        "-c:a",
                        "pcm_s16le",
                        "-ar",
                        str(mixer_sr),
                        "-ac",
                        "2",
                        temp_preview,
                    ]
                    res2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
                    if res2.returncode == 0 and os.path.exists(temp_preview) and os.path.getsize(temp_preview) > 44:
                        extracted_ok = True
            except Exception:
                extracted_ok = False

            def _start_on_ui():
                if self._closing or req_id != self._audio_preview_req_id:
                    if temp_preview and os.path.exists(temp_preview):
                        try:
                            os.remove(temp_preview)
                        except Exception:
                            pass
                    return

                self._audio_preview_loading = False
                try:
                    if extracted_ok:
                        self.current_preview_file = temp_preview
                        pygame.mixer.music.load(temp_preview)
                        pygame.mixer.music.play()
                        effective_base_t = start_t
                        end_limit_t = start_t + dur
                    else:
                        if temp_preview and os.path.exists(temp_preview):
                            try:
                                os.remove(temp_preview)
                            except Exception:
                                pass
                        effective_base_t, _seek_ok = start_pygame_fallback_playback(
                            pygame.mixer.music, audio_source_path, start_t
                        )
                        end_limit_t = min(self.audio_duration or (effective_base_t + dur), start_t + dur)

                    self.is_preview_playing = True
                    self._preview_base_t = float(effective_base_t)
                    self._preview_end_t = float(end_limit_t)
                    self._preview_t0 = float(time.perf_counter())
                    self.btn_audio_preview.configure(text="Pause", fg_color="#c026d3", hover_color="#9333ea")

                    def check_finished():
                        if not self.is_preview_playing or req_id != self._audio_preview_req_id:
                            return
                        if not pygame.mixer.music.get_busy():
                            self.stop_audio_preview()
                            return

                        # Monotone Spielzeit seit play() (vermeidet doppeltes Addieren bei Fallback/get_pos)
                        pos = self._preview_base_t + (time.perf_counter() - self._preview_t0)
                        if pos >= self._preview_end_t:
                            self.stop_audio_preview()
                            return

                        self._draw_playhead(pos)
                        self.lbl_playback_time.configure(text=f"{pos:.1f}s / {self._preview_end_t:.1f}s")
                        self._preview_check_job = self.after(50, check_finished)

                    self._preview_check_job = self.after(50, check_finished)
                except Exception as e:
                    self.show_error(
                        "Preview-Fehler", f"Konnte Audio nicht abspielen:\n{os.path.basename(audio_source_path)}\n\n{e}"
                    )
                    self.stop_audio_preview()

            self._ui_after(0, _start_on_ui)

        threading.Thread(target=_extract_worker, daemon=True).start()

    def stop_audio_preview(self):
        self._audio_preview_req_id += 1
        self._audio_preview_loading = False
        if self._preview_check_job is not None:
            try:
                self.after_cancel(self._preview_check_job)
            except Exception:
                pass
            self._preview_check_job = None
        try:
            if self.audio_ok:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
        except Exception:
            pass
        if getattr(self, "current_preview_file", None) and os.path.exists(self.current_preview_file):
            try:
                os.remove(self.current_preview_file)
            except Exception:
                pass
            self.current_preview_file = None
        self.is_preview_playing = False
        self.clear_playhead()
        if hasattr(self, "lbl_playback_time"):
            self.lbl_playback_time.configure(text="")
        if hasattr(self, "btn_audio_preview"):
            self.btn_audio_preview.configure(text="Vorhören", fg_color="#2b719e", hover_color="#1f5375")

    # =====================================================================
    # EDL / XML / Audacity / Reaper Timeline-Export
    # =====================================================================
    def export_timeline_ui(self):
        """Exportiert Beats, Drops und (manuelle) Cuts als EDL, Premiere/Resolve XML, Audacity oder Reaper."""
        if not self.audio_path or not os.path.exists(self.audio_path):
            self.show_error("Hinweis", "Bitte zuerst eine Musik-Datei auswählen.")
            return
        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        if end_t - start_t < 1.0:
            self.show_error("Fehler", "Der Musik-Bereich muss mindestens eine Sekunde lang sein.")
            return

        base = os.path.splitext(os.path.basename(self.audio_path))[0][:40].strip() or "autoedit"
        initial_dir = self._last_dir("last_output_dir") or os.path.dirname(self.audio_path)
        out_path = filedialog.asksaveasfilename(
            title="Timeline / Marker exportieren (Resolve, Premiere, Audacity, Reaper)",
            initialdir=initial_dir or None,
            initialfile=f"{base}_timeline.edl",
            defaultextension=".edl",
            filetypes=[
                ("DaVinci Resolve / Premiere EDL (CMX 3600)", "*.edl"),
                ("Premiere Pro / DaVinci Resolve XML (XMEML)", "*.xml"),
                ("Audacity Marker Labels (.txt)", "*.txt"),
                ("Reaper Marker CSV (.csv)", "*.csv"),
            ],
        )
        if not out_path:
            return
        self._remember_dir("last_output_dir", out_path)

        settings_snap = self.collect_render_settings()
        manual_cuts = settings_snap.get("manual_cuts")
        mode = self.mode_var.get()
        fps = int(settings_snap["fps"])
        orientation = settings_snap["orientation"]
        res_choice = settings_snap["res_choice"]
        video_paths = list(settings_snap["video_paths"])
        audio_path = settings_snap["audio_path"]
        wave_beats_snap = list(self.wave_beats or [])
        wave_drop_snap = float(self.wave_drop or 0.0)

        self.set_status("Berechne Beats & exportiere Timeline-Datei...", 0.25)

        def _worker():
            try:
                media_sizes = []
                for fp in list(dict.fromkeys(video_paths)):
                    w, h, _ = probe_media_info(fp, cache=self._media_info_cache)
                    if w > 0 and h > 0:
                        media_sizes.append((w, h))
                tw, th = resolve_target_resolution(media_sizes, res_choice, orientation, proxy=False)

                if manual_cuts:
                    cut_times = list(manual_cuts)
                    eff_dur = max(0.5, end_t - start_t)
                    edit_offset = 0.0
                    drop_rel = (wave_drop_snap - start_t) if (start_t < wave_drop_snap < end_t) else None
                    beats_rel = [b - start_t for b in wave_beats_snap if start_t < b < end_t]
                    is_manual = True
                else:
                    info = analyze_cuts_for_range(
                        audio_path=audio_path,
                        start_t=start_t,
                        end_t=end_t,
                        mode="onsets" if mode == "onsets" else "auto",
                        pace_choice=settings_snap["pace_choice"],
                        enable_snap=settings_snap["enable_snap"],
                        preroll_choice=settings_snap["preroll_choice"],
                        ai_audio_analysis=settings_snap["ai_audio_analysis"],
                    )
                    cut_times = info["cut_times"]
                    beats_rel = info["beat_times"]
                    drop_rel = info["drop_time"]
                    edit_offset = info["edit_offset"]
                    eff_dur = info["effective_duration"]
                    is_manual = False

                result = export_timeline(
                    out_path=out_path,
                    title=base,
                    cut_times=cut_times,
                    total_duration=eff_dur,
                    fps=fps,
                    width=tw,
                    height=th,
                    clip_paths=video_paths,
                    audio_path=audio_path,
                    audio_start=start_t + edit_offset,
                    drop_time=drop_rel,
                    beat_times=beats_rel,
                    is_manual=is_manual,
                )

                self.set_status(
                    f"Timeline exportiert ({result['format'].upper()}): "
                    f"{result['events']} Cuts, {result['markers']} Marker -> {os.path.basename(out_path)}",
                    1.0,
                )
                self.show_info(
                    "Timeline exportiert",
                    f"Datei erfolgreich gespeichert:\n{out_path}\n\n"
                    f"Format: {result['format'].upper()}\n"
                    f"Schnitt-Events: {result['events']}\n"
                    f"Marker (Beats/Drops/Cuts): {result['markers']}",
                )
            except Exception as e:
                traceback.print_exc()
                self.set_status(f"Timeline-Export fehlgeschlagen: {e}", 0.0)
                self.show_error("Export-Fehler", f"Timeline konnte nicht exportiert werden:\n{e}")

        threading.Thread(target=_worker, daemon=True).start()

    # =====================================================================
    # Cancellation & Post-Actions
    # =====================================================================
    def cancel_generation(self):
        self.is_cancelled = True
        self.set_status("Abbruch angefordert... Bereinige Prozesse.", 0.0)

    def open_output_folder(self):
        if self.last_rendered_path and os.path.exists(self.last_rendered_path):
            subprocess.Popen(f'explorer /select,"{os.path.normpath(self.last_rendered_path)}"')
        else:
            self.show_error("Fehler", "Kein erstelltes Video gefunden.")

    def play_output_video(self):
        if self.last_rendered_path and os.path.exists(self.last_rendered_path):
            os.startfile(self.last_rendered_path)
        else:
            self.show_error("Fehler", "Video-Datei existiert nicht.")

    # =====================================================================
    # Generation Workflow
    # =====================================================================
    def _render_busy(self):
        return str(self.btn_generate.cget("state")) == "disabled"

    def _cuts_unusable_message(self, action):
        problem = self.manual_cuts_problem() or "Die gespeicherten Cuts sind nicht verwendbar."
        extra = ""
        if "Cuts liegen zwischen" in problem:
            extra = (
                "\n\nMit 'Bereich laden' in Punkt 3 stellst du Start und Ende auf den "
                "aufgezeichneten Bereich zurueck."
            )
        elif "Checkbox" in problem:
            extra = "\n\nSetze das Haekchen 'Beim Rendern verwenden' in Punkt 3."
        return f"{action} kann mit deinen Cuts gerade nicht laufen:\n\n{problem}{extra}"

    def start_generation(self):
        if self._render_busy():
            return
        inputs = self._collect_render_inputs()
        if not inputs:
            return
        start_t, end_t = inputs

        mode = self.mode_var.get()
        saved_cuts = self.effective_manual_cuts()

        if not saved_cuts and mode == "manual" and len(self.manual_cuts) >= 2:
            self.show_info(
                "Cuts vorhanden, aber nicht verwendbar", self._cuts_unusable_message("Der Render")
            )
            return

        if not saved_cuts and mode == "manual":
            if not messagebox.askokcancel(
                "Manueller Modus",
                "Im manuellen Modus tippst du die Schnitte selbst zur Musik.\n\n"
                "Gleich startet die Aufnahme. Nach dem Pruefen der Cuts wird das "
                "Video automatisch gerendert.",
            ):
                return
            out_path = self._ask_output_path("Video speichern als")
            if not out_path:
                return
            self.start_manual_recording(render_after=out_path)
            return

        out_path = self._ask_output_path("Video speichern als")
        if not out_path:
            return
        self._launch_render(start_t, end_t, out_path, mode, proxy=False)

    def _launch_render(self, start_t, end_t, out_path, mode, proxy=False):
        self.is_cancelled = False
        self._set_render_buttons(True)
        self.post_action_frame.pack_forget()
        self.set_eta("")
        render_settings = self.collect_render_settings()
        cuts = render_settings.get("manual_cuts")
        if cuts:
            self.set_status(f"Starte Render mit {max(0, len(cuts) - 2)} gespeicherten Cuts...", 0.03)
            mode = "manual"
        else:
            self.set_status("Starte Beat-Analyse & Vorbereitung...", 0.03)
        threading.Thread(
            target=self.generate_edit,
            args=(start_t, end_t, out_path),
            kwargs={"mode": mode, "proxy": proxy, "settings": render_settings},
            daemon=True,
        ).start()

    def _collect_render_inputs(self):
        if not self.video_paths:
            self.show_error("Fehler", "Bitte wähle mindestens ein Video oder Bild aus.")
            return None
        missing = [p for p in self.video_paths if not os.path.exists(p)]
        if missing:
            self.show_error(
                "Fehler",
                f"{len(missing)} Mediendatei(en) existieren nicht mehr, z. B.:\n"
                f"{missing[0]}\n\nBitte aus der Liste entfernen.",
            )
            return None
        if not self.audio_path or not os.path.exists(self.audio_path):
            self.show_error("Fehler", "Bitte wähle eine Musik-Datei aus.")
            return None
        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        if end_t - start_t < 1.0:
            self.show_error("Fehler", "Der Musik-Bereich muss mindestens eine Sekunde lang sein.")
            return None
        return start_t, end_t

    def collect_render_settings(self):
        videos = list(self.video_paths)
        if self.shuffle_var.get():
            random.shuffle(videos)
        return {
            "audio_path": self.audio_path,
            "video_paths": videos,
            "overlay_img_path": self.overlay_img_path,
            "manual_cuts": self.effective_manual_cuts(),
            "orientation": self.orient_var.get(),
            "scale_mode": self.scale_mode_var.get(),
            "pace_choice": self.pace_var.get(),
            "fps": int(self.fps_var.get()),
            "clip_audio_setting": self.clip_audio_var.get(),
            "enable_fade_out": self.fade_out_var.get(),
            "apply_cinematic_lut": self.fx_cinematic_lut.get(),
            "enable_auto_loudness": self.auto_loudness_var.get(),
            "quality_str": self.quality_var.get(),
            "res_choice": self.res_var.get(),
            "fx_intensity": float(self.slider_fx_intensity.get()) / 100.0,
            "allow_shake": self.fx_shake.get(),
            "allow_bloom": self.fx_bloom_flash.get(),
            "allow_punch": self.fx_punch_zoom.get(),
            "allow_vignette": self.fx_vignette.get(),
            "allow_speedramp": self.fx_speedramp.get(),
            "fx_cadence": self.fx_cadence_var.get(),
            "effect_set": self.effect_set_var.get(),
            "fx_grain": self.fx_grain.get(),
            "fx_collage": self.fx_collage.get(),
            "fx_spin": self.fx_spin.get(),
            "fx_zoom_blur": self.fx_zoom_blur.get(),
            "enable_snap": self.snap_jitter_var.get(),
            "preroll_choice": self.preroll_var.get(),
            "ai_audio_analysis": self.ai_audio_analysis_var.get(),
            "ai_reframe": self.ai_reframe_var.get(),
            "enable_overlay": self.enable_overlay_var.get(),
            "overlay_start_type": self.overlay_start_mode.get(),
            "overlay_corner_mode": self.overlay_corner_var.get(),
            "overlay_size_str": self.overlay_size_var.get(),
            "overlay_speed_val": float(self.slider_ov_speed.get()),
            "overlay_opacity_val": float(self.slider_ov_opacity.get()) / 100.0,
            "overlay_circular": self.overlay_circle_cut_var.get(),
            "overlay_manual_sec": float(self.slider_overlay_sec.get()),
        }

    def _set_render_buttons(self, busy):
        state = "disabled" if busy else "normal"
        for btn in (
            self.btn_generate,
            self.btn_proxy,
            self.btn_batch,
            getattr(self, "btn_record", None),
        ):
            if btn is not None:
                btn.configure(state=state)
        self.btn_cancel.configure(state="normal" if busy else "disabled")

    def start_proxy_render(self):
        if self._render_busy():
            return
        inputs = self._collect_render_inputs()
        if not inputs:
            return
        start_t, end_t = inputs

        mode = self.mode_var.get()
        if mode == "manual" and not self.effective_manual_cuts():
            self.show_info(
                "Hinweis",
                self._cuts_unusable_message("Die Schnell-Vorschau")
                if len(self.manual_cuts) >= 2
                else "Im manuellen Modus braucht die Vorschau aufgenommene Cuts.\n\n"
                "Nutze 'Jetzt aufnehmen' in Punkt 3.",
            )
            return

        out_path = os.path.join(tempfile.gettempdir(), f"autoedit_preview_{int(time.time())}.mp4")
        self._launch_render(start_t, end_t, out_path, mode, proxy=True)

    def start_batch_export(self):
        if self._render_busy():
            return
        inputs = self._collect_render_inputs()
        if not inputs:
            return
        start_t, end_t = inputs

        mode = self.mode_var.get()
        if mode == "manual" and not self.effective_manual_cuts():
            self.show_info(
                "Hinweis",
                self._cuts_unusable_message("Der Batch-Export")
                if len(self.manual_cuts) >= 2
                else "Im manuellen Modus braucht der Batch-Export aufgenommene Cuts.\n\n"
                "Nutze 'Jetzt aufnehmen' in Punkt 3.",
            )
            return

        dialog = ctk.CTkInputDialog(
            title="Batch-Export",
            text="Wie viele Varianten rendern? (1-50, jede mit neu gemischter Clip-Reihenfolge)",
        )
        raw = dialog.get_input()
        if not raw:
            return
        try:
            count = int(str(raw).strip())
        except ValueError:
            self.show_error("Fehler", "Bitte eine ganze Zahl eingeben.")
            return
        count = max(1, min(50, count))

        folder = filedialog.askdirectory(
            title="Zielordner für Batch-Export wählen", initialdir=self._last_dir("last_output_dir") or None
        )
        if not folder:
            return
        self._remember_dir("last_output_dir", folder)

        base_name = os.path.splitext(os.path.basename(self.audio_path))[0][:40] or "edit"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.is_cancelled = False
        self.batch_running = True
        self.post_action_frame.pack_forget()
        self.set_eta("")
        self._set_render_buttons(True)
        render_settings = self.collect_render_settings()
        if render_settings.get("manual_cuts"):
            mode = "manual"

        def _worker():
            done = 0
            last_out = None
            try:
                for i in range(count):
                    if self.is_cancelled:
                        break
                    shuffled = list(render_settings["video_paths"])
                    random.shuffle(shuffled)
                    variant_settings = dict(render_settings)
                    variant_settings["video_paths"] = shuffled
                    variant_settings["variant"] = i
                    out_path = os.path.join(folder, f"{base_name}_{stamp}_v{i + 1:02d}.mp4")
                    ok = self.generate_edit(
                        start_t,
                        end_t,
                        out_path,
                        mode=mode,
                        proxy=False,
                        batch_label=f"Batch {i + 1}/{count}",
                        settings=variant_settings,
                    )
                    if ok:
                        done += 1
                        last_out = out_path
            finally:
                self.batch_running = False
                self.set_eta("")
                if self.is_cancelled:
                    self.set_status(f"Batch abgebrochen ({done}/{count} fertig).", 0.0)
                else:
                    self.set_status(f"Batch-Export fertig: {done}/{count} Videos in {folder}", 1.0)
                    if last_out:
                        self.show_render_done(last_out, extra_msg=f"{done} Videos im Ordner:\n{folder}")
                self._ui_after(0, lambda: self._set_render_buttons(False))

        threading.Thread(target=_worker, daemon=True).start()

    def generate_edit(
        self,
        start_t,
        end_t,
        out_path,
        custom_beat_times=None,
        mode="auto",
        pre_master_audio=None,
        proxy=False,
        batch_label=None,
        settings=None,
    ):
        self.render_finished.clear()
        cfg = settings if settings is not None else self.collect_render_settings()
        prefix = f"{batch_label} | " if batch_label else ""

        def _on_done(rendered_path, elapsed_total, is_proxy, b_label, stats_note):
            self.last_rendered_path = rendered_path
            if is_proxy:
                self.set_status(f"Vorschau fertig ({format_eta(elapsed_total)}, {stats_note}) - wird abgespielt.", 1.0)
                self._ui_after(0, lambda: self._open_file(rendered_path))
            else:
                self.set_status(
                    f"{prefix}Fertig in {format_eta(elapsed_total)} ({stats_note}): {os.path.basename(rendered_path)}",
                    1.0,
                )
                if not b_label:
                    self.show_render_done(rendered_path, extra_msg=stats_note)
                self._ui_after(0, lambda: self.post_action_frame.pack(side="left", padx=(14, 0)))

        def _on_error(msg):
            self.show_error("Fehler beim Rendern", f"{msg}\n\nDetails stehen in der Konsole.")

        try:
            return execute_render_pipeline(
                start_t=start_t,
                end_t=end_t,
                out_path=out_path,
                settings=cfg,
                ffmpeg_exe=self.ffmpeg_exe,
                image_cache=self.source_image_cache,
                media_info_cache=self._media_info_cache,
                custom_beat_times=custom_beat_times,
                mode=mode,
                pre_master_audio=pre_master_audio,
                proxy=proxy,
                batch_label=batch_label,
                is_cancelled=lambda: self.is_cancelled,
                set_status=self.set_status,
                set_eta=self.set_eta,
                register_temp_dir=self.register_temp_dir,
                cleanup_temp_dir=self.cleanup_temp_dir,
                on_render_done=_on_done,
                on_error=_on_error,
            )
        finally:
            self.render_finished.set()
            if not self.batch_running:
                self._ui_after(0, lambda: self._set_render_buttons(False))

    def _open_file(self, path):
        try:
            os.startfile(path)
        except Exception as e:
            self.show_error("Fehler", f"Datei konnte nicht geoeffnet werden:\n{e}")


def _run_selftest(app, media_dir):
    """Build-Pruefung: AUTOEDIT_SELFTEST=<ordner mit clip.mp4 + song.wav> rendert einen kurzen Edit."""

    def _go():
        try:
            files = sorted(os.listdir(media_dir))
            app.add_media_paths([os.path.join(media_dir, f) for f in files])
            song = next(os.path.join(media_dir, f) for f in files if f.lower().endswith(AUDIO_EXTS))
            app.load_audio_into_ui(song)
            app.set_range(start=0.0, end=min(8.0, app.audio_duration))
            app.fps_var.set(30)
            app.clip_audio_var.set(CLIP_AUDIO_OPTIONS[1])
            out = os.path.join(media_dir, "selftest_out.mp4")
            ok = app.generate_edit(
                0.0, float(app.slider_end.get()), out, mode="auto", settings=app.collect_render_settings()
            )
            print(
                f"[SELFTEST] render ok={ok} exists={os.path.exists(out)} "
                f"size={os.path.getsize(out) if os.path.exists(out) else 0}"
            )
        except Exception:
            print("[SELFTEST] FAILED")
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            app.after(500, app.destroy)

    app.show_render_done = lambda *a, **k: None
    app.show_error = lambda title, msg: print(f"[SELFTEST] error dialog: {title}: {msg}")
    app.after(1500, _go)


def main():
    app = EditMakerApp()
    if os.environ.get("AUTOEDIT_SELFTEST"):
        _run_selftest(app, os.environ["AUTOEDIT_SELFTEST"])
    app.mainloop()
