"""Manual cut recorder, latency calibration, cut review player, and 3-second Drop effect live preview."""

import os
import subprocess
import tempfile
import threading
import time
from tkinter import Canvas, messagebox

import customtkinter as ctk
import librosa
import numpy as np
import PIL.Image
import PIL.ImageTk
import pygame

from autoedit.audio_analysis import build_metronome_click, compute_waveform_envelope
from autoedit.config import _NO_WINDOW, _ffmpeg_tail, get_mixer_sample_rate
from autoedit.effects_engine import EFFECT_SETS
from autoedit.render_pipeline import render_effect_preview_frames


class ManualReviewMixin:
    """Mixin fuer EditMakerApp: Live-Recorder, Kalibrierung, Cut-Review und 3s-Effekt-Vorschau."""

    def start_manual_recording(self, render_after=None):
        """
        Startet die Aufnahme. Die Cuts landen in der Sammlung; kam der Aufruf
        von 'Video Rendern', wird danach direkt in render_after gerendert.
        """
        if not self.audio_ok:
            self.show_error("Hinweis", "Kein Audiogeraet verfuegbar - die Live-Aufnahme braucht Tonausgabe.")
            return
        if not self.audio_path:
            self.show_error("Hinweis", "Bitte zuerst eine Audio-Datei auswählen.")
            return
        if not self.video_paths:
            self.show_error("Hinweis", "Bitte zuerst mindestens ein Video oder Bild wählen.")
            return
        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        if end_t - start_t < 1.0:
            self.show_error("Fehler", "Der Musik-Bereich muss mindestens eine Sekunde lang sein.")
            return

        self.is_cancelled = False
        self._set_render_buttons(True)
        self.open_manual_recorder(start_t, end_t, render_after=render_after)

    def _prepare_manual_audio(self, start_t, end_t, on_ready):
        """
        Schneidet die Passage als WAV in der echten Mixer-Abtastrate aus und sucht
        Onsets im Hintergrund.
        """
        self.stop_audio_preview()
        audio_source = self.audio_path
        total_duration = end_t - start_t
        mixer_sr = get_mixer_sample_rate(44100)
        self.set_status("Bereite Audio-Passage vor (Onset-Analyse)...", 0.05)

        def _worker():
            temp_dir = tempfile.mkdtemp(prefix="autoedit_manual_")
            self.register_temp_dir(temp_dir)
            wav = os.path.join(temp_dir, "master_audio.wav")
            try:
                cmd = [
                    self.ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{start_t:.3f}",
                    "-i",
                    audio_source,
                    "-t",
                    f"{total_duration:.3f}",
                    "-vn",
                    "-ac",
                    "2",
                    "-ar",
                    str(mixer_sr),
                    "-acodec",
                    "pcm_s16le",
                    wav,
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
                if res.returncode != 0 or not os.path.exists(wav):
                    raise RuntimeError("FFmpeg Audio-Extraktion fehlgeschlagen:\n" + _ffmpeg_tail(res.stderr))
            except Exception as e:
                self.cleanup_temp_dir(temp_dir)
                err = str(e)

                def _fail():
                    self._set_render_buttons(False)
                    self.set_status("Audio-Vorbereitung fehlgeschlagen.", 0.0)
                    self.show_error("Fehler", f"Audio-Vorbereitung fehlgeschlagen:\n{err}")

                self._ui_after(0, _fail)
                return

            onsets = []
            try:
                y_m, sr_m = librosa.load(wav, sr=22050)
                y_perc = librosa.effects.percussive(y_m, margin=2.0)
                env_low = librosa.onset.onset_strength(y=y_perc, sr=sr_m, fmax=280)
                env_high = librosa.onset.onset_strength(y=y_perc, sr=sr_m, fmin=800, fmax=5500)
                onset_env = env_low * 1.0 + env_high * 0.65
                onset_frames = librosa.onset.onset_detect(
                    onset_envelope=onset_env, sr=sr_m, hop_length=512, backtrack=True, wait=6, delta=0.07
                )
                onsets = [float(t) for t in librosa.frames_to_time(onset_frames, sr=sr_m, hop_length=512)]
            except Exception as e:
                print(f"[Onsets] {e}")
                onsets = []

            self._ui_after(0, lambda: (self.set_status("Bereit.", 0.0), on_ready(temp_dir, wav, onsets)))

        threading.Thread(target=_worker, daemon=True).start()

    def open_saved_cuts_review(self):
        """Review-Fenster fuer die bereits gespeicherten Cuts erneut oeffnen."""
        if len(self.manual_cuts) < 2:
            self.show_info(
                "Hinweis", "Es sind noch keine Cuts gespeichert.\n\nNutze 'Jetzt aufnehmen' in Punkt 3."
            )
            return
        if not self.audio_ok:
            self.show_error("Hinweis", "Kein Audiogeraet verfuegbar.")
            return
        if not self.audio_path:
            self.show_error("Hinweis", "Bitte zuerst die passende Musikdatei wählen.")
            return
        if self.manual_cuts_audio and os.path.normcase(os.path.abspath(self.manual_cuts_audio)) != os.path.normcase(
            os.path.abspath(self.audio_path)
        ):
            self.show_info(
                "Hinweis",
                "Die gespeicherten Cuts gehoeren zu:\n"
                f"{os.path.basename(self.manual_cuts_audio)}\n\n"
                "Aktuell geladen ist eine andere Musik. Bitte diese zuerst waehlen.",
            )
            return

        rng = self.manual_cuts_range or (0.0, self.audio_duration)
        start_t, end_t = float(rng[0]), float(rng[1])
        if end_t <= start_t:
            start_t, end_t = 0.0, float(self.audio_duration)

        self.manual_review_source = self.audio_path
        self._set_render_buttons(True)

        def _ready(temp_dir, wav, onsets):
            self.open_manual_review(
                start_t,
                end_t,
                list(self.manual_cuts),
                list(self.manual_cuts),
                self.manual_cuts_info.get("snapped", 0),
                self.manual_cuts_info.get("loose", 0),
                wav,
                onsets=onsets,
            )

        self._prepare_manual_audio(start_t, end_t, _ready)

    # =====================================================================
    # Latency Calibration (manueller Beat-Recorder)
    # =====================================================================
    def run_latency_calibration(self, parent, current_ms=70.0, on_result=None):
        """Misst die echte Reaktions-/Audio-Latenz ueber 12 Metronom-Klicks."""
        CLICK_COUNT = 12
        INTERVAL = 0.55
        LEAD_IN = 1.2

        win = ctk.CTkToplevel(parent)
        win.title("Latenz kalibrieren")
        win.resizable(False, False)
        win.transient(parent)
        win.grab_set()

        ctk.CTkLabel(win, text="Latenz-Kalibrierung", font=("Arial", 17, "bold")).pack(pady=(16, 4))
        ctk.CTkLabel(
            win,
            text="Klicke auf JEDEN Klick genau mit der Leertaste\n(oder der Maustaste) - so wie du spaeter schneidest.",
            font=("Arial", 12),
            text_color="#94a3b8",
            justify="center",
        ).pack(pady=(0, 10))

        lbl_state = ctk.CTkLabel(win, text="Bereit.", font=("Arial", 13))
        lbl_state.pack(pady=(0, 4))

        lbl_dots = ctk.CTkLabel(win, text="", font=("Consolas", 16, "bold"), text_color="#facc15")
        lbl_dots.pack(pady=(0, 8))

        lbl_result = ctk.CTkLabel(win, text="", font=("Arial", 20, "bold"), text_color="#22c55e")
        lbl_result.pack(pady=(0, 6))

        fine_var = ctk.DoubleVar(value=float(current_ms))
        lbl_fine = ctk.CTkLabel(win, text=f"Feinjustierung: {current_ms:.0f} ms", font=("Arial", 11))
        lbl_fine.pack()

        def _fine_cb(v):
            lbl_fine.configure(text=f"Feinjustierung: {v:.0f} ms")

        ctk.CTkSlider(win, from_=0, to=400, variable=fine_var, command=_fine_cb).pack(fill="x", padx=60, pady=(2, 8))

        click_sound = build_metronome_click(sr=get_mixer_sample_rate(44100))
        if click_sound is None:
            ctk.CTkLabel(
                win,
                text="Kein Klick-Sound moeglich - bitte Wert manuell einstellen.",
                text_color="#ef4444",
                font=("Arial", 11),
            ).pack(pady=4)

        state = {"running": False, "t0": 0.0, "clicks": [], "taps": [], "timers": []}
        result = {"ms": float(current_ms)}

        def _cleanup():
            for t in state["timers"]:
                try:
                    win.after_cancel(t)
                except Exception:
                    pass
            state["timers"] = []

        def _finish():
            state["running"] = False
            _cleanup()

            used_clicks = set()
            offsets = []
            for tap in state["taps"]:
                best_i, best_d = None, 1e9
                for i, c in enumerate(state["clicks"]):
                    if i in used_clicks:
                        continue
                    d = abs(tap - c)
                    if d < best_d:
                        best_d, best_i = d, i
                if best_i is not None and best_d <= 0.5:
                    used_clicks.add(best_i)
                    offsets.append(tap - state["clicks"][best_i])

            if len(offsets) >= 2:
                med = max(0.0, float(np.median(offsets)))
                jitter = float(np.std(offsets)) if len(offsets) > 1 else 0.0
                fine_var.set(max(0.0, min(400.0, med * 1000.0)))
                _fine_cb(max(0.0, min(400.0, med * 1000.0)))
                lbl_result.configure(text=f"{med * 1000.0:.0f} ms", text_color="#22c55e")
                lbl_state.configure(
                    text=f"{len(offsets)} von {CLICK_COUNT} Klicks erkannt | Streuung {jitter * 1000:.0f} ms",
                    text_color="#94a3b8",
                )
            else:
                lbl_result.configure(text="nicht genug Taps", text_color="#ef4444")
                lbl_state.configure(text="Bitte wiederholen und ALLE Klicks erwischen.", text_color="#ef4444")

        def _schedule(i):
            if i >= CLICK_COUNT:
                win.after(int((INTERVAL * 1000) * 0.35), _finish)
                return
            when = (state["t0"] + LEAD_IN + i * INTERVAL) - time.perf_counter()
            if when < 0:
                when = 0.0
            timer = win.after(
                int(when * 1000),
                lambda i=i: (
                    state["clicks"].append(time.perf_counter()),
                    click_sound.play() if click_sound else None,
                    lbl_dots.configure(text="#" * (i + 1)),
                    _schedule(i + 1),
                ),
            )
            state["timers"].append(timer)

        def _on_tap(event=None):
            if not state["running"]:
                return
            state["taps"].append(time.perf_counter())
            lbl_state.configure(text=f"{len(state['taps'])} Taps erfasst...", text_color="#facc15")

        for key in ("<space>", "<Left>", "<Right>", "<Up>", "<Down>"):
            win.bind(key, _on_tap)
        win.bind("<Button-1>", _on_tap)
        win.bind("<Button-3>", _on_tap)

        def _start():
            _cleanup()
            state["clicks"] = []
            state["taps"] = []
            state["running"] = True
            state["t0"] = time.perf_counter()
            lbl_dots.configure(text="")
            lbl_result.configure(text="", text_color="#22c55e")
            lbl_state.configure(text="Warte auf Start...", text_color="#facc15")
            btn_start.configure(state="disabled")
            _schedule(0)

        def _apply():
            value = float(fine_var.get())
            result["ms"] = value
            self.set_manual_latency_ms(value)
            if on_result:
                on_result(value)
            win.destroy()

        btn_start = ctk.CTkButton(
            win,
            text="Kalibrierung starten",
            command=_start,
            fg_color="#7c3aed",
            hover_color="#5b21b6",
            height=40,
            width=220,
            font=("Arial", 14, "bold"),
        )
        btn_start.pack(pady=(6, 8))

        ctk.CTkButton(
            win,
            text="Wert uebernehmen",
            command=_apply,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            height=38,
            width=220,
        ).pack(pady=(0, 6))

        ctk.CTkButton(
            win,
            text="Abbrechen",
            command=lambda: (_cleanup(), win.destroy()),
            fg_color="#444444",
            hover_color="#555555",
            height=32,
            width=160,
        ).pack(pady=(0, 12))

        win.protocol("WM_DELETE_WINDOW", lambda: (_cleanup(), win.destroy()))
        self._center_window(win, min_w=500, min_h=400)
        return win, result

    # =====================================================================
    # Aufnahme-Review: Player mit Waveform + Hit-Indikatoren
    # =====================================================================
    def open_manual_review(
        self,
        start_t,
        end_t,
        final_beats,
        raw_taps,
        snapped,
        loose,
        master_audio_wav,
        onsets=None,
        render_after=None,
    ):
        """
        Zeigt die Aufnahme zur Kontrolle: Waveform mit einem Marker pro Cut,
        Playback mit Klick-Indikator an jedem Hit (dynamische Mixer-Abtastrate),
        Cuts verschieben, setzen und loeschen.
        """
        duration = max(0.5, end_t - start_t)
        beats_list = sorted(float(b) for b in final_beats)
        if not beats_list or beats_list[0] > 1e-6:
            beats_list.insert(0, 0.0)
        if beats_list[-1] < duration - 1e-6:
            beats_list.append(duration)
        beats_list[0] = 0.0
        beats_list[-1] = duration
        onset_list = list(onsets) if onsets is not None else []
        temp_dir = os.path.dirname(master_audio_wav)

        win = ctk.CTkToplevel(self)
        win.title("Cuts prüfen & bearbeiten")
        win.minsize(820, 520)
        win.transient(self)

        ctk.CTkLabel(win, text="Passen die Cuts?", font=("Arial", 18, "bold")).pack(pady=(14, 2))

        src_name = os.path.basename(self.manual_review_source or self.audio_path or "")
        ctk.CTkLabel(
            win,
            text=f"{src_name}  |  {start_t:.1f}s - {end_t:.1f}s  ({duration:.1f}s)",
            font=("Arial", 11),
            text_color="#38bdf8",
        ).pack(pady=(0, 2))

        lbl_summary = ctk.CTkLabel(win, text="", font=("Arial", 12), text_color="#94a3b8")
        lbl_summary.pack(pady=(0, 2))

        ctk.CTkLabel(
            win,
            text="Ziehen = Cut verschieben  |  Klick ins Leere = Abspielposition  |  Rechtsklick = Cut setzen/loeschen  |  "
            "Entf = markierten Cut loeschen  |  Pfeile = 1 ms (Shift 10 ms)  |  Leertaste = Play  |  Mausrad = Zoom",
            font=("Arial", 10),
            text_color="#64748b",
            wraplength=820,
            justify="center",
        ).pack(pady=(0, 8))

        wave_wrap = ctk.CTkFrame(win, fg_color="transparent")
        wave_wrap.pack(fill="x", padx=16)

        wave = Canvas(
            wave_wrap,
            height=150,
            bg="#0b1220",
            highlightthickness=1,
            highlightbackground="#1e293b",
            highlightcolor="#38bdf8",
            takefocus=1,
        )
        wave.pack(fill="x")

        lbl_status = ctk.CTkLabel(win, text="0.000s / 0.000s", font=("Consolas", 12), text_color="#facc15")
        lbl_status.pack(pady=(4, 0))

        state = {
            "env": None,
            "hop": 0.02,
            "playing": False,
            "t0": 0.0,
            "play_from": 0.0,
            "pos": 0.0,
            "next": 0,
            "indicators": True,
            "job": None,
            "drag_idx": None,
            "last_click": -1.0,
            "view": (0.0, duration),
            "sel": None,
            "pan_x": 0,
            "pcm": None,
            "channel": None,
            "closed": False,
        }

        def update_summary():
            lbl_summary.configure(
                text=f"{len(beats_list) - 2} Schnitte  |  {snapped} eingerastet  |  {loose} frei gesetzt"
            )

        update_summary()

        def wave_width():
            w = wave.winfo_width()
            if w <= 2:
                w = wave.winfo_reqwidth()
            return max(300, w)

        def wave_height():
            h = wave.winfo_height()
            return h if h > 2 else 150

        def view_span():
            return max(0.05, state["view"][1] - state["view"][0])

        def movable_range():
            return range(1, max(1, len(beats_list) - 1))

        def time_from_x(x):
            v0, v1 = state["view"]
            return max(0.0, min(duration, v0 + (x / float(wave_width())) * (v1 - v0)))

        def x_from_time(t):
            v0, v1 = state["view"]
            return int((t - v0) / max(1e-6, v1 - v0) * wave_width())

        def draw_cuts():
            wave.delete("cuts")
            w, h = wave_width(), wave_height()
            for idx in movable_range():
                b = beats_list[idx]
                x = x_from_time(b)
                if not (0 <= x < w):
                    continue
                active = (state["drag_idx"] == idx) or (state["sel"] == idx)
                col = "#facc15" if active else "#22c55e"
                wave.create_line(x, 0, x, h, fill=col, width=3 if active else 2, tags="cuts")
                wave.create_oval(x - 5, 2, x + 5, 12, fill=col, outline="", tags="cuts")
                if active or view_span() < duration * 0.6:
                    wave.create_text(
                        x + 8, 9, text=f"{b:.3f}s", fill=col, font=("Consolas", 8, "bold"), anchor="w", tags="cuts"
                    )

        def draw_static():
            wave.delete("base")
            w, h = wave_width(), wave_height()
            mid = h / 2.0
            v0, v1 = state["view"]
            span = max(1e-6, v1 - v0)
            env = state["env"]
            if env is not None and len(env) > 0:
                max_v = float(np.percentile(env, 98)) or 1.0
                top, bot = [], []
                for x in range(0, w, 1):
                    i0 = int((v0 + (x / float(w)) * span) / state["hop"])
                    i1 = int((v0 + ((x + 1) / float(w)) * span) / state["hop"]) + 1
                    i0 = max(0, min(len(env) - 1, i0))
                    i1 = max(i0 + 1, min(len(env), i1))
                    seg = env[i0:i1]
                    v = (float(np.max(seg)) / max_v) if len(seg) else 0.0
                    amp = min(1.0, v) * (mid - 14)
                    top.extend((x, mid - amp))
                    bot.extend((x, mid + amp))
                if top:
                    wave.create_polygon(top + list(reversed(bot)), fill="#1e3a5f", outline="", tags="base")
            else:
                wave.create_text(
                    w // 2, h // 2, text="Wellenform wird geladen...", fill="#475569", font=("Arial", 10), tags="base"
                )
            for tap in raw_taps:
                x = int((tap - v0) / span * w)
                if 0 <= x < w:
                    wave.create_line(x, mid - 12, x, mid + 12, fill="#f59e0b", tags="base")
            wave.create_text(
                6, h - 9, text=f"{v0:.2f}s - {v1:.2f}s", fill="#475569", font=("Consolas", 9), anchor="w", tags="base"
            )
            wave.tag_lower("base")
            draw_cuts()

        def draw_cursor():
            wave.delete("cur")
            w, h = wave_width(), wave_height()
            x = x_from_time(state["pos"])
            if 0 <= x < w:
                wave.create_line(x, 0, x, h, fill="#facc15", width=2, tags="cur")

        def redraw():
            draw_static()
            draw_cursor()

        def set_pos(p):
            state["pos"] = max(0.0, min(duration, p))
            lbl_status.configure(text=f"{state['pos']:.3f}s / {duration:.3f}s")
            draw_cursor()

        def set_view(v0, v1):
            span = max(0.08, min(duration, v1 - v0))
            v0 = max(0.0, min(duration - span, v0))
            state["view"] = (v0, v0 + span)
            redraw()

        def on_wheel(event):
            v0, v1 = state["view"]
            span = v1 - v0
            t = time_from_x(event.x)
            factor = 0.8 if event.delta > 0 else 1.25
            new_span = max(0.08, min(duration, span * factor))
            ratio = (t - v0) / span if span > 0 else 0.5
            set_view(t - ratio * new_span, t - ratio * new_span + new_span)

        def on_pan_start(event):
            state["pan_x"] = event.x

        def on_pan(event):
            v0, v1 = state["view"]
            span = v1 - v0
            d = -(event.x - state["pan_x"]) / float(wave_width()) * span
            state["pan_x"] = event.x
            set_view(v0 + d, v0 + d + span)

        def reset_view():
            set_view(0.0, duration)

        def snap_to_onset(t, lo, hi):
            if not snap_var.get() or not onset_list:
                return max(lo, min(hi, t))
            best, best_d = None, 0.09
            for o in onset_list:
                if o < lo or o > hi:
                    continue
                d = abs(o - t)
                if d < best_d:
                    best, best_d = o, d
            return best if best is not None else max(lo, min(hi, t))

        mixer_sr = get_mixer_sample_rate(44100)
        click_sound = build_metronome_click(sr=mixer_sr)

        def play_tick_sound(t):
            if click_sound is not None and abs(t - state["last_click"]) > 0.12:
                state["last_click"] = t
                click_sound.play()

        def move_cut(idx, t):
            lo = beats_list[idx - 1] + 0.10
            hi = beats_list[idx + 1] - 0.10
            if hi < lo:
                return
            t = max(lo, min(hi, t))
            beats_list[idx] = t
            draw_cuts()
            lbl_status.configure(text=f"Cut #{idx} -> {t:.3f}s")
            play_tick_sound(t)

        def nearest_cut(x):
            tol = max(9, int(wave_width() * 0.012))
            best_idx, best_d = None, tol
            for idx in movable_range():
                d = abs(x_from_time(beats_list[idx]) - x)
                if d < best_d:
                    best_idx, best_d = idx, d
            return best_idx

        def on_press(event):
            wave.focus_set()
            idx = nearest_cut(event.x)
            state["sel"] = idx
            if idx is not None:
                state["drag_idx"] = idx
                wave.configure(cursor="sb_h_double_arrow")
                draw_cuts()
                return
            draw_cuts()
            t = time_from_x(event.x)
            if state["playing"]:
                start_playback(t)
            else:
                set_pos(t)

        def on_motion(event):
            idx = state["drag_idx"]
            if idx is None:
                return
            raw_t = time_from_x(event.x)
            t = snap_to_onset(raw_t, beats_list[idx - 1] + 0.02, beats_list[idx + 1] - 0.02)
            move_cut(idx, t)

        def on_release(event):
            if state["drag_idx"] is None:
                return
            state["drag_idx"] = None
            wave.configure(cursor="hand2")
            draw_cuts()
            if state["sel"] is not None:
                lbl_status.configure(
                    text=f"Cut #{state['sel']}: {beats_list[state['sel']]:.3f}s  "
                    "(Pfeile = 1 ms, Shift = 10 ms, Entf = loeschen)"
                )

        def on_key(event):
            idx = state["sel"]
            if idx is None or not (1 <= idx < len(beats_list) - 1):
                return "break"
            step = 0.010 if (event.state & 0x0001) else 0.001
            delta = -step if event.keysym == "Left" else step
            move_cut(idx, beats_list[idx] + delta)
            return "break"

        def delete_cut(idx):
            if idx is None or not (1 <= idx < len(beats_list) - 1):
                return
            removed = beats_list.pop(idx)
            state["sel"] = None
            state["drag_idx"] = None
            update_summary()
            draw_cuts()
            lbl_status.configure(text=f"Cut bei {removed:.3f}s geloescht")

        def on_delete(event=None):
            delete_cut(state["sel"])
            return "break"

        def on_right_click(event):
            wave.focus_set()
            idx = nearest_cut(event.x)
            if idx is not None:
                delete_cut(idx)
                return
            t = time_from_x(event.x)
            t = snap_to_onset(t, 0.10, duration - 0.10)
            if t <= 0.10 or t >= duration - 0.10:
                return
            if any(abs(t - b) < 0.10 for b in beats_list):
                lbl_status.configure(text="Zu nah an einem bestehenden Cut (min. 100 ms Abstand)")
                return
            beats_list.append(t)
            beats_list.sort()
            state["sel"] = beats_list.index(t)
            update_summary()
            draw_cuts()
            lbl_status.configure(text=f"Cut gesetzt bei {t:.3f}s")
            play_tick_sound(t)

        snap_var = ctk.BooleanVar(value=False)
        wave.bind("<MouseWheel>", on_wheel)
        wave.bind("<ButtonPress-2>", on_pan_start)
        wave.bind("<B2-Motion>", on_pan)
        wave.bind("<Double-Button-1>", lambda e: reset_view())
        wave.bind("<ButtonPress-1>", on_press)
        wave.bind("<B1-Motion>", on_motion)
        wave.bind("<ButtonRelease-1>", on_release)
        wave.bind("<Button-3>", on_right_click)
        for key in ("<Left>", "<Right>", "<Shift-Left>", "<Shift-Right>"):
            wave.bind(key, on_key)
        wave.bind("<Delete>", on_delete)
        wave.bind("<BackSpace>", on_delete)
        wave.configure(cursor="hand2")

        def load_pcm():
            if state["pcm"] is None:
                snd = pygame.mixer.Sound(master_audio_wav)
                arr = pygame.sndarray.array(snd)
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=1)
                state["pcm"] = np.ascontiguousarray(arr)
            return state["pcm"]

        def stop_playback():
            state["playing"] = False
            if state["job"] is not None:
                try:
                    win.after_cancel(state["job"])
                except Exception:
                    pass
                state["job"] = None
            if state["channel"] is not None:
                try:
                    state["channel"].stop()
                except Exception:
                    pass
                state["channel"] = None
            if not state["closed"]:
                btn_play.configure(text="Abspielen", fg_color="#1f8a4c", hover_color="#176b3b")

        def tick():
            if not state["playing"]:
                return
            now = state["play_from"] + (time.perf_counter() - state["t0"])
            if now >= duration:
                stop_playback()
                set_pos(0.0)
                return
            if state["indicators"] and click_sound is not None:
                while state["next"] < len(beats_list) and beats_list[state["next"]] <= now:
                    mark = beats_list[state["next"]]
                    if 0.05 <= mark <= duration - 0.05:
                        click_sound.play()
                    state["next"] += 1
            set_pos(now)
            state["job"] = win.after(15, tick)

        def start_playback(from_t=None):
            stop_playback()
            pos = state["pos"] if from_t is None else float(from_t)
            if pos >= duration - 0.05:
                pos = 0.0
            try:
                pcm = load_pcm()
                if len(pcm) == 0:
                    return
                sr_actual = get_mixer_sample_rate(44100)
                i0 = max(0, min(len(pcm) - 1, int(round(pos * sr_actual))))
                sound = pygame.sndarray.make_sound(np.ascontiguousarray(pcm[i0:]))
                state["channel"] = sound.play()
                state["sound"] = sound
            except Exception as e:
                self.show_error("Fehler", f"Wiedergabe nicht moeglich:\n{e}")
                return
            state["playing"] = True
            state["play_from"] = pos
            state["t0"] = time.perf_counter()
            state["next"] = int(np.searchsorted(np.array(beats_list), pos + 1e-4))
            set_pos(pos)
            btn_play.configure(text="Stopp", fg_color="#8b1e1e", hover_color="#631414")
            state["job"] = win.after(15, tick)

        def toggle_play(event=None):
            if state["playing"]:
                stop_playback()
            else:
                start_playback()
            return "break"

        win.bind("<space>", toggle_play)

        transport = ctk.CTkFrame(win, fg_color="transparent")
        transport.pack(fill="x", padx=16, pady=(10, 0))
        transport.grid_columnconfigure(5, weight=1)

        btn_play = ctk.CTkButton(
            transport,
            text="Abspielen",
            width=130,
            height=38,
            command=toggle_play,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            font=("Arial", 13, "bold"),
        )
        btn_play.grid(row=0, column=0, padx=(0, 8))

        ctk.CTkButton(
            transport,
            text="Von vorn",
            width=90,
            height=38,
            command=lambda: start_playback(0.0) if state["playing"] else set_pos(0.0),
            fg_color="#334155",
            hover_color="#475569",
        ).grid(row=0, column=1, padx=(0, 8))

        ind_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            transport,
            text="Klick auf jedem Cut",
            variable=ind_var,
            command=lambda: state.update(indicators=ind_var.get()),
        ).grid(row=0, column=2, padx=(6, 12), sticky="w")

        ctk.CTkCheckBox(transport, text="An Beats einrasten", variable=snap_var).grid(
            row=0, column=3, padx=(0, 12), sticky="w"
        )

        ctk.CTkButton(
            transport,
            text="Zoom zurücksetzen",
            command=reset_view,
            fg_color="#334155",
            hover_color="#475569",
            width=140,
            height=38,
        ).grid(row=0, column=6, sticky="e")

        decision = ctk.CTkFrame(win, fg_color="transparent")
        decision.pack(fill="x", padx=16, pady=(12, 12))
        decision.grid_columnconfigure(0, weight=1)

        hint = (
            "'Cuts uebernehmen' speichert die Cuts und rendert das Video direkt."
            if render_after
            else "'Cuts uebernehmen' legt sie in der Sammlung (Punkt 3) ab - fuer Rendern, Vorschau und Batch."
        )
        ctk.CTkLabel(decision, text=hint, font=("Arial", 10), text_color="#94a3b8", anchor="w").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )

        def close_window():
            state["closed"] = True
            stop_playback()
            try:
                win.destroy()
            except Exception:
                pass

        def accept():
            if len(beats_list) < 3:
                if not messagebox.askyesno(
                    "Keine Cuts", "Es ist kein einziger Cut gesetzt. Trotzdem uebernehmen?", parent=win
                ):
                    return
            close_window()
            stored = self.store_manual_cuts(
                list(beats_list),
                audio_source=self.manual_review_source or self.audio_path,
                start_t=start_t,
                end_t=end_t,
                snapped=snapped,
                loose=loose,
            )
            self.cleanup_temp_dir(temp_dir)
            self._set_render_buttons(False)
            if not stored:
                return
            n = len(beats_list) - 2
            if render_after:
                if not self.effective_manual_cuts():
                    self.show_info("Hinweis", self._cuts_unusable_message("Der Render"))
                    return
                self._launch_render(
                    float(self.slider_start.get()), float(self.slider_end.get()), render_after, "manual", proxy=False
                )
                return
            self.set_status(
                f"{n} manuelle Cuts gespeichert ({snapped} am Beat eingerastet, {loose} frei) - "
                f"bereit fuer Rendern, Vorschau und Batch.",
                0.0,
            )

        def redo():
            close_window()
            self.cleanup_temp_dir(temp_dir)
            self.set_status("Aufnahme verworfen - neuer Versuch...", 0.0)
            self.open_manual_recorder(start_t, end_t, render_after=render_after)

        def discard():
            close_window()
            self.cleanup_temp_dir(temp_dir)
            self._set_render_buttons(False)
            self.set_status("Review geschlossen - keine Aenderungen uebernommen.", 0.0)

        ctk.CTkButton(
            decision,
            text="Verwerfen",
            command=discard,
            fg_color="#444444",
            hover_color="#555555",
            width=120,
            height=42,
        ).grid(row=1, column=0, sticky="e", padx=6)

        ctk.CTkButton(
            decision,
            text="Neu aufnehmen",
            command=redo,
            fg_color="#8b1e1e",
            hover_color="#631414",
            width=150,
            height=42,
        ).grid(row=1, column=1, sticky="e", padx=6)

        ctk.CTkButton(
            decision,
            text="Cuts uebernehmen & rendern" if render_after else "Cuts uebernehmen",
            command=accept,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            width=240,
            height=42,
            font=("Arial", 14, "bold"),
        ).grid(row=1, column=2, sticky="e", padx=6)

        wave.bind("<Configure>", lambda e: redraw())
        win.protocol("WM_DELETE_WINDOW", discard)

        def _load_wave():
            try:
                env, hop = compute_waveform_envelope(master_audio_wav, 0.0, duration)
            except Exception as e:
                print(f"[Review] Waveform nicht ladbar: {e}")
                env, hop = None, 0.02

            def _apply():
                if state["closed"]:
                    return
                state["env"] = env
                state["hop"] = hop
                redraw()

            self._ui_after(0, _apply)

        threading.Thread(target=_load_wave, daemon=True).start()
        self._center_window(win, min_w=900, min_h=540, max_w=1600)
        win.after(120, wave.focus_set)
        return win

    # =====================================================================
    # Wiederverwendbare Cut-Sammlung (manueller Modus)
    # =====================================================================
    def store_manual_cuts(self, cuts, audio_source=None, start_t=0.0, end_t=None, snapped=0, loose=0):
        self._flush_history()
        cleaned = []
        for c in sorted(float(x) for x in cuts):
            if cleaned and c <= cleaned[-1] + 1e-4:
                continue
            cleaned.append(c)
        if len(cleaned) < 2:
            self.show_error("Hinweis", "Es wurden keine brauchbaren Cuts uebernommen.")
            return False
        self.manual_cuts = cleaned
        self.manual_cuts_audio = audio_source or self.audio_path
        self.manual_cuts_range = (float(start_t), float(end_t if end_t is not None else 0.0))
        self.manual_cuts_info = {"snapped": int(snapped), "loose": int(loose)}
        self.use_manual_cuts_var.set(True)
        self.refresh_manual_cuts_ui()
        self.note_change()
        return True

    def clear_manual_cuts(self, confirm=False):
        if not self.manual_cuts:
            return
        if confirm and not messagebox.askyesno(
            "Cuts verwerfen?",
            f"{max(0, len(self.manual_cuts) - 2)} gespeicherte Cuts verwerfen?\n(Strg+Z holt sie zurueck)",
        ):
            return
        self._flush_history()
        self.manual_cuts = []
        self.manual_cuts_audio = None
        self.manual_cuts_range = None
        self.manual_cuts_info = {}
        self.use_manual_cuts_var.set(False)
        self.refresh_manual_cuts_ui()
        self.note_change()

    def _on_manual_cuts_toggle(self):
        self.refresh_manual_cuts_ui()
        self.note_change()

    def manual_cuts_absolute(self):
        base = 0.0
        if self.manual_cuts_range:
            try:
                base = float(self.manual_cuts_range[0])
            except Exception:
                base = 0.0
        return [base + float(c) for c in self.manual_cuts]

    def manual_cuts_problem(self):
        if len(self.manual_cuts) < 2:
            return "Es sind noch keine Cuts gespeichert."
        if self.manual_cuts_audio and self.audio_path:
            a = os.path.normcase(os.path.abspath(self.manual_cuts_audio))
            b = os.path.normcase(os.path.abspath(self.audio_path))
            if a != b:
                return (
                    f"Die Cuts gehoeren zu '{os.path.basename(self.manual_cuts_audio)}', "
                    f"geladen ist '{os.path.basename(self.audio_path)}'."
                )
        if not self.audio_duration:
            return "Es ist keine Musik geladen."
        if not self.use_manual_cuts_var.get():
            return "Die Checkbox 'Beim Rendern verwenden' ist nicht gesetzt."

        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        abs_cuts = self.manual_cuts_absolute()
        inside = [c for c in abs_cuts if start_t - 0.05 <= c <= end_t + 0.05]
        if len(inside) < 2:
            return (
                f"Die Cuts liegen zwischen {min(abs_cuts):.1f}s und {max(abs_cuts):.1f}s, "
                f"gewaehlt ist aber {start_t:.1f}s bis {end_t:.1f}s."
            )
        return ""

    def apply_manual_cuts_range(self):
        if not self.manual_cuts_range or not self.audio_duration:
            return
        try:
            a, b = float(self.manual_cuts_range[0]), float(self.manual_cuts_range[1])
        except Exception:
            return
        if b <= a:
            return
        self.set_range(start=a, end=b)

    def effective_manual_cuts(self):
        if self.manual_cuts_problem():
            return None
        start_t = float(self.slider_start.get())
        end_t = float(self.slider_end.get())
        total = end_t - start_t
        rel = [c - start_t for c in self.manual_cuts_absolute()]
        inner = [round(c, 4) for c in rel if 0.10 <= c <= total - 0.10]
        return [0.0] + inner + [round(total, 4)]

    def refresh_manual_cuts_ui(self):
        lbl = getattr(self, "lbl_manual_cuts", None)
        if lbl is None:
            return
        n = len(self.manual_cuts)
        has_cuts = n >= 2
        for name in ("btn_manual_cuts_clear", "btn_manual_cuts_view"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.configure(state="normal" if has_cuts else "disabled")
        if not has_cuts:
            lbl.configure(
                text="Keine Cuts gespeichert - 'Jetzt aufnehmen' tippt die Schnitte live zur Musik.",
                text_color="#64748b",
            )
            if hasattr(self, "btn_manual_cuts_range"):
                self.btn_manual_cuts_range.configure(state="disabled")
            return

        base = os.path.basename(self.manual_cuts_audio) if self.manual_cuts_audio else "?"
        matches = bool(
            self.manual_cuts_audio
            and self.audio_path
            and os.path.normcase(os.path.abspath(self.manual_cuts_audio))
            == os.path.normcase(os.path.abspath(self.audio_path))
        )
        rng = self.manual_cuts_range or (0.0, 0.0)

        problem = self.manual_cuts_problem()
        info = f"{n - 2} Cuts  |  {base}  |  aufgenommen {rng[0]:.1f}s - {rng[1]:.1f}s"
        if problem:
            info += f"\nNicht aktiv: {problem}"
        else:
            info += "\nAktiv: Rendern, Vorschau und Batch nutzen diese Cuts."
        lbl.configure(text=info, text_color="#22c55e" if not problem else "#f59e0b")
        if hasattr(self, "btn_manual_cuts_range"):
            self.btn_manual_cuts_range.configure(state="normal" if matches and self.audio_duration else "disabled")

    def open_manual_recorder(self, start_t, end_t, render_after=None):
        self.manual_review_source = self.audio_path
        self._set_render_buttons(True)

        def _ready(temp_dir, wav, onsets):
            self._show_manual_recorder(start_t, end_t, temp_dir, wav, onsets, render_after)

        self._prepare_manual_audio(start_t, end_t, _ready)

    def _show_manual_recorder(self, start_t, end_t, temp_dir, master_audio_wav, detected_onsets, render_after):
        total_duration = end_t - start_t
        self.manual_times = []

        rec_win = ctk.CTkToplevel(self)
        rec_win.title("Live-Aufnahme: Schnitte tippen")
        rec_win.transient(self)

        ctk.CTkLabel(rec_win, text="Schnitte live zur Musik tippen", font=("Arial", 18, "bold")).pack(pady=(14, 2))
        ctk.CTkLabel(
            rec_win,
            text=f"{os.path.basename(self.audio_path or '')}  |  {start_t:.1f}s - {end_t:.1f}s  ({total_duration:.1f}s)\n"
            "LEERTASTE / Pfeiltasten oder Klick in die Flaeche = Schnitt.  "
            "Esc oder 'Fertig' = Aufnahme beenden.",
            font=("Arial", 12),
            text_color="#94a3b8",
            justify="center",
        ).pack(pady=(0, 8))

        magnet_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            rec_win, text="Takt-Magnet (Taps auf erkannte Drum-Hits einrasten)", variable=magnet_var
        ).pack(pady=(0, 6))

        tap_area = ctk.CTkFrame(
            rec_win, height=150, fg_color="#0b1220", corner_radius=12, border_width=2, border_color="#1e293b"
        )
        tap_area.pack(fill="x", padx=18, pady=(4, 6))
        tap_area.pack_propagate(False)

        lbl_cuts = ctk.CTkLabel(tap_area, text="0 Schnitte", font=("Arial", 26, "bold"), text_color="#facc15")
        lbl_cuts.pack(pady=(26, 0))
        lbl_tap_feedback = ctk.CTkLabel(
            tap_area, text="Bereit - 'Aufnahme starten' druecken", font=("Consolas", 12, "bold"), text_color="#475569"
        )
        lbl_tap_feedback.pack(pady=2)
        lbl_grid_hint = ctk.CTkLabel(tap_area, text="", font=("Arial", 11), text_color="#475569")
        lbl_grid_hint.pack(pady=(0, 2))

        progress = ctk.CTkProgressBar(rec_win, height=10)
        progress.pack(fill="x", padx=18, pady=(2, 2))
        progress.set(0.0)
        lbl_time = ctk.CTkLabel(rec_win, text=f"0.0s / {total_duration:.1f}s", font=("Consolas", 12), text_color="gray")
        lbl_time.pack(pady=(0, 4))

        lat_frame = ctk.CTkFrame(rec_win, fg_color="transparent")
        lat_frame.pack(fill="x", padx=18, pady=(6, 2))

        latency_var = ctk.DoubleVar(value=self.get_manual_latency_ms())
        lbl_latency = ctk.CTkLabel(
            lat_frame,
            text=f"Latenz-Korrektur: {self.get_manual_latency_ms():.0f} ms",
            width=190,
            anchor="w",
            font=("Arial", 11, "bold"),
        )
        lbl_latency.pack(side="left")

        def _latency_cb(v):
            lbl_latency.configure(text=f"Latenz-Korrektur: {float(v):.0f} ms")

        latency_slider = ctk.CTkSlider(lat_frame, from_=0, to=400, variable=latency_var, command=_latency_cb)
        latency_slider.pack(side="left", fill="x", expand=True, padx=8)

        def _open_calibration():
            def _done(value):
                latency_var.set(value)
                _latency_cb(value)
                self.set_manual_latency_ms(value)

            cal_win, _ = self.run_latency_calibration(rec_win, current_ms=float(latency_var.get()), on_result=_done)
            try:
                rec_win.wait_window(cal_win)
                if rec_win.winfo_exists():
                    rec_win.grab_set()
                    rec_win.focus_force()
            except Exception:
                pass

        btn_calibrate = ctk.CTkButton(
            lat_frame,
            text="Kalibrieren",
            command=_open_calibration,
            fg_color="#7c3aed",
            hover_color="#5b21b6",
            width=110,
            height=26,
        )
        btn_calibrate.pack(side="right")

        ctk.CTkLabel(
            rec_win,
            text="Tastatur, Soundkarte und Monitor haben eigene Verzoegerung. Einmal kalibrieren -\n"
            "danach sitzen die Taps automatisch auf dem Beat.",
            font=("Arial", 10),
            text_color="#64748b",
            justify="center",
        ).pack(pady=(0, 4))

        try:
            pygame.mixer.music.load(master_audio_wav)
        except Exception as e:
            rec_win.destroy()
            self.cleanup_temp_dir(temp_dir)
            self._set_render_buttons(False)
            self.show_error("Fehler", f"Audio konnte nicht geladen werden:\n{e}")
            return

        st = {"playing": False, "t0": 0.0, "finished": False, "job": None}
        onsets_arr = np.array(detected_onsets) if len(detected_onsets) > 0 else None

        def flash_area(color):
            tap_area.configure(border_color=color)
            rec_win.after(90, lambda: tap_area.winfo_exists() and tap_area.configure(border_color="#1e293b"))

        def record_cut(event=None):
            if not st["playing"]:
                return "break"
            latency = float(latency_var.get()) / 1000.0
            compensated_time = (time.perf_counter() - st["t0"]) - latency

            color = "#facc15"
            if onsets_arr is not None:
                nearest = float(onsets_arr[int(np.argmin(np.abs(onsets_arr - compensated_time)))])
                err_ms = (compensated_time - nearest) * 1000.0
                color = "#22c55e" if abs(err_ms) < 35 else ("#facc15" if abs(err_ms) < 90 else "#ef4444")
                lbl_tap_feedback.configure(text=f"Tap: {err_ms:+.0f} ms vom Beat", text_color=color)
            else:
                lbl_tap_feedback.configure(text="Tap erfasst", text_color=color)

            if 0.05 < compensated_time < total_duration:
                self.manual_times.append(compensated_time)
                lbl_cuts.configure(
                    text=f"{len(self.manual_times)} Schnitt{'e' if len(self.manual_times) != 1 else ''}"
                )
                flash_area(color)
            else:
                lbl_tap_feedback.configure(text="Tap ausserhalb des Bereichs", text_color="#ef4444")
            return "break"

        for key in ("<space>", "<Left>", "<Right>", "<Up>", "<Down>"):
            rec_win.bind(key, record_cut)
        for widget in (tap_area, lbl_cuts, lbl_tap_feedback, lbl_grid_hint):
            widget.bind("<Button-1>", record_cut)
            widget.bind("<Button-3>", record_cut)

        def update_clock():
            if not st["playing"]:
                return
            elapsed = time.perf_counter() - st["t0"]
            lbl_time.configure(text=f"{min(elapsed, total_duration):.1f}s / {total_duration:.1f}s")
            progress.set(max(0.0, min(1.0, elapsed / max(0.01, total_duration))))
            if onsets_arr is not None:
                pos = elapsed - float(latency_var.get()) / 1000.0
                idx = int(np.searchsorted(onsets_arr, pos))
                nxt = onsets_arr[idx] if idx < len(onsets_arr) else None
                prv = onsets_arr[idx - 1] if idx - 1 >= 0 else None
                cands = [c for c in (nxt, prv) if c is not None]
                if cands:
                    dist = min(abs(pos - c) for c in cands)
                    lbl_grid_hint.configure(
                        text=(
                            f"Naechster Hit in {dist * 1000:.0f} ms"
                            if nxt is not None and abs(pos - nxt) == dist
                            else f"Letzter Hit vor {dist * 1000:.0f} ms"
                        ),
                        text_color="#38bdf8" if dist < 0.12 else "#475569",
                    )
            if elapsed >= total_duration + 0.15:
                finish()
                return
            st["job"] = rec_win.after(30, update_clock)

        def start_play():
            if st["playing"]:
                return
            st["playing"] = True
            btn_start.configure(state="disabled", text="Aufnahme laeuft...")
            btn_calibrate.configure(state="disabled")
            lbl_tap_feedback.configure(text="Los! Tippe auf jeden Schnitt.", text_color="#38bdf8")
            st["t0"] = time.perf_counter()
            pygame.mixer.music.play()
            rec_win.focus_force()
            update_clock()

        def stop_audio():
            st["playing"] = False
            if st["job"] is not None:
                try:
                    rec_win.after_cancel(st["job"])
                except Exception:
                    pass
                st["job"] = None
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
            except Exception:
                pass

        def finish(event=None):
            if st["finished"]:
                return
            st["finished"] = True
            stop_audio()
            self.set_manual_latency_ms(float(latency_var.get()))
            try:
                rec_win.grab_release()
            except Exception:
                pass
            rec_win.destroy()

            if not self.manual_times:
                self.cleanup_temp_dir(temp_dir)
                self.set_status("Aufnahme beendet - keine Schnitte erfasst.", 0.0)
                self._set_render_buttons(False)
                return

            final_beats = []
            snapped = 0
            loose = 0
            raw_sorted = sorted(set(self.manual_times))
            if magnet_var.get() and onsets_arr is not None:
                snap_window = float(np.clip(float(latency_var.get()) / 1000.0 * 0.8 + 0.06, 0.06, 0.16))
                for tap in raw_sorted:
                    diffs = np.abs(onsets_arr - tap)
                    nearest_idx = int(np.argmin(diffs))
                    if diffs[nearest_idx] <= snap_window:
                        final_beats.append(float(onsets_arr[nearest_idx]))
                        snapped += 1
                    else:
                        final_beats.append(float(tap))
                        loose += 1
            else:
                final_beats = list(raw_sorted)
                loose = len(raw_sorted)

            merged = []
            for b in sorted(set(final_beats)):
                if 0.10 <= b <= total_duration - 0.10 and (not merged or b - merged[-1] >= 0.10):
                    merged.append(b)
            final_beats = [0.0] + merged + [total_duration]

            self.set_status(f"{len(final_beats) - 2} Schnitte erfasst - bitte pruefen.", 0.0)
            self.open_manual_review(
                start_t,
                end_t,
                final_beats,
                raw_sorted,
                snapped,
                loose,
                master_audio_wav,
                onsets=detected_onsets,
                render_after=render_after,
            )

        btn_row = ctk.CTkFrame(rec_win, fg_color="transparent")
        btn_row.pack(pady=(8, 14))
        btn_start = ctk.CTkButton(
            btn_row,
            text="Aufnahme starten",
            command=start_play,
            font=("Arial", 15, "bold"),
            height=42,
            width=220,
            fg_color="#b45309",
            hover_color="#92400e",
        )
        btn_start.pack(side="left", padx=6)
        ctk.CTkButton(
            btn_row,
            text="Fertig",
            command=finish,
            height=42,
            width=140,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            font=("Arial", 14, "bold"),
        ).pack(side="left", padx=6)

        rec_win.bind("<Escape>", finish)
        rec_win.bind("<Return>", lambda e: (start_play(), "break")[1])
        rec_win.protocol("WM_DELETE_WINDOW", finish)
        self._center_window(rec_win, min_w=640, min_h=560)
        rec_win.after(80, lambda: (rec_win.grab_set(), rec_win.focus_force()))

    # =====================================================================
    # Sofort-Vorschau: Interaktiver 3-Sekunden-Loop am Drop-Punkt
    # =====================================================================
    def open_effect_preview_dialog(self):
        """
        Oeffnet die interaktive 3-Sekunden-Live-Vorschau direkt am Drop-Punkt
        fuer das gewaehlte Effekt-Set und den Intensitaets-Regler, ohne das
        komplette Video zu rendern.
        """
        if not self.video_paths:
            self.show_error("Hinweis", "Bitte zuerst mindestens ein Video oder Bild wählen.")
            return
        missing = [p for p in self.video_paths if not os.path.exists(p)]
        if missing:
            self.show_error("Fehler", f"Mediendatei nicht gefunden:\n{missing[0]}")
            return

        if getattr(self, "_fx_preview_win", None) is not None:
            try:
                if self._fx_preview_win.winfo_exists():
                    self._fx_preview_win.lift()
                    self._fx_preview_win.focus_force()
                    return
            except Exception:
                pass

        self.stop_audio_preview()

        win = ctk.CTkToplevel(self)
        self._fx_preview_win = win
        win.title("Sofort-Vorschau: 3-Sekunden Beat-Cut am Drop")
        win.transient(self)
        win.minsize(620, 620)

        ctk.CTkLabel(
            win, text="3-Sekunden Effekt-Vorschau (Drop-Punkt)", font=("Arial", 17, "bold")
        ).pack(pady=(12, 2))
        lbl_meta = ctk.CTkLabel(
            win, text="Berechne 3-Sekunden-Loop...", font=("Arial", 11), text_color="#38bdf8"
        )
        lbl_meta.pack(pady=(0, 6))

        # Live-Regler fuer Effekt-Set & Intensitaet
        ctrl = ctk.CTkFrame(win, fg_color="#111c33", corner_radius=10)
        ctrl.pack(fill="x", padx=16, pady=(0, 8))

        ctrl_row1 = ctk.CTkFrame(ctrl, fg_color="transparent")
        ctrl_row1.pack(fill="x", padx=12, pady=(8, 4))

        ctk.CTkLabel(ctrl_row1, text="Effekt-Set:").pack(side="left", padx=(0, 8))
        fx_set_var = ctk.StringVar(value=self.effect_set_var.get())
        ctk.CTkOptionMenu(
            ctrl_row1,
            values=list(EFFECT_SETS.keys()),
            variable=fx_set_var,
            width=220,
            command=lambda _v: _trigger_rebuild(),
        ).pack(side="left", padx=(0, 14))

        btn_rebuild = ctk.CTkButton(
            ctrl_row1,
            text="Aktualisieren",
            width=110,
            height=28,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=lambda: _trigger_rebuild(),
        )
        btn_rebuild.pack(side="right")

        ctrl_row2 = ctk.CTkFrame(ctrl, fg_color="transparent")
        ctrl_row2.pack(fill="x", padx=12, pady=(2, 8))

        init_intensity = int(self.slider_fx_intensity.get())
        lbl_int = ctk.CTkLabel(ctrl_row2, text=f"Intensität: {init_intensity}%", width=115, anchor="w")
        lbl_int.pack(side="left")
        int_var = ctk.DoubleVar(value=float(init_intensity))

        def _on_int_move(v):
            lbl_int.configure(text=f"Intensität: {int(round(float(v)))}%")

        slider_int = ctk.CTkSlider(ctrl_row2, from_=20, to=200, variable=int_var, command=_on_int_move)
        slider_int.pack(side="left", fill="x", expand=True, padx=(6, 0))
        slider_int.bind("<ButtonRelease-1>", lambda _e: _trigger_rebuild())

        # Canvas fuer 3s Live-Animation / Einzelbild
        preview_wrap = ctk.CTkFrame(win, fg_color="#0b1220", corner_radius=10)
        preview_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 6))

        canvas = Canvas(preview_wrap, width=480, height=380, bg="#0b1220", highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=6, pady=6)

        # Scrub-Leiste & Transport
        scrub_row = ctk.CTkFrame(win, fg_color="transparent")
        scrub_row.pack(fill="x", padx=16, pady=(2, 2))

        lbl_frame = ctk.CTkLabel(scrub_row, text="0.00s / 3.00s", width=120, anchor="w", font=("Consolas", 11))
        lbl_frame.pack(side="left")

        scrub_var = ctk.DoubleVar(value=0.0)
        slider_scrub = ctk.CTkSlider(
            scrub_row, from_=0, to=71, variable=scrub_var, command=lambda v: _on_scrub(int(round(float(v))))
        )
        slider_scrub.pack(side="left", fill="x", expand=True, padx=(6, 0))

        action_row = ctk.CTkFrame(win, fg_color="transparent")
        action_row.pack(fill="x", padx=16, pady=(6, 12))

        btn_play = ctk.CTkButton(
            action_row,
            text="Pause",
            width=100,
            height=34,
            fg_color="#1f8a4c",
            hover_color="#176b3b",
            command=lambda: _toggle_play(),
        )
        btn_play.pack(side="left", padx=(0, 8))

        audio_loop_var = ctk.BooleanVar(value=bool(self.audio_ok and self.audio_path))
        chk_audio = ctk.CTkCheckBox(
            action_row,
            text="Ton mitspielen",
            variable=audio_loop_var,
            command=lambda: _sync_audio_toggle(),
        )
        chk_audio.pack(side="left", padx=(4, 12))
        if not (self.audio_ok and self.audio_path):
            chk_audio.configure(state="disabled")

        def _apply_to_main():
            self._flush_history()
            self.effect_set_var.set(fx_set_var.get())
            val = float(int_var.get())
            self.slider_fx_intensity.set(val)
            self.lbl_fx_intensity.configure(text=f"Effekt-Intensität: {int(round(val))}%")
            self.note_change()
            self.set_status(
                f"Effekt-Einstellungen uebernommen: {fx_set_var.get()} ({int(round(val))}%)", None
            )

        ctk.CTkButton(
            action_row,
            text="Schließen",
            width=100,
            height=34,
            fg_color="#444444",
            hover_color="#555555",
            command=lambda: _on_close(),
        ).pack(side="right")

        ctk.CTkButton(
            action_row,
            text="Einstellungen übernehmen",
            width=190,
            height=34,
            fg_color="#7c3aed",
            hover_color="#5b21b6",
            font=("Arial", 12, "bold"),
            command=_apply_to_main,
        ).pack(side="right", padx=(0, 8))

        st = {
            "photos": [],
            "fps": 24,
            "drop_t": 1.0,
            "idx": 0,
            "playing": True,
            "job": None,
            "req_id": 0,
            "closed": False,
            "audio_snd": None,
            "audio_ch": None,
            "temp_dir": None,
            "tw": 270,
            "th": 480,
        }

        def _stop_preview_audio():
            if st["audio_ch"] is not None:
                try:
                    st["audio_ch"].stop()
                except Exception:
                    pass
                st["audio_ch"] = None

        def _play_preview_audio():
            _stop_preview_audio()
            if audio_loop_var.get() and st["audio_snd"] is not None and st["playing"]:
                try:
                    st["audio_ch"] = st["audio_snd"].play()
                except Exception:
                    pass

        def _sync_audio_toggle():
            if not audio_loop_var.get():
                _stop_preview_audio()
            elif st["playing"]:
                _play_preview_audio()

        def _show_frame(idx):
            if st["closed"] or not st["photos"]:
                return
            idx = max(0, min(len(st["photos"]) - 1, int(idx)))
            st["idx"] = idx
            cw = max(100, canvas.winfo_width() or 480)
            ch = max(100, canvas.winfo_height() or 380)
            canvas.delete("all")
            canvas.create_image(cw // 2, ch // 2, image=st["photos"][idx], anchor="center")
            t_cur = idx / float(st["fps"])
            dur = len(st["photos"]) / float(st["fps"])
            tag = "  [DROP]" if abs(t_cur - st["drop_t"]) < 0.25 else ""
            lbl_frame.configure(text=f"{t_cur:.2f}s / {dur:.2f}s{tag}")
            scrub_var.set(float(idx))

        def _on_scrub(idx):
            st["playing"] = False
            _stop_preview_audio()
            btn_play.configure(text="Abspielen")
            _show_frame(idx)

        def _tick():
            if st["closed"] or not st["playing"] or not st["photos"]:
                st["job"] = None
                return
            nxt = (st["idx"] + 1) % len(st["photos"])
            if nxt == 0:
                _play_preview_audio()
            _show_frame(nxt)
            delay = max(15, int(round(1000.0 / float(st["fps"]))))
            st["job"] = win.after(delay, _tick)

        def _toggle_play(event=None):
            st["playing"] = not st["playing"]
            if st["playing"]:
                btn_play.configure(text="Pause")
                if st["idx"] == 0:
                    _play_preview_audio()
                if st["job"] is None:
                    _tick()
            else:
                btn_play.configure(text="Abspielen")
                _stop_preview_audio()
                if st["job"] is not None:
                    try:
                        win.after_cancel(st["job"])
                    except Exception:
                        pass
                    st["job"] = None
            return "break"

        def _trigger_rebuild():
            if st["closed"]:
                return
            st["req_id"] += 1
            req_id = st["req_id"]
            if st["job"] is not None:
                try:
                    win.after_cancel(st["job"])
                except Exception:
                    pass
                st["job"] = None
            _stop_preview_audio()

            settings_snap = self.collect_render_settings()
            settings_snap["effect_set"] = fx_set_var.get()
            settings_snap["fx_intensity"] = float(int_var.get()) / 100.0

            drop_abs = float(self.wave_drop) if getattr(self, "wave_drop", 0.0) > 0.1 else None
            a_start = float(self.slider_start.get()) if self.audio_duration else 0.0
            a_end = float(self.slider_end.get()) if self.audio_duration else 0.0

            lbl_meta.configure(text="Rendere 3-Sekunden Effekt-Loop...", text_color="#facc15")
            btn_rebuild.configure(state="disabled")

            def _worker():
                t0 = time.perf_counter()
                try:
                    result = render_effect_preview_frames(
                        settings_snap,
                        drop_abs_time=drop_abs,
                        audio_start=a_start,
                        audio_end=a_end,
                        preview_dur=3.0,
                        preview_fps=24,
                        max_dim=360,
                    )
                    wav_path = None
                    temp_dir = None
                    if self.audio_ok and result.get("audio_window") and settings_snap.get("audio_path"):
                        aw0, aw1 = result["audio_window"]
                        temp_dir = tempfile.mkdtemp(prefix="autoedit_fxprev_")
                        self.register_temp_dir(temp_dir)
                        wav_path = os.path.join(temp_dir, "loop.wav")
                        sr_mix = get_mixer_sample_rate(44100)
                        cmd = [
                            self.ffmpeg_exe,
                            "-y",
                            "-ss",
                            f"{aw0:.3f}",
                            "-t",
                            f"{max(0.5, aw1 - aw0):.3f}",
                            "-i",
                            settings_snap["audio_path"],
                            "-vn",
                            "-ac",
                            "2",
                            "-ar",
                            str(sr_mix),
                            "-c:a",
                            "pcm_s16le",
                            wav_path,
                        ]
                        res = subprocess.run(
                            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW
                        )
                        if res.returncode != 0 or not os.path.exists(wav_path):
                            wav_path = None
                            self.cleanup_temp_dir(temp_dir)
                            temp_dir = None
                    elapsed = time.perf_counter() - t0
                except Exception as e:
                    err = str(e)

                    def _err():
                        if st["closed"] or req_id != st["req_id"]:
                            return
                        btn_rebuild.configure(state="normal")
                        lbl_meta.configure(text=f"Vorschau-Fehler: {err}", text_color="#ef4444")

                    self._ui_after(0, _err)
                    return

                def _apply():
                    if st["closed"] or req_id != st["req_id"]:
                        if temp_dir:
                            self.cleanup_temp_dir(temp_dir)
                        return
                    if st["temp_dir"] and st["temp_dir"] != temp_dir:
                        self.cleanup_temp_dir(st["temp_dir"])
                    st["temp_dir"] = temp_dir
                    st["audio_snd"] = None
                    if wav_path and os.path.exists(wav_path):
                        try:
                            st["audio_snd"] = pygame.mixer.Sound(wav_path)
                        except Exception:
                            st["audio_snd"] = None

                    st["fps"] = int(result["fps"])
                    st["drop_t"] = float(result["drop_t"])
                    st["tw"] = int(result["tw"])
                    st["th"] = int(result["th"])
                    st["photos"] = [PIL.ImageTk.PhotoImage(PIL.Image.fromarray(f)) for f in result["frames"]]
                    slider_scrub.configure(to=max(1, len(st["photos"]) - 1))
                    st["idx"] = 0
                    st["playing"] = True
                    btn_play.configure(text="Pause")
                    btn_rebuild.configure(state="normal")

                    drop_plan = next((p for p in result["plan_summary"] if p["is_drop"]), None)
                    fx_info = ""
                    if drop_plan:
                        fx_info = (
                            f" | Drop: {drop_plan['transform']}"
                            f" (Flash {drop_plan['flash']:.2f}, ZoomBlur {drop_plan['zoom_blur']:.2f})"
                        )
                    lbl_meta.configure(
                        text=f"{len(st['photos'])} Frames ({st['tw']}x{st['th']} @ {st['fps']} FPS) "
                        f"in {elapsed:.2f}s{fx_info}",
                        text_color="#38bdf8",
                    )
                    _show_frame(0)
                    _play_preview_audio()
                    _tick()

                self._ui_after(0, _apply)

            threading.Thread(target=_worker, daemon=True).start()

        def _on_close():
            st["closed"] = True
            st["req_id"] += 1
            if st["job"] is not None:
                try:
                    win.after_cancel(st["job"])
                except Exception:
                    pass
                st["job"] = None
            _stop_preview_audio()
            st["audio_snd"] = None
            if st["temp_dir"]:
                self.cleanup_temp_dir(st["temp_dir"])
                st["temp_dir"] = None
            self._fx_preview_win = None
            try:
                win.destroy()
            except Exception:
                pass

        win.bind("<space>", _toggle_play)
        win.protocol("WM_DELETE_WINDOW", _on_close)
        self._center_window(win, min_w=640, min_h=640)
        win.after(60, _trigger_rebuild)
        return win
