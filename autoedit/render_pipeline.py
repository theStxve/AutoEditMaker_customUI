"""Render pipeline: LRU image cache, deterministic resolution logic, FFmpeg fast-path, parallel workers, and 3s effect preview."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import zlib

import cv2
import librosa
from moviepy.editor import (
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
    vfx,
)
import numpy as np
import PIL.Image

from autoedit.audio_analysis import (
    ai_detect_beat_drop,
    compute_preroll_offset,
    quantize_beats_to_frames,
    snap_beats_to_transients,
)
from autoedit.config import (
    IMAGE_EXTS,
    _NO_WINDOW,
    format_eta,
    install_runtime_patches,
    run_ffmpeg,
)
from autoedit.effects_engine import (
    CINEMATIC_LUT,
    FaceReframer,
    _build_vignette_mask,
    apply_film_grain,
    apply_frame_effects,
    build_effect_plan,
    build_grain_field,
    prepare_spinning_token,
    resolve_effect_config,
)

install_runtime_patches()


class ImageCache:
    """
    Thread-sicherer, begrenzter LRU-Bild-Cache.

    Schluessel ist (normierter Pfad, Zielbreite, Zielhoehe, mtime_ns),
    sodass unterschiedliche Zielaufloesungen (z. B. Proxy 480p vs. 1440p)
    niemals kleinskalierte Bilder aus frueheren Laeufen wiederverwenden.
    """

    def __init__(self, max_entries=32, max_bytes=256 * 1024 * 1024):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._cache = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.Lock()

    def _make_key(self, path, tw, th):
        norm = os.path.normcase(os.path.abspath(path))
        try:
            mtime_ns = os.stat(path).st_mtime_ns
        except OSError:
            mtime_ns = 0
        return (norm, int(tw), int(th), int(mtime_ns))

    def get_or_load(self, path, tw, th):
        key = self._make_key(path, tw, th)
        with self._lock:
            arr = self._cache.get(key)
            if arr is not None:
                self._cache.move_to_end(key)
                return arr

        with PIL.Image.open(path) as img_raw:
            img = img_raw.convert("RGB")
            if img.width > tw * 1.5 or img.height > th * 1.5:
                scale = max(tw / float(img.width), th / float(img.height))
                nw = max(1, int(round(img.width * scale)))
                nh = max(1, int(round(img.height * scale)))
                img = img.resize((nw, nh), resample=PIL.Image.LANCZOS)
            arr = np.array(img, dtype=np.uint8)
        arr.setflags(write=False)
        nbytes = int(arr.nbytes)

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            self._cache[key] = arr
            self._total_bytes += nbytes
            while (
                len(self._cache) > self.max_entries
                or (self._total_bytes > self.max_bytes and len(self._cache) > 1)
            ):
                _, old = self._cache.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - int(old.nbytes))
        return arr

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._total_bytes = 0

    def __len__(self):
        with self._lock:
            return len(self._cache)


def probe_media_info(path, cache=None):
    """Liefert (breite, hoehe, dauer) schnell per PIL/OpenCV (mit optionalem Cache)."""
    if cache is not None and path in cache:
        return cache[path]
    info = (0, 0, 0.0)
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in IMAGE_EXTS:
            with PIL.Image.open(path) as im:
                info = (int(im.size[0]), int(im.size[1]), 0.0)
        else:
            cap = cv2.VideoCapture(path)
            try:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                dur = frames / fps if fps > 0 else 0.0
            finally:
                cap.release()
            if w <= 0 or h <= 0:
                probe = VideoFileClip(path)
                w, h = probe.size
                dur = float(probe.duration or 0.0)
                probe.close()
            info = (int(w), int(h), float(dur))
    except Exception:
        info = (0, 0, 0.0)
    if cache is not None:
        cache[path] = info
    return info


def resolve_target_resolution(media_sizes, res_choice, orientation, proxy=False):
    """
    Bestimmt deterministisch die Zielaufloesung (tw, th) unabhaengig von der
    Clip-Reihenfolge (Shuffle-invariant) und respektiert 480p-Proxy auch bei
    orientation == 'original'.
    """
    valid = [(int(w), int(h)) for (w, h) in (media_sizes or []) if w and h and w > 0 and h > 0]
    if valid:
        # Hoechste Quellaufloesung deterministisch bestimmen (unabhaengig von Shuffle)
        orig_w, orig_h = max(valid, key=lambda s: (s[0] * s[1], s[0], s[1]))
    else:
        orig_w, orig_h = 1920, 1080

    res_str = str(res_choice or "")
    orient = str(orientation or "portrait")

    if proxy:
        if orient == "portrait":
            tw, th = 480, 854
        elif orient == "landscape":
            tw, th = 854, 480
        else:
            # Original-Seitenverhaeltnis beibehalten, aber auf <= 480p herunterrechnen
            short_side = min(orig_w, orig_h)
            long_side = max(orig_w, orig_h)
            scale = min(1.0, 480.0 / float(short_side), 854.0 / float(long_side))
            tw = max(2.0, orig_w * scale)
            th = max(2.0, orig_h * scale)
    else:
        if "Auto" in res_str or "Original" in res_str:
            base_w, base_h = max(2, orig_w), max(2, orig_h)
        elif "1440p" in res_str:
            base_w, base_h = 2560, 1440
        else:
            base_w, base_h = 1920, 1080

        if orient == "portrait":
            tw, th = min(base_w, base_h), max(base_w, base_h)
        elif orient == "landscape":
            tw, th = max(base_w, base_h), min(base_w, base_h)
        else:
            if "Auto" in res_str or "Original" in res_str:
                tw, th = orig_w, orig_h
            else:
                target_short = min(base_w, base_h)
                scale = target_short / float(min(orig_w, orig_h))
                tw = max(2.0, orig_w * scale)
                th = max(2.0, orig_h * scale)

    tw = max(2, int(round(tw / 2.0)) * 2)
    th = max(2, int(round(th / 2.0)) * 2)
    return tw, th


def build_ffmpeg_filtergraph(
    tw,
    th,
    fps,
    scale_mode="fill",
    speed_mult=1.0,
    allow_vignette=False,
    apply_cinematic_lut=False,
):
    """Erstellt einen nativen FFmpeg-Videofiltergraph fuer schnelle Clean-Cuts."""
    filters = []
    if scale_mode == "fit":
        filters.append(
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=bilinear,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        filters.append(
            f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={tw}:{th}"
        )

    if speed_mult > 1.001:
        filters.append(f"setpts=PTS/{speed_mult:.4f}")

    filters.append(f"fps={int(fps)}")

    if allow_vignette:
        filters.append("vignette=angle=PI/5")

    if apply_cinematic_lut:
        filters.append("curves=all='0/0 0.25/0.09 0.5/0.5 0.75/0.91 1/1'")

    filters.append("format=yuv420p,setsar=1")
    return ",".join(filters)


def can_use_ffmpeg_fastpath(task, grain_amount=0.0, enable_auto_reframe=False):
    """
    Prueft, ob ein Segment nativ per FFmpeg-Filtergraph (ohne Python-Frame-Loop)
    gerendert werden kann.
    """
    if task.get("kind") != "cut":
        return False
    if enable_auto_reframe:
        return False
    if task.get("has_overlay"):
        return False
    if task.get("freeze_on_drop"):
        return False
    if task.get("needs_loop"):
        return False
    if float(grain_amount or 0.0) > 0.0:
        return False

    plan = task.get("plan") or {}
    if plan.get("transform", "none") != "none":
        return False
    if float(plan.get("flash", 0.0)) > 0.0:
        return False
    if float(plan.get("shake", 0.0)) > 0.05:
        return False
    if float(plan.get("zoom_blur", 0.0)) > 0.0:
        return False
    return True


def extract_clip_audio_pcm_ffmpeg(ffmpeg_exe, path, start_s, dur_s, speed_mult=1.0, sr=44100):
    """Extrahiert einen kurzen Stereo-Float32-Audio-Ausschnitt per FFmpeg (thread-sicher)."""
    req_dur = max(0.02, float(dur_s) * float(speed_mult))
    af = f"atempo={speed_mult:.4f}" if speed_mult > 1.001 else "anull"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-ss",
        f"{max(0.0, float(start_s)):.4f}",
        "-t",
        f"{req_dur:.4f}",
        "-i",
        path,
        "-vn",
        "-af",
        af,
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        str(int(sr)),
        "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    if res.returncode != 0 or not res.stdout:
        return None
    n_floats = (len(res.stdout) // 8) * 2
    if n_floats <= 0:
        return None
    arr = np.frombuffer(res.stdout[: n_floats * 4], dtype=np.float32).reshape(-1, 2)
    max_samples = int(round(float(dur_s) * sr))
    return arr[:max_samples].copy()


def render_segment_ffmpeg(
    task,
    ffmpeg_exe,
    tw,
    th,
    fps,
    scale_mode,
    allow_vignette,
    apply_cinematic_lut,
    preset_val,
    crf_val,
    threads,
):
    """Rendert ein einzelnes Clean-Cut-Segment nativ ueber einen FFmpeg-Filtergraph."""
    src_path = task["path"]
    is_img = task["is_image"]
    dur = float(task["duration"])
    speed_mult = float(task.get("speed_mult", 1.0))
    frame_count = max(1, int(task.get("frame_count", max(1, int(round(dur * fps))))))

    vf = build_ffmpeg_filtergraph(
        tw=tw,
        th=th,
        fps=fps,
        scale_mode=scale_mode,
        speed_mult=1.0 if is_img else speed_mult,
        allow_vignette=allow_vignette,
        apply_cinematic_lut=apply_cinematic_lut,
    )

    cmd = [ffmpeg_exe, "-y"]
    if is_img:
        cmd += ["-loop", "1", "-framerate", str(int(fps)), "-t", f"{dur + 0.1:.4f}", "-i", src_path]
    else:
        src_start = max(0.0, float(task["src_start"]))
        req_dur = dur * speed_mult + 0.15
        cmd += ["-ss", f"{src_start:.4f}", "-t", f"{req_dur:.4f}", "-i", src_path]

    cmd += [
        "-an",
        "-vf",
        vf,
        "-r",
        str(int(fps)),
        "-video_track_timescale",
        str(int(fps) * 1000),
        "-frames:v",
        str(frame_count),
        "-c:v",
        "libx264",
        "-preset",
        str(preset_val),
        "-crf",
        str(crf_val),
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-x264-params",
        "aq-mode=3:aq-strength=1.0:deblock=-1,-1",
        "-threads",
        str(max(1, int(threads))),
        "-movflags",
        "+faststart",
        task["out_path"],
    ]
    run_ffmpeg(cmd)


def plan_render_segments(
    durations,
    clean_frame_indices,
    video_paths,
    media_durations,
    fps,
    fx_cfg,
    intensity,
    allow_speedramp,
    kick_env,
    kick_sr,
    kick_hop,
    edit_offset,
    active_drop_index,
    has_overlay,
    active_overlay_start,
    render_seed,
    temp_dir,
):
    """
    Sequentieller, deterministischer Segment-Planer.

    Berechnet alle Cut-Positionen, Effekt-Plaene, Collage/Spin-Kacheln und
    Clip-Offsets vorab, sodass die eigentliche Segment-Kodierung sicher und
    deterministisch parallel auf mehreren Workern laufen kann.
    """
    effect_rng = random.Random(render_seed)
    cut_rng = random.Random(render_seed + 101)

    video_positions = {}
    collage_prob = float(fx_cfg.get("collage_prob", 0.0))
    spin_prob = float(fx_cfg.get("spin_prob", 0.0))
    collage_seen = 0
    collage16_seen = 0
    drop_window_s = 8.0
    drop_start_t = (active_drop_index / float(fps)) if active_drop_index is not None else None

    total_dur_count = len(durations)
    tasks = []
    clip_idx = 0
    i = 0

    def _alloc_src_range(path, req_dur):
        ext = os.path.splitext(path)[1].lower()
        if ext in IMAGE_EXTS:
            return 0.0, False
        src_dur = float(media_durations.get(path, 0.0))
        if src_dur <= 0.0:
            return 0.0, True
        safe_max = max(0.1, src_dur - 0.05)
        if path in video_positions:
            cs = video_positions[path]
            if cs >= safe_max:
                cs = 0.0
        else:
            max_s = max(0.0, safe_max - req_dur)
            cs = cut_rng.uniform(0.0, max_s) if max_s > 0.0 else 0.0
        end_s = min(cs + req_dur, safe_max)
        video_positions[path] = end_s if end_s < safe_max else 0.0
        needs_loop = (end_s - cs) < (req_dur - 1e-3)
        return float(cs), bool(needs_loop)

    while i < total_dur_count:
        duration = max(0.10, float(durations[i]))
        frame_count = max(1, int(clean_frame_indices[i + 1] - clean_frame_indices[i]))
        cut_global_start = clean_frame_indices[i] / float(fps)
        cur_path = video_paths[clip_idx]
        is_image = os.path.splitext(cur_path)[1].lower() in IMAGE_EXTS
        is_drop_cut = active_drop_index is not None and clean_frame_indices[i] == active_drop_index

        use_speedramp = bool(allow_speedramp and (not is_image) and (duration < 0.8) and (i % 3 == 0))
        speed_mult = 1.30 if use_speedramp else 1.0

        kick_strength = 0.0
        if kick_env is not None:
            try:
                k_idx = int(round(((cut_global_start + edit_offset) * kick_sr) / kick_hop))
                if 0 <= k_idx < len(kick_env):
                    k_hi = min(len(kick_env), k_idx + 8)
                    kick_strength = float(np.clip(np.max(kick_env[k_idx:k_hi]), 0.0, 1.0))
            except Exception:
                kick_strength = 0.0

        plan = build_effect_plan(
            i, total_dur_count, cut_global_start, kick_strength, is_drop_cut, fx_cfg, intensity, effect_rng
        )

        available_after = total_dur_count - i - 1
        near_drop = False
        if drop_start_t is not None:
            gap = drop_start_t - cut_global_start
            if 0.0 < gap <= drop_window_s:
                near_drop = True

        do_16 = (
            near_drop
            and collage_prob > 0.0
            and available_after >= 4
            and collage16_seen < 1
            and effect_rng.random() < 0.55
        )
        do_collage = (
            not do_16
            and collage_prob > 0.0
            and available_after >= 3
            and collage_seen < 5
            and effect_rng.random() < collage_prob
        )
        do_spin = not do_16 and not do_collage and spin_prob > 0.0 and effect_rng.random() < spin_prob

        seg_idx = len(tasks)
        out_path = os.path.join(temp_dir, f"seg_{seg_idx:04d}.mp4")

        if do_16 or do_collage or do_spin:
            if do_16:
                num_steps = min(4, max(1, available_after // 4))
                step_durs = [max(float(durations[i + 1 + j]), 0.1) for j in range(num_steps)]
                seg_dur = duration + sum(step_durs)
                bg_cs, bg_loop = _alloc_src_range(cur_path, seg_dur)
                tiles = []
                tile_idx = 0
                t_offset = duration
                for step in range(num_steps):
                    step_rem = sum(step_durs[step:])
                    for _ in range(4):
                        if tile_idx >= 16:
                            break
                        t_path = video_paths[(clip_idx + 1 + tile_idx) % len(video_paths)]
                        t_cs, t_loop = _alloc_src_range(t_path, step_rem)
                        tiles.append(
                            {
                                "path": t_path,
                                "src_start": t_cs,
                                "needs_loop": t_loop,
                                "dur": step_rem,
                                "start": t_offset,
                                "slot": tile_idx,
                            }
                        )
                        tile_idx += 1
                    t_offset += step_durs[step]
                tasks.append(
                    {
                        "seg_idx": seg_idx,
                        "cut_idx": i,
                        "kind": "collage_16",
                        "label": "16-Collage",
                        "path": cur_path,
                        "is_image": is_image,
                        "src_start": bg_cs,
                        "needs_loop": bg_loop,
                        "duration": seg_dur,
                        "frame_count": int(round(seg_dur * fps)),
                        "cut_global_start": cut_global_start,
                        "tiles": tiles,
                        "has_overlay": bool(has_overlay and (cut_global_start + seg_dur >= active_overlay_start)),
                        "out_path": out_path,
                    }
                )
                collage_seen += 1
                collage16_seen += 1
                clip_idx = (clip_idx + 1 + num_steps) % len(video_paths)
                i += 1 + num_steps
                continue

            if do_collage:
                num_steps = min(4, available_after)
                step_durs = [max(float(durations[i + 1 + j]), 0.1) for j in range(num_steps)]
                seg_dur = duration + sum(step_durs)
                bg_cs, bg_loop = _alloc_src_range(cur_path, seg_dur)
                tiles = []
                t_offset = duration
                for q in range(num_steps):
                    q_path = video_paths[(clip_idx + 1 + q) % len(video_paths)]
                    q_rem = sum(step_durs[q:])
                    q_cs, q_loop = _alloc_src_range(q_path, q_rem)
                    tiles.append(
                        {
                            "path": q_path,
                            "src_start": q_cs,
                            "needs_loop": q_loop,
                            "dur": q_rem,
                            "start": t_offset,
                            "slot": q,
                        }
                    )
                    t_offset += step_durs[q]
                tasks.append(
                    {
                        "seg_idx": seg_idx,
                        "cut_idx": i,
                        "kind": "collage_4",
                        "label": "Collage",
                        "path": cur_path,
                        "is_image": is_image,
                        "src_start": bg_cs,
                        "needs_loop": bg_loop,
                        "duration": seg_dur,
                        "frame_count": int(round(seg_dur * fps)),
                        "cut_global_start": cut_global_start,
                        "tiles": tiles,
                        "has_overlay": bool(has_overlay and (cut_global_start + seg_dur >= active_overlay_start)),
                        "out_path": out_path,
                    }
                )
                collage_seen += 1
                clip_idx = (clip_idx + 1 + num_steps) % len(video_paths)
                i += 1 + num_steps
                continue

            # Spin
            sp_cs, sp_loop = _alloc_src_range(cur_path, duration)
            tasks.append(
                {
                    "seg_idx": seg_idx,
                    "cut_idx": i,
                    "kind": "spin",
                    "label": "Spin",
                    "path": cur_path,
                    "is_image": is_image,
                    "src_start": sp_cs,
                    "needs_loop": sp_loop,
                    "duration": duration,
                    "frame_count": frame_count,
                    "cut_global_start": cut_global_start,
                    "has_overlay": bool(has_overlay and (cut_global_start + duration >= active_overlay_start)),
                    "out_path": out_path,
                }
            )
            collage_seen += 1
            clip_idx = (clip_idx + 1) % len(video_paths)
            i += 1
            continue

        # Standard Beat Cut
        src_start, needs_loop = _alloc_src_range(cur_path, duration * speed_mult)
        tasks.append(
            {
                "seg_idx": seg_idx,
                "cut_idx": i,
                "kind": "cut",
                "label": "Beat-Clip",
                "path": cur_path,
                "is_image": is_image,
                "src_start": src_start,
                "needs_loop": needs_loop,
                "duration": duration,
                "frame_count": frame_count,
                "cut_global_start": cut_global_start,
                "is_drop_cut": is_drop_cut,
                "freeze_on_drop": bool(is_drop_cut and fx_cfg.get("freeze_on_drop") and not is_image),
                "use_speedramp": use_speedramp,
                "speed_mult": speed_mult,
                "plan": plan,
                "has_overlay": bool(has_overlay and (cut_global_start + duration >= active_overlay_start)),
                "out_path": out_path,
            }
        )
        clip_idx = (clip_idx + 1) % len(video_paths)
        i += 1

    return tasks


def execute_render_pipeline(
    start_t,
    end_t,
    out_path,
    settings,
    ffmpeg_exe,
    image_cache,
    media_info_cache=None,
    custom_beat_times=None,
    mode="auto",
    pre_master_audio=None,
    proxy=False,
    batch_label=None,
    is_cancelled=None,
    set_status=None,
    set_eta=None,
    register_temp_dir=None,
    cleanup_temp_dir=None,
    on_render_done=None,
    on_error=None,
):
    """
    Fuehrt den kompletten Render-Durchlauf aus (Step 1 Analyse, Step 2 Parallele
    Segment-Worker + FFmpeg-Fast-Path, Step 3 Concat & Studio Master Audio Mux).
    """
    is_cancelled = is_cancelled or (lambda: False)
    set_status = set_status or (lambda _t, _p=None: None)
    set_eta = set_eta or (lambda _t: None)

    temp_dir = tempfile.mkdtemp(prefix="autoedit_render_")
    if register_temp_dir:
        register_temp_dir(temp_dir)

    success = False
    render_t0 = time.time()
    try:
        cfg = dict(settings)
        if custom_beat_times is None:
            custom_beat_times = cfg.get("manual_cuts") or None
        elif not custom_beat_times:
            custom_beat_times = None

        total_duration = end_t - start_t
        orientation = cfg["orientation"]
        scale_mode = cfg["scale_mode"]
        pace_choice = cfg["pace_choice"]
        fps = int(cfg["fps"])
        clip_audio_setting = cfg["clip_audio_setting"]
        enable_fade_out = cfg["enable_fade_out"]
        apply_cinematic_lut = cfg["apply_cinematic_lut"]
        enable_auto_loudness = cfg["enable_auto_loudness"]
        audio_source_path = cfg["audio_path"]
        video_paths = list(cfg["video_paths"])
        if not video_paths:
            raise ValueError("Keine Medien ausgewaehlt.")

        quality_str = cfg["quality_str"]
        if "Maximal" in quality_str:
            crf_val = "14"
            preset_val = "veryfast"
        elif "Ultra-Fast" in quality_str:
            crf_val = "20"
            preset_val = "ultrafast"
        else:
            crf_val = "16"
            preset_val = "veryfast"

        res_choice = cfg["res_choice"]
        intensity = float(cfg["fx_intensity"])
        allow_speedramp = bool(cfg["allow_speedramp"])

        fx_cfg = resolve_effect_config(cfg)
        allow_vignette = bool(cfg["allow_vignette"]) and bool(fx_cfg.get("vignette", True))
        grain_amount = float(fx_cfg.get("grain", 0.0))

        seed_src = (
            f"{os.path.basename(audio_source_path or '')}|{start_t:.3f}|"
            f"{total_duration:.3f}|{cfg.get('variant', 0)}"
        )
        render_seed = zlib.crc32(seed_src.encode("utf-8")) & 0x7FFFFFFF

        enable_snap = cfg["enable_snap"]
        preroll_choice = cfg["preroll_choice"]
        ai_audio_analysis = cfg["ai_audio_analysis"]
        overlay_manual_sec = cfg["overlay_manual_sec"]
        enable_auto_reframe = bool(cfg["ai_reframe"] and orientation == "portrait")

        if proxy:
            fps = min(30, int(cfg["fps"]) if cfg["fps"] else 30)
            crf_val = "30"
            preset_val = "ultrafast"
            res_choice = "Proxy (480p)"

        overlay_img = cfg["overlay_img_path"]
        has_overlay = bool(cfg["enable_overlay"] and overlay_img and os.path.exists(overlay_img))
        overlay_start_type = cfg["overlay_start_type"]
        overlay_corner_mode = cfg["overlay_corner_mode"]
        overlay_size_str = cfg["overlay_size_str"]
        overlay_speed_val = cfg["overlay_speed_val"]
        overlay_opacity_val = cfg["overlay_opacity_val"]
        overlay_circular = cfg["overlay_circular"]

        prefix = f"{batch_label} | " if batch_label else ""

        # Master audio extraction
        master_audio_path = os.path.join(temp_dir, "master_audio.wav")
        if pre_master_audio and os.path.exists(pre_master_audio):
            shutil.copy(pre_master_audio, master_audio_path)
        else:
            set_status(f"{prefix}Schritt 1/3: Lese Musik-Passage...", 0.04)
            run_ffmpeg(
                [
                    ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{start_t:.3f}",
                    "-i",
                    audio_source_path,
                    "-t",
                    f"{total_duration:.3f}",
                    "-vn",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    master_audio_path,
                ]
            )

        if is_cancelled():
            raise InterruptedError("Vorgang abgebrochen.")

        # STEP 1: Multi-Band Transient Audio-Analyse & Drop-Erkennung
        set_status(f"{prefix}Schritt 1/3: Multi-Band Audio-Analyse & Transient-Tracking...", 0.08)
        sr = 22050
        y, _ = librosa.load(master_audio_path, sr=sr)
        y_percussive = librosa.effects.percussive(y, margin=2.2)
        env_low = librosa.onset.onset_strength(y=y_percussive, sr=sr, fmax=280)
        env_high = librosa.onset.onset_strength(y=y_percussive, sr=sr, fmin=800, fmax=5500)
        onset_env = env_low * 1.0 + env_high * 0.65

        kick_sr = sr
        kick_hop = 512
        kick_env = np.asarray(env_low, dtype=np.float32)
        kick_env = kick_env / (float(np.percentile(kick_env, 98)) + 1e-9)

        drop_timestamp = 0.0
        if ai_audio_analysis or (has_overlay and overlay_start_type == "drop"):
            try:
                drop_timestamp = float(ai_detect_beat_drop(y, sr, total_duration))
            except Exception:
                drop_timestamp = 0.0

        if is_cancelled():
            raise InterruptedError("Vorgang abgebrochen.")

        if custom_beat_times is None:
            if mode == "onsets":
                set_status(f"{prefix}Schritt 1/3: Erfasse dynamische Onset-Peaks...", 0.12)
                hop_len = 512
                onset_frames = librosa.onset.onset_detect(
                    onset_envelope=onset_env, sr=sr, hop_length=hop_len, backtrack=True, wait=6, delta=0.07
                )
                beat_times = [float(b) for b in librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_len)]
                if enable_snap:
                    beat_times = snap_beats_to_transients(beat_times, onset_env, sr, hop=hop_len, max_shift=0.06)
            else:
                set_status(f"{prefix}Schritt 1/3: Berechne Multi-Band Takt & Backtrack-Attack...", 0.12)
                _tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
                beat_frames = librosa.onset.onset_backtrack(beat_frames, energy=onset_env)
                raw_beats = librosa.frames_to_time(beat_frames, sr=sr)

                rms = librosa.feature.rms(y=y)[0]
                mean_rms = float(np.mean(rms)) if len(rms) > 0 else 0.01

                if drop_timestamp > 0.05 and len(raw_beats) > 0:
                    nearest_idx = int(np.argmin(np.abs(np.array(raw_beats) - drop_timestamp)))
                    drop_timestamp = float(raw_beats[nearest_idx])

                beat_times = [float(b) for b in raw_beats]
                if len(beat_times) > 1:
                    merged = []
                    idx = 0
                    while idx < len(beat_times) - 1:
                        t_cur = beat_times[idx]
                        t_next = beat_times[idx + 1]
                        f_start = librosa.time_to_frames(t_cur, sr=sr)
                        f_end = librosa.time_to_frames(t_next, sr=sr)
                        seg_rms = float(np.mean(rms[f_start:f_end])) if f_end > f_start else mean_rms
                        merged.append(t_cur)
                        if seg_rms < mean_rms * 0.60:
                            idx = min(len(beat_times) - 1, idx + 2)
                        else:
                            idx += 1
                    merged.append(beat_times[-1])
                    beat_times = merged

                if enable_snap:
                    beat_times = snap_beats_to_transients(beat_times, onset_env, sr, hop=512, max_shift=0.06)

            beat_times = sorted(b for b in beat_times if 0.0 < b < total_duration)
            beat_times = [0.0] + beat_times + [total_duration]

            dense_beats = [beat_times[0]]
            for k in range(len(beat_times) - 1):
                t1, t2 = beat_times[k], beat_times[k + 1]
                diff = t2 - t1
                if diff > 2.5:
                    sub_cuts = int(np.ceil(diff / 1.5))
                    for s in range(1, sub_cuts):
                        dense_beats.append(t1 + (diff * s / sub_cuts))
                dense_beats.append(t2)
            beat_times = dense_beats

            if "2x Schnell" in pace_choice:
                fast_beats = []
                for k in range(len(beat_times) - 1):
                    fast_beats.append(beat_times[k])
                    mid = (beat_times[k] + beat_times[k + 1]) / 2.0
                    if (mid - beat_times[k]) >= 0.15:
                        fast_beats.append(mid)
                fast_beats.append(beat_times[-1])
                beat_times = fast_beats
            elif "0.5x Entspannt" in pace_choice:
                calm_beats = [beat_times[0]]
                for k in range(1, len(beat_times) - 1, 2):
                    calm_beats.append(beat_times[k])
                calm_beats.append(beat_times[-1])
                beat_times = calm_beats

            sanitized_beats = [beat_times[0]]
            for b in beat_times[1:]:
                if b - sanitized_beats[-1] >= 0.15:
                    sanitized_beats.append(b)
            sanitized_beats[-1] = total_duration
            beat_times = sanitized_beats
        else:
            set_status(
                f"{prefix}Schritt 1/3: Verwende {max(0, len(custom_beat_times) - 2)} manuelle Schnitte...", 0.15
            )
            inner = sorted(float(b) for b in custom_beat_times if 0.05 < float(b) < total_duration - 0.05)
            beat_times = [0.0] + inner + [total_duration]

        del y, y_percussive, env_low, env_high, onset_env

        if is_cancelled():
            raise InterruptedError("Vorgang abgebrochen.")

        # Drop-Pre-Roll
        edit_offset, beat_times, drop_timestamp = compute_preroll_offset(
            beat_times,
            drop_timestamp,
            total_duration,
            preroll_choice,
            is_manual=(custom_beat_times is not None),
        )
        effective_duration = total_duration - edit_offset

        clean_frame_indices, _frame_counts, durations = quantize_beats_to_frames(
            beat_times, effective_duration, fps
        )

        active_drop_index = None
        if drop_timestamp > 0.05 and len(clean_frame_indices) > 1:
            starts = np.array(clean_frame_indices[:-1], dtype=np.float64) / float(fps)
            nearest = int(np.argmin(np.abs(starts - drop_timestamp)))
            if abs(starts[nearest] - drop_timestamp) < 0.35:
                active_drop_index = clean_frame_indices[nearest]

        if has_overlay:
            if overlay_start_type == "start":
                active_overlay_start = 0.0
            elif overlay_start_type == "drop":
                active_overlay_start = (
                    drop_timestamp if drop_timestamp > 0 else max(0.0, overlay_manual_sec - edit_offset)
                )
            else:
                active_overlay_start = max(0.0, min(effective_duration, overlay_manual_sec - edit_offset))
        else:
            active_overlay_start = 999999.0

        # STEP 2: Deterministische Zielaufloesung + Parallele Segment-Worker / FFmpeg Fast-Path
        set_status(f"{prefix}Schritt 2/3: Berechne Canvas & plane Segmente...", 0.20)

        media_sizes = []
        media_durations = {}
        unique_paths = list(dict.fromkeys(video_paths))
        for fp in unique_paths:
            w, h, dur = probe_media_info(fp, cache=media_info_cache)
            if w > 0 and h > 0:
                media_sizes.append((w, h))
            media_durations[fp] = dur

        tw, th = resolve_target_resolution(media_sizes, res_choice, orientation, proxy=proxy)

        vignette_mask = _build_vignette_mask(tw, th) if allow_vignette else None
        grain_field = build_grain_field(th, tw, grain_amount, render_seed + 13)

        prepared_token = None
        center_pos = (0, 0)
        corners = [(0, 0)] * 4
        if has_overlay:
            prepared_token, center_pos, corners = prepare_spinning_token(
                overlay_img, tw, th, overlay_size_str, overlay_circular, overlay_opacity_val
            )

        if "Dezent 15%" in clip_audio_setting:
            clip_audio_vol = 0.15
        elif "Mittel 35%" in clip_audio_setting:
            clip_audio_vol = 0.35
        else:
            clip_audio_vol = 0.0

        clip_audio_sr = 44100
        clip_audio_buf = None
        clip_audio_lock = threading.Lock()
        if clip_audio_vol > 0.0:
            clip_audio_buf = np.zeros(
                (int(np.ceil(effective_duration * clip_audio_sr)) + clip_audio_sr, 2),
                dtype=np.float32,
            )

        def _mix_clip_pcm(arr, start_s):
            if arr is None or len(arr) == 0 or clip_audio_buf is None:
                return
            i0 = int(round(start_s * clip_audio_sr))
            with clip_audio_lock:
                n = min(len(arr), len(clip_audio_buf) - i0)
                if n > 0 and i0 >= 0:
                    clip_audio_buf[i0: i0 + n] += arr[:n] * clip_audio_vol

        def _open_source_local(path):
            ext_ = os.path.splitext(path)[1].lower()
            if ext_ in IMAGE_EXTS:
                arr = image_cache.get_or_load(path, tw, th)
                return ImageClip(arr)
            return VideoFileClip(path)

        def _cut_source_at(src, src_start, dur):
            if isinstance(src, ImageClip):
                return src.set_duration(dur)
            safe_max_dur = max(0.1, float(src.duration or 0.1) - 0.05)
            cs = max(0.0, min(float(src_start), max(0.0, safe_max_dur - 0.05)))
            end_s = min(cs + dur, safe_max_dur)
            sc = src.subclip(cs, end_s)
            if sc.duration < dur:
                sc = sc.fx(vfx.loop, duration=dur)
            return sc

        def _fit_clip(clip, target_w, target_h, reframer=None):
            cw, ch = clip.size
            if cw <= 0 or ch <= 0:
                return clip
            src_ratio = cw / float(ch)
            dst_ratio = target_w / float(target_h)

            if scale_mode == "fit":
                scale = min(target_w / float(cw), target_h / float(ch), 1.0)
                resized = clip.resize(scale) if scale < 0.999 else clip
                if tuple(resized.size) == (target_w, target_h):
                    return resized
                return resized.on_color(size=(target_w, target_h), color=(0, 0, 0), pos="center")

            if src_ratio > dst_ratio:
                crop_w = min(int(round(ch * dst_ratio)), cw)
                crop_h = ch
            else:
                crop_w = cw
                crop_h = min(int(round(cw / dst_ratio)), ch)

            left = (cw - crop_w) // 2
            top = (ch - crop_h) // 2
            cropped = clip.crop(x1=left, y1=top, x2=left + crop_w, y2=top + crop_h)
            scale = min(target_w / float(crop_w), target_h / float(crop_h))
            resized = cropped.resize(scale) if abs(scale - 1.0) > 0.001 else cropped

            if tuple(resized.size) == (target_w, target_h):
                base = resized
            else:
                base = resized.resize((max(target_w, resized.size[0]), max(target_h, resized.size[1])))
                lft = max(0, (base.size[0] - target_w) // 2)
                ttop = max(0, (base.size[1] - target_h) // 2)
                base = base.crop(x1=lft, y1=ttop, x2=lft + target_w, y2=ttop + target_h)

            if tuple(base.size) != (target_w, target_h):
                base = base.resize((target_w, target_h))

            if reframer is None:
                return base

            def reframe_picker(gf, t):
                frame = gf(t)
                ratio = reframer.track_center(frame)
                if ratio is None:
                    cx = base.size[0] / 2.0
                else:
                    cx = ratio * base.size[0]
                    cx = max(target_w / 2.0, min(base.size[0] - target_w / 2.0, cx))
                lft = int(round(cx - target_w / 2.0))
                ttop = max(0, (base.size[1] - target_h) // 2)
                lft = max(0, min(base.size[0] - target_w, lft))
                return frame[ttop: ttop + target_h, lft: lft + target_w]

            return base.fl(reframe_picker)

        def _apply_spinning_overlay(clip, cur_cut_idx, cut_global_start):
            if prepared_token is None:
                return clip
            if "In der Mitte" in overlay_corner_mode:
                target_pos = prev_pos = center_pos
            elif "Wechselt zum Takt" in overlay_corner_mode:
                target_pos = corners[cur_cut_idx % 4]
                prev_pos = corners[(cur_cut_idx - 1) % 4]
            elif "Oben Links" in overlay_corner_mode:
                target_pos = prev_pos = corners[0]
            elif "Oben Rechts" in overlay_corner_mode:
                target_pos = prev_pos = corners[1]
            elif "Unten Rechts" in overlay_corner_mode:
                target_pos = prev_pos = corners[2]
            else:
                target_pos = prev_pos = corners[3]

            token_local = prepared_token.copy()

            def overlay_frame(gf, t):
                frame = gf(t)
                global_t = cut_global_start + t
                if global_t < active_overlay_start:
                    return frame
                rel_t = global_t - active_overlay_start
                slide_dur = 0.12
                if "Wechselt zum Takt" in overlay_corner_mode and t < slide_dur and cur_cut_idx > 0:
                    prog = min(1.0, t / slide_dur)
                    ease = 1.0 - ((1.0 - prog) ** 3)
                    cx = int(prev_pos[0] + (target_pos[0] - prev_pos[0]) * ease)
                    cy = int(prev_pos[1] + (target_pos[1] - prev_pos[1]) * ease)
                else:
                    cx, cy = target_pos
                angle = (rel_t * 360.0 * overlay_speed_val) % 360.0
                rotated = token_local.rotate(-angle, resample=PIL.Image.BILINEAR)
                bg_pil = PIL.Image.fromarray(frame.astype(np.uint8))
                bg_pil.paste(rotated, (cx, cy), rotated)
                return np.array(bg_pil)

            return clip.fl(overlay_frame)

        def _apply_finishing(clip):
            if grain_field is None and not apply_cinematic_lut and not (allow_vignette and vignette_mask is not None):
                return clip
            counter = [0]

            def finisher(gf, t):
                frame = gf(t)
                if allow_vignette and vignette_mask is not None:
                    frame = cv2.multiply(frame, vignette_mask, scale=1.0 / 255.0)
                if apply_cinematic_lut:
                    frame = cv2.LUT(frame, CINEMATIC_LUT)
                if grain_field is not None:
                    frame = apply_film_grain(frame, grain_field, counter[0])
                    counter[0] += 1
                return frame

            return clip.fl(finisher)

        tasks = plan_render_segments(
            durations=durations,
            clean_frame_indices=clean_frame_indices,
            video_paths=video_paths,
            media_durations=media_durations,
            fps=fps,
            fx_cfg=fx_cfg,
            intensity=intensity,
            allow_speedramp=allow_speedramp,
            kick_env=kick_env,
            kick_sr=kick_sr,
            kick_hop=kick_hop,
            edit_offset=edit_offset,
            active_drop_index=active_drop_index,
            has_overlay=has_overlay,
            active_overlay_start=active_overlay_start,
            render_seed=render_seed,
            temp_dir=temp_dir,
        )

        total_tasks = len(tasks)
        cpu_count = os.cpu_count() or 4
        max_workers = max(1, min(4, cpu_count // 2, total_tasks))
        per_worker_threads = max(2, cpu_count // max_workers)

        def _write_moviepy_segment(clip_to_write, out_file):
            clip_to_write.write_videofile(
                out_file,
                fps=fps,
                codec="libx264",
                audio=False,
                threads=per_worker_threads,
                logger=None,
                ffmpeg_params=[
                    "-preset",
                    preset_val,
                    "-crf",
                    crf_val,
                    "-profile:v",
                    "high",
                    "-pix_fmt",
                    "yuv420p",
                    "-video_track_timescale",
                    str(int(fps) * 1000),
                    "-x264-params",
                    "aq-mode=3:aq-strength=1.0:deblock=-1,-1",
                    "-movflags",
                    "+faststart",
                ],
            )

        def _render_moviepy_task(task):
            reframer = FaceReframer() if enable_auto_reframe else None
            kind = task["kind"]
            dur = float(task["duration"])
            cut_global_start = float(task["cut_global_start"])
            cut_idx = int(task["cut_idx"])

            if kind in ("collage_4", "collage_16"):
                source_clip = _open_source_local(task["path"])
                extra = []
                seg_clip = None
                try:
                    bg = _fit_clip(_cut_source_at(source_clip, task["src_start"], dur), tw, th).set_duration(dur)
                    if kind == "collage_4":
                        qw, qh = max(2, tw // 2), max(2, th // 2)
                        positions = [(0, 0), (tw // 2, 0), (0, th // 2), (tw // 2, th // 2)]
                    else:
                        qw, qh = max(2, tw // 4), max(2, th // 4)
                        positions = [(c * qw, r * qh) for r in range(4) for c in range(4)]

                    layers = [bg]
                    for tile_spec in task["tiles"]:
                        t_src = _open_source_local(tile_spec["path"])
                        extra.append(t_src)
                        tile = _fit_clip(
                            _cut_source_at(t_src, tile_spec["src_start"], tile_spec["dur"]), qw, qh
                        )
                        tile = (
                            tile.without_audio()
                            .set_start(tile_spec["start"])
                            .set_position(positions[tile_spec["slot"]])
                        )
                        layers.append(tile)

                    seg_clip = CompositeVideoClip(layers, size=(tw, th)).without_audio().set_duration(dur)
                    if task.get("has_overlay"):
                        seg_clip = _apply_spinning_overlay(seg_clip, cut_idx, cut_global_start)
                    seg_clip = _apply_finishing(seg_clip)
                    _write_moviepy_segment(seg_clip, task["out_path"])
                finally:
                    if seg_clip is not None:
                        try:
                            seg_clip.close()
                        except Exception:
                            pass
                    try:
                        source_clip.close()
                    except Exception:
                        pass
                    for ex in extra:
                        try:
                            ex.close()
                        except Exception:
                            pass
                return

            if kind == "spin":
                source_clip = _open_source_local(task["path"])
                seg_clip = None
                try:
                    src = _fit_clip(_cut_source_at(source_clip, task["src_start"], dur), tw, th)

                    def spin_frame(gf, t):
                        frame = gf(t)
                        angle = (t / max(0.01, dur)) * 360.0
                        img = PIL.Image.fromarray(frame)
                        return np.array(img.rotate(-angle, resample=PIL.Image.BILINEAR))

                    spun = src.fl(spin_frame)
                    big = spun.resize(1.42)
                    seg_clip = (
                        big.crop(x_center=big.w / 2, y_center=big.h / 2, width=tw, height=th)
                        .without_audio()
                        .set_duration(dur)
                    )
                    if task.get("has_overlay"):
                        seg_clip = _apply_spinning_overlay(seg_clip, cut_idx, cut_global_start)
                    seg_clip = _apply_finishing(seg_clip)
                    _write_moviepy_segment(seg_clip, task["out_path"])
                finally:
                    if seg_clip is not None:
                        try:
                            seg_clip.close()
                        except Exception:
                            pass
                    try:
                        source_clip.close()
                    except Exception:
                        pass
                return

            # Standard cut with effects
            source_clip = _open_source_local(task["path"])
            sub_clip = None
            try:
                speed_mult = float(task.get("speed_mult", 1.0))
                use_speedramp = bool(task.get("use_speedramp", False))
                if use_speedramp:
                    raw_cut = _cut_source_at(source_clip, task["src_start"], dur * speed_mult)
                    sub_clip = _fit_clip(raw_cut, tw, th, reframer=reframer).fx(vfx.speedx, speed_mult)
                    if sub_clip.duration < dur:
                        sub_clip = sub_clip.fx(vfx.loop, duration=dur)
                    else:
                        sub_clip = sub_clip.subclip(0, dur)
                else:
                    raw_cut = _cut_source_at(source_clip, task["src_start"], dur)
                    sub_clip = _fit_clip(raw_cut, tw, th, reframer=reframer)

                if task.get("freeze_on_drop") and not isinstance(source_clip, ImageClip):
                    try:
                        freeze_t = min(2.5 / float(fps), dur * 0.35)
                        held = sub_clip.to_ImageClip(t=0, duration=freeze_t)
                        rest = sub_clip.subclip(freeze_t, dur)
                        sub_clip = concatenate_videoclips(
                            [
                                held,
                                rest if rest.duration > 0.01 else sub_clip.to_ImageClip(t=0, duration=dur - freeze_t),
                            ],
                            method="chain",
                        ).set_duration(dur)
                    except Exception:
                        pass

                plan = task["plan"]
                has_warp = (
                    plan["amount"] > 0.0005
                    or plan["shake"] > 0.05
                    or plan["zoom_blur"] > 0.0
                    or plan["flash"] > 0.0
                )
                has_finish = (
                    (grain_field is not None)
                    or (allow_vignette and vignette_mask is not None)
                    or apply_cinematic_lut
                )
                if has_warp or has_finish:
                    counter = [0]

                    def process_frame(gf, t):
                        idx_f = counter[0]
                        counter[0] += 1
                        return apply_frame_effects(
                            gf(t),
                            t,
                            plan,
                            tw,
                            th,
                            allow_vignette=allow_vignette,
                            vignette_mask=vignette_mask,
                            apply_cinematic_lut=apply_cinematic_lut,
                            grain_field=grain_field,
                            frame_index=idx_f,
                        )

                    sub_clip = sub_clip.fl(process_frame)

                if task.get("has_overlay"):
                    sub_clip = _apply_spinning_overlay(sub_clip, cut_idx, cut_global_start)

                if clip_audio_buf is not None and not task["is_image"]:
                    try:
                        pcm = extract_clip_audio_pcm_ffmpeg(
                            ffmpeg_exe,
                            task["path"],
                            task["src_start"],
                            dur,
                            speed_mult=speed_mult if use_speedramp else 1.0,
                            sr=clip_audio_sr,
                        )
                        _mix_clip_pcm(pcm, cut_global_start)
                    except Exception as e:
                        print(f"[Clip-Audio] {e}")

                _write_moviepy_segment(sub_clip.without_audio(), task["out_path"])
            finally:
                if sub_clip is not None:
                    try:
                        sub_clip.close()
                    except Exception:
                        pass
                try:
                    source_clip.close()
                except Exception:
                    pass

        def _execute_task(task):
            if is_cancelled():
                raise InterruptedError("Vorgang durch Benutzer abgebrochen.")

            used_fast = False
            if can_use_ffmpeg_fastpath(task, grain_amount=grain_amount, enable_auto_reframe=enable_auto_reframe):
                try:
                    render_segment_ffmpeg(
                        task=task,
                        ffmpeg_exe=ffmpeg_exe,
                        tw=tw,
                        th=th,
                        fps=fps,
                        scale_mode=scale_mode,
                        allow_vignette=allow_vignette,
                        apply_cinematic_lut=apply_cinematic_lut,
                        preset_val=preset_val,
                        crf_val=crf_val,
                        threads=per_worker_threads,
                    )
                    if clip_audio_buf is not None and not task["is_image"]:
                        pcm = extract_clip_audio_pcm_ffmpeg(
                            ffmpeg_exe,
                            task["path"],
                            task["src_start"],
                            task["duration"],
                            speed_mult=task.get("speed_mult", 1.0) if task.get("use_speedramp") else 1.0,
                            sr=clip_audio_sr,
                        )
                        _mix_clip_pcm(pcm, task["cut_global_start"])
                    used_fast = True
                except Exception as e:
                    print(f"[FFmpeg Fast-Path Fallback seg {task['seg_idx']}] {e}")
                    used_fast = False

            if not used_fast:
                _render_moviepy_task(task)
            return task["seg_idx"], used_fast, task["label"]

        clip_loop_t0 = time.time()
        completed = 0
        fast_count = 0
        fx_count = 0

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_execute_task, task): task for task in tasks}
            for fut in as_completed(futures):
                if is_cancelled():
                    for pending in futures:
                        pending.cancel()
                    raise InterruptedError("Vorgang durch Benutzer abgebrochen.")
                _seg_idx, was_fast, label = fut.result()
                completed += 1
                if was_fast:
                    fast_count += 1
                else:
                    fx_count += 1
                pct = 0.20 + (0.68 * (completed / float(max(1, total_tasks))))
                mode_tag = "FFmpeg-Fast" if was_fast else label
                set_status(
                    f"{prefix}Schritt 2/3: Segment {completed}/{total_tasks} "
                    f"[{mode_tag}, {max_workers} Worker] ({fps} FPS, {tw}x{th})...",
                    pct,
                )
                if completed < total_tasks:
                    elapsed = time.time() - clip_loop_t0
                    eta = (elapsed / completed) * (total_tasks - completed)
                    set_eta(f"Restzeit: {format_eta(eta)}")
                else:
                    set_eta("")

        temp_files = [t["out_path"] for t in tasks if os.path.exists(t["out_path"])]
        if is_cancelled():
            raise InterruptedError("Vorgang durch Benutzer abgebrochen.")
        if not temp_files:
            raise RuntimeError("Es wurde kein einziges Segment erzeugt.")

        # STEP 3: Concat + Studio Master Audio Mux
        set_status(f"{prefix}Schritt 3/3: Finale Zusammensetzung...", 0.90)

        concat_txt = os.path.join(temp_dir, "concat_list.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for tp in temp_files:
                f.write(f"file '{os.path.abspath(tp).replace(os.sep, '/')}'\n")

        visual_concat_mp4 = os.path.join(temp_dir, "visual_concat.mp4")
        try:
            run_ffmpeg(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    concat_txt,
                    "-c",
                    "copy",
                    visual_concat_mp4,
                ]
            )
        except RuntimeError:
            run_ffmpeg(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    concat_txt,
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset_val,
                    "-crf",
                    crf_val,
                    "-pix_fmt",
                    "yuv420p",
                    visual_concat_mp4,
                ]
            )

        set_status(f"{prefix}Schritt 3/3: Muxe Master-Audio & Fade-Out...", 0.95)

        master_chain = []
        if edit_offset > 0.01:
            master_chain.append(f"atrim=start={edit_offset:.3f},asetpts=PTS-STARTPTS")
        post_chain = []
        if enable_fade_out:
            post_chain.append(f"afade=t=out:st={max(0.0, effective_duration - 0.8):.3f}:d=0.8")
        if enable_auto_loudness:
            post_chain.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        post_chain.append("aresample=48000")

        inputs = ["-i", visual_concat_mp4, "-i", master_audio_path]
        clip_wav = None
        if clip_audio_buf is not None and float(np.max(np.abs(clip_audio_buf))) > 1e-4:
            clip_wav = os.path.join(temp_dir, "clip_audio.wav")
            from scipy.io import wavfile

            pcm = np.clip(clip_audio_buf, -1.0, 1.0)
            wavfile.write(clip_wav, 44100, (pcm * 32767.0).astype(np.int16))
            inputs += ["-i", clip_wav]

        if clip_wav:
            m = ",".join(master_chain) if master_chain else "anull"
            graph = (
                f"[1:a]{m}[m];[m][2:a]amix=inputs=2:duration=first:normalize=0,"
                + ",".join(post_chain)
                + "[aout]"
            )
        else:
            graph = "[1:a]" + ",".join(master_chain + post_chain) + "[aout]"

        final_tmp = os.path.join(temp_dir, "final_output.mp4")
        run_ffmpeg(
            [
                ffmpeg_exe,
                "-y",
                *inputs,
                "-filter_complex",
                graph,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "320k",
                "-t",
                f"{effective_duration:.3f}",
                "-movflags",
                "+faststart",
                final_tmp,
            ]
        )

        try:
            out_dir = os.path.dirname(os.path.abspath(out_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            shutil.move(final_tmp, out_path)
        except PermissionError:
            raise RuntimeError(
                f"Die Zieldatei ist gesperrt (vermutlich noch im Player geoeffnet):\n{out_path}"
            )

        success = True
        set_eta("")
        elapsed_total = time.time() - render_t0
        stats_note = f"{fast_count} FFmpeg-Fast / {fx_count} FX, {max_workers} Worker"
        if on_render_done:
            on_render_done(out_path, elapsed_total, proxy, batch_label, stats_note)

    except InterruptedError:
        set_status("Rendern abgebrochen. Keine Datei erstellt.", 0.0)
    except Exception as e:
        traceback.print_exc()
        msg = str(e) or e.__class__.__name__
        set_status(f"Fehler: {msg.splitlines()[0][:140]}", 0.0)
        if on_error:
            on_error(msg)
    finally:
        if cleanup_temp_dir:
            cleanup_temp_dir(temp_dir)
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
        set_eta("")
    return success


def _fit_numpy_frame(frame_rgb, tw, th, scale_mode="fill"):
    """Skaliert/cropped ein einzelnes RGB-NumPy-Frame exakt auf (tw, th)."""
    ch, cw = frame_rgb.shape[:2]
    if cw <= 0 or ch <= 0:
        return np.zeros((th, tw, 3), dtype=np.uint8)
    if scale_mode == "fit":
        scale = min(tw / float(cw), th / float(ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        x0 = max(0, (tw - nw) // 2)
        y0 = max(0, (th - nh) // 2)
        canvas[y0: y0 + nh, x0: x0 + nw] = resized[: th - y0, : tw - x0]
        return canvas
    scale = max(tw / float(cw), th / float(ch))
    nw = max(tw, int(round(cw * scale)))
    nh = max(th, int(round(ch * scale)))
    resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized[y0: y0 + th, x0: x0 + tw].copy()


def _sample_clip_frames(path, n_frames, preview_fps, tw, th, scale_mode="fill"):
    """Liest schnell n_frames RGB-Frames aus einem Video oder Bild fuer die 3s-Sofort-Vorschau."""
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        with PIL.Image.open(path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        fitted = _fit_numpy_frame(rgb, tw, th, scale_mode=scale_mode)
        return [fitted.copy() for _ in range(n_frames)]

    frames = []
    cap = cv2.VideoCapture(path)
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if src_fps <= 1.0:
            src_fps = 30.0
        # Bei laengeren Clips nicht am schwarzen Anfang starten
        start_frame = int(min(max(0, total // 5), max(0, total - int(n_frames * src_fps / preview_fps) - 2)))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        step = max(1.0, src_fps / float(preview_fps))
        acc = 0.0
        cur_idx = 0
        last_good = None
        while len(frames) < n_frames:
            ok, bgr = cap.read()
            if not ok:
                if total > 0 and last_good is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok2, bgr = cap.read()
                    if not ok2:
                        break
                else:
                    break
            if cur_idx >= int(acc):
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                last_good = _fit_numpy_frame(rgb, tw, th, scale_mode=scale_mode)
                frames.append(last_good)
                acc += step
            cur_idx += 1
    finally:
        cap.release()

    if not frames:
        blank = np.zeros((th, tw, 3), dtype=np.uint8)
        return [blank for _ in range(n_frames)]
    while len(frames) < n_frames:
        frames.append(frames[-1].copy())
    return frames[:n_frames]


def render_effect_preview_frames(
    render_settings,
    drop_abs_time=None,
    audio_start=0.0,
    audio_end=0.0,
    preview_dur=3.0,
    preview_fps=24,
    max_dim=480,
):
    """
    Erzeugt eine sofortige 3-Sekunden-Effekt-Vorschau (RGB-Frames im RAM)
    rund um den Drop-Punkt mit exakt derselben Effekt-Engine wie beim Rendern.

    Rueckgabe: dict mit frames, fps, tw, th, cut_times, drop_t, audio_window, plan_summary.
    """
    video_paths = list(render_settings.get("video_paths") or [])
    if not video_paths:
        raise ValueError("Keine Medien geladen.")

    orientation = render_settings.get("orientation", "portrait")
    scale_mode = render_settings.get("scale_mode", "fill")
    if orientation == "landscape":
        tw, th = max_dim, int(round(max_dim * 9 / 16))
    elif orientation == "portrait":
        tw, th = int(round(max_dim * 9 / 16)), max_dim
    else:
        w0, h0, _ = probe_media_info(video_paths[0])
        if w0 > 0 and h0 > 0:
            sc = min(max_dim / float(max(w0, h0)), 1.0)
            tw = max(64, int(round(w0 * sc)))
            th = max(64, int(round(h0 * sc)))
        else:
            tw, th = 270, 480
    tw = max(2, tw - (tw % 2))
    th = max(2, th - (th % 2))

    fx_cfg = resolve_effect_config(render_settings)
    intensity = float(render_settings.get("fx_intensity", 1.0))
    allow_vignette = bool(render_settings.get("allow_vignette", True)) and bool(fx_cfg.get("vignette", True))
    apply_lut = bool(render_settings.get("apply_cinematic_lut", True))
    grain_amount = float(fx_cfg.get("grain", 0.0))

    vignette_mask = _build_vignette_mask(tw, th) if allow_vignette else None
    grain_field = build_grain_field(th, tw, grain_amount, 4242)

    # 3 Sekunden Fenster: 1.0s Pre-Drop-Cut, Drop bei 1.0s, danach 3 schnelle Beat-Cuts
    preview_dur = max(1.5, min(4.0, float(preview_dur)))
    drop_t = 1.0 if preview_dur >= 2.0 else preview_dur * 0.4
    cut_times = [0.0, drop_t]
    t_cur = drop_t + 0.5
    while t_cur < preview_dur - 0.2:
        cut_times.append(round(t_cur, 3))
        t_cur += 0.5
    cut_times.append(preview_dur)

    # Audio-Fenster (falls Audio vorhanden) um den Drop zentrieren
    audio_window = None
    audio_path = render_settings.get("audio_path")
    if audio_path and os.path.exists(audio_path):
        rng_start = float(audio_start or 0.0)
        rng_end = float(audio_end or 0.0)
        if drop_abs_time is not None and drop_abs_time > 0.1:
            a0 = max(0.0, float(drop_abs_time) - drop_t)
        else:
            a0 = rng_start
        if rng_end > rng_start + preview_dur:
            a0 = max(rng_start, min(rng_end - preview_dur, a0))
        audio_window = (a0, a0 + preview_dur)

    rng = random.Random(1337)
    frames = []
    plan_summary = []

    has_overlay = bool(
        render_settings.get("enable_overlay")
        and render_settings.get("overlay_img_path")
        and os.path.exists(render_settings.get("overlay_img_path"))
    )
    prepared_token = None
    center_pos = (0, 0)
    corners = [(0, 0)] * 4
    if has_overlay:
        prepared_token, center_pos, corners = prepare_spinning_token(
            render_settings["overlay_img_path"],
            tw,
            th,
            render_settings.get("overlay_size_str", "Mittel (30% - Standard)"),
            bool(render_settings.get("overlay_circular", True)),
            float(render_settings.get("overlay_opacity_val", 1.0)),
        )
    overlay_corner_mode = render_settings.get("overlay_corner_mode", "In der Mitte (Zentriert)")
    overlay_speed_val = float(render_settings.get("overlay_speed_val", 1.2))
    overlay_start_type = render_settings.get("overlay_start_type", "drop")
    ov_start = 0.0 if overlay_start_type == "start" else drop_t

    frame_counter = 0
    for seg_i in range(len(cut_times) - 1):
        t0_seg = cut_times[seg_i]
        t1_seg = cut_times[seg_i + 1]
        seg_dur = max(0.1, t1_seg - t0_seg)
        n_seg_frames = max(1, int(round(seg_dur * preview_fps)))
        is_drop = abs(t0_seg - drop_t) < 0.05
        kick = 0.95 if is_drop else (0.78 if seg_i % 2 == 0 else 0.55)

        plan = build_effect_plan(seg_i, len(cut_times) - 1, t0_seg, kick, is_drop, fx_cfg, intensity, rng)
        plan_summary.append(
            {
                "cut_idx": seg_i,
                "start": t0_seg,
                "is_drop": is_drop,
                "transform": plan["transform"],
                "flash": round(plan["flash"], 2),
                "shake": round(plan["shake"], 1),
                "zoom_blur": round(plan["zoom_blur"], 2),
            }
        )

        clip_path = video_paths[seg_i % len(video_paths)]
        raw_frames = _sample_clip_frames(clip_path, n_seg_frames, preview_fps, tw, th, scale_mode=scale_mode)

        freeze_frames = 2 if (is_drop and fx_cfg.get("freeze_on_drop")) else 0
        for fi in range(n_seg_frames):
            t_local = fi / float(preview_fps)
            global_t = t0_seg + t_local
            base_f = raw_frames[0] if fi < freeze_frames else raw_frames[fi]
            out_f = apply_frame_effects(
                base_f.copy(),
                t_local,
                plan,
                tw,
                th,
                allow_vignette=allow_vignette,
                vignette_mask=vignette_mask,
                apply_cinematic_lut=apply_lut,
                grain_field=grain_field,
                frame_index=frame_counter,
            )

            if prepared_token is not None and global_t >= ov_start:
                rel_t = global_t - ov_start
                if "In der Mitte" in overlay_corner_mode:
                    cx, cy = center_pos
                elif "Wechselt zum Takt" in overlay_corner_mode:
                    cx, cy = corners[seg_i % 4]
                elif "Oben Links" in overlay_corner_mode:
                    cx, cy = corners[0]
                elif "Oben Rechts" in overlay_corner_mode:
                    cx, cy = corners[1]
                elif "Unten Rechts" in overlay_corner_mode:
                    cx, cy = corners[2]
                else:
                    cx, cy = corners[3]
                angle = (rel_t * 360.0 * overlay_speed_val) % 360.0
                rotated = prepared_token.rotate(-angle, resample=PIL.Image.BILINEAR)
                bg_pil = PIL.Image.fromarray(out_f)
                bg_pil.paste(rotated, (cx, cy), rotated)
                out_f = np.array(bg_pil)

            frames.append(out_f)
            frame_counter += 1

    return {
        "frames": frames,
        "fps": preview_fps,
        "tw": tw,
        "th": th,
        "cut_times": cut_times,
        "drop_t": drop_t,
        "audio_window": audio_window,
        "plan_summary": plan_summary,
    }
