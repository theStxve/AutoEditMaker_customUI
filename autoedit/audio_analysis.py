"""Audio analysis, beat/drop detection, transient snapping, pre-roll offset, and frame quantization."""

import librosa
import numpy as np
import pygame

from autoedit.config import get_mixer_sample_rate


def snap_candidate_to_transient(t_cand, spec_p, rms_p, frames_t, radius_frames=6):
    """Zieht einen Kandidaten auf den staerksten Attack im Fenster."""
    try:
        idx = int(np.searchsorted(frames_t, t_cand))
        lo = max(0, idx - radius_frames)
        hi = min(len(frames_t), idx + radius_frames + 1)
        if hi <= lo:
            return float(t_cand)
        strength = 0.6 * spec_p[lo:hi] + 0.4 * rms_p[lo:hi]
        return float(frames_t[lo + int(np.argmax(strength))])
    except Exception:
        return float(t_cand)


def ai_find_drop_candidates(y, sr, total_dur, max_candidates=8, min_gap=1.5):
    """
    KI-Drop-Kandidaten-Analyse fuer einen ausgewaehlten Audio-Bereich.

    Kandidaten-Punkte kommen aus zwei Quellen:
      1. Agglomerative Segmentierung (Chroma-CQT + MFCC) -> musikalische Abschnitte
      2. Steile Energiespruenge im gleitenden Mehrband-Profil

    Rueckgabe: Liste von Dicts (bestes zuerst) mit time, score, jump,
    before, after, is_best, intro_promoted, confidence.
    """
    if total_dur < 3.5:
        return []

    try:
        hop = 1024
        n_fft = 2048

        spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        band_sub = spec[(freqs >= 30) & (freqs < 160)].mean(axis=0)
        band_air = spec[(freqs >= 4000) & (freqs < 11000)].mean(axis=0)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]

        n_frames = len(rms)
        frames_t = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

        smooth_k = max(1, int(sr / hop * 0.8) | 1)

        def _band(arr):
            sm = np.convolve(arr, np.ones(smooth_k) / smooth_k, mode="same")
            return sm / (float(np.percentile(sm, 95)) + 1e-9)

        p_rms, p_sub, p_air = _band(rms), _band(band_sub), _band(band_air)

        raw_candidates = set()
        try:
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
            n_clusters = max(3, min(8, int(total_dur // 7)))
            bounds = librosa.segment.agglomerative(np.vstack([chroma, mfcc]), n_clusters)
            raw_candidates.update(
                round(float(b), 2)
                for b in librosa.frames_to_time(bounds, sr=sr, hop_length=hop)
            )
        except Exception:
            pass

        for i in range(4, n_frames - 8):
            a_r = float(np.mean(p_rms[i - 4:i + 5]))
            b_r = float(np.mean(p_rms[i:i + 9]))
            a_s = float(np.mean(p_sub[i - 4:i + 5]))
            b_s = float(np.mean(p_sub[i:i + 9]))
            if b_r > a_r * 1.15 and b_s > a_s * 1.05:
                raw_candidates.add(round(float(frames_t[i]), 2))

        raw_candidates = sorted(c for c in raw_candidates if 1.2 < c < total_dur * 0.90)
        if not raw_candidates:
            return []

        win = max(6, int(sr / hop * 1.2))

        def _window_mean(arr, i0, i1):
            i0, i1 = max(0, i0), min(n_frames, i1)
            return float(np.mean(arr[i0:i1])) if i1 > i0 else 0.0

        def _measure(t_cand):
            i = int(np.searchsorted(frames_t, t_cand))
            pre_r, post_r = _window_mean(p_rms, i - win, i), _window_mean(p_rms, i, i + win)
            pre_s, post_s = _window_mean(p_sub, i - win, i), _window_mean(p_sub, i, i + win)
            pre_a, post_a = _window_mean(p_air, i - win, i), _window_mean(p_air, i, i + win)
            jump = (
                max(0.0, post_r - pre_r)
                + 1.2 * max(0.0, post_s - pre_s)
                + 0.5 * max(0.0, post_a - pre_a)
            )
            after = post_r + 0.45 * post_s + 0.15 * post_a
            before = pre_r + 0.45 * pre_s + 0.15 * pre_a
            return jump, after, before

        scored = []
        for c in raw_candidates:
            jump, after, before = _measure(c)
            if jump < 0.30:
                continue
            if after <= before * 1.03 or after < 0.35:
                continue
            scored.append(
                {
                    "time": c,
                    "jump": jump,
                    "after": after,
                    "before": before,
                    "level": after - 0.35 * before,
                }
            )

        if not scored:
            return []

        scored.sort(key=lambda d: d["time"])

        def _merge(items, gap, key):
            out = []
            for item in sorted(items, key=lambda d: d["time"]):
                if out and (item["time"] - out[-1]["time"]) < gap:
                    if key(item) > key(out[-1]):
                        out[-1] = item
                    continue
                out.append(item)
            return out

        strict = [
            d
            for d in scored
            if d["jump"] >= 0.50 and d["after"] > d["before"] * 1.05 and d["after"] >= 0.45
        ]
        strict_merged = _merge(strict, min_gap, lambda d: d["level"])
        extended = _merge(scored, 1.2, lambda d: d["jump"])

        pool = list(strict_merged)
        for item in extended:
            if any(abs(item["time"] - existing["time"]) < 1.0 for existing in pool):
                continue
            pool.append(item)
        pool.sort(key=lambda d: d["time"])

        if not pool:
            return []

        intro_promoted = False
        best_item = None
        if strict:
            first_strict = strict[0]
            fi = int(np.searchsorted(frames_t, first_strict["time"]))
            if _window_mean(p_rms, max(0, fi - 2 * win), max(1, fi)) < 0.35:
                intro_promoted = True
                best_item = next(
                    (d for d in pool if abs(d["time"] - first_strict["time"]) < 0.4),
                    first_strict,
                )
                if best_item not in pool:
                    pool.append(best_item)

        for item in pool:
            item["raw_time"] = item["time"]
            item["time"] = snap_candidate_to_transient(item["time"], p_sub, p_rms, frames_t)

        pool.sort(key=lambda d: d["time"])

        if best_item is None:
            best_idx = int(np.argmax([d["level"] for d in pool]))
        else:
            best_idx = next((i for i, d in enumerate(pool) if d is best_item), 0)

        best = pool[best_idx]
        rest = [d for i, d in enumerate(pool) if i != best_idx]
        rest.sort(key=lambda d: -d["level"])
        ranked = [best] + rest

        top_level = ranked[0]["level"] or 1.0
        for idx, item in enumerate(ranked):
            item["is_best"] = idx == 0
            item["intro_promoted"] = bool(intro_promoted and idx == 0)
            item["confidence"] = float(max(0.0, min(1.0, item["level"] / top_level)))

        return ranked[:max_candidates]
    except Exception as e:
        print(f"[AI Drop Candidate Error] {e}")
        return []


def ai_detect_beat_drop(y, sr, total_dur):
    """KI-basierte Struktur-Analyse & Beat-Drop Erkennung."""
    found = ai_find_drop_candidates(y, sr, total_dur, max_candidates=1)
    return float(found[0]["time"]) if found else 0.0


def compute_waveform_envelope(audio_path, offset=0.0, duration=None, sr=22050, block_s=0.02):
    """Absolut-Peak-Huelle fuer die Wellenform (ohne Beat-/Drop-Analyse)."""
    y, _ = librosa.load(audio_path, sr=sr, offset=offset, duration=duration, mono=True)
    if len(y) < sr // 4:
        return None, block_s
    block = max(64, int(sr * block_s))
    n_blocks = len(y) // block
    if n_blocks < 2:
        return None, block_s
    env = np.abs(y[: n_blocks * block].reshape(n_blocks, block)).max(axis=1)
    return env, block / float(sr)


def snap_beats_to_transients(beat_times, onset_env, sr, hop=512, max_shift=0.06):
    """
    Jitter-Korrektur: Verschiebt jeden Beat auf den staerksten Transient
    in einem Fenster von +-max_shift Sekunden.
    """
    if onset_env is None or len(onset_env) == 0 or len(beat_times) == 0:
        return [float(b) for b in beat_times]

    hop_sec = hop / float(sr)
    radius = max(1, int(round(max_shift / hop_sec)))
    n_env = len(onset_env)
    snapped = []

    for b in beat_times:
        b = float(b)
        center = int(round(b / hop_sec))
        lo = max(0, center - radius)
        hi = min(n_env, center + radius + 1)
        if hi <= lo:
            snapped.append(b)
            continue
        peak_idx = lo + int(np.argmax(onset_env[lo:hi]))
        peak_t = peak_idx * hop_sec
        if abs(peak_t - b) <= max_shift:
            snapped.append(peak_t)
        else:
            snapped.append(b)

    snapped.sort()
    return snapped


def ai_find_best_moment(audio_path, target_len, sr=22050, max_scan=900.0):
    """
    Best-Moment-Finder: Sucht die energiereichste Passage des Songs und
    bevorzugt Fenster, in denen der Beat-Drop in den ersten Sekunden liegt.
    Liefert (start, end, drop) oder None.
    """
    try:
        dur_total = float(librosa.get_duration(path=audio_path))
        if dur_total < 3.0:
            return None

        offset = max(0.0, dur_total - max_scan)
        y, _ = librosa.load(audio_path, sr=sr, offset=offset, duration=max_scan)
        if len(y) < sr:
            return None
        scan_dur = len(y) / float(sr)

        hop = 1024
        n_fft = 2048
        spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        sub = spec[(freqs >= 30) & (freqs < 160)].mean(axis=0)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]

        ft = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)

        def _smooth(a, sec=1.0):
            k = max(1, int(sr / hop * sec) | 1)
            return np.convolve(a, np.ones(k) / k, mode="same")

        e = 0.65 * (_smooth(rms) / (np.percentile(rms, 95) + 1e-9)) + 0.35 * (
            _smooth(sub) / (np.percentile(sub, 95) + 1e-9)
        )

        drop_rel = ai_detect_beat_drop(y, sr, scan_dur)
        if drop_rel <= 0.05:
            drop_rel = None

        step = 0.5
        win_frames = max(2, int(target_len / (hop / float(sr))))
        best = None
        for start_i in range(0, max(1, len(e) - win_frames), int(step / (hop / float(sr)))):
            seg = e[start_i: start_i + win_frames]
            if len(seg) < win_frames * 0.5:
                break
            t_rel = float(ft[start_i])
            score = 1.40 * float(np.mean(seg))
            score += 0.50 * float(np.percentile(seg, 85))
            head = e[start_i: start_i + int(3.0 / (hop / float(sr)))]
            if len(head):
                score += 0.45 * float(np.max(head))
            if drop_rel is not None:
                if t_rel <= drop_rel < (t_rel + target_len):
                    offset_in = drop_rel - t_rel
                    score += 1.10 - (min(offset_in, 12.0) / 12.0) * 0.55
            if best is None or score > best[0]:
                best = (score, t_rel)

        if best is None:
            return None

        start_rel = max(0.0, min(scan_dur - target_len, best[1]))
        start_abs = start_rel + offset
        end_abs = min(dur_total, start_abs + target_len)
        drop_abs = (drop_rel + offset) if drop_rel is not None else 0.0
        return (float(start_abs), float(end_abs), float(drop_abs))
    except Exception as e:
        print(f"[Best Moment Error] {e}")
        return None


def compute_audio_overview(audio_path, sr=22050, max_dur=1200.0):
    """Liefert (env, hop_sec, beat_times, drop_time) fuer die Wellenform-Ansicht."""
    y, _ = librosa.load(audio_path, sr=sr, duration=max_dur, mono=True)
    if len(y) < sr // 2:
        return None, 0.0, [], 0.0

    hop = 512
    block = max(256, int(sr * 0.02))
    n_blocks = len(y) // block
    if n_blocks < 4:
        return None, 0.0, [], 0.0
    env = np.abs(y[: n_blocks * block].reshape(n_blocks, block)).max(axis=1)

    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        _tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
        beat_times = list(librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop))
    except Exception:
        beat_times = []

    try:
        drop_time = ai_detect_beat_drop(y, sr, len(y) / float(sr))
    except Exception:
        drop_time = 0.0

    return env, block / float(sr), beat_times, float(drop_time)


def parse_preroll_beats(preroll_choice):
    """Extrahiert die Anzahl Pre-Roll-Beats aus der Dropdown-Option."""
    text = str(preroll_choice or "")
    for n_beats in (32, 16, 8, 4, 2):
        if text.startswith(f"{n_beats} Beats"):
            return n_beats
    return 0


def compute_preroll_offset(beat_times, drop_timestamp, total_duration, preroll_choice, is_manual=False):
    """
    Berechnet den Drop-Pre-Roll-Offset und verschiebt Beat-Zeiten und Drop-Zeitpunkt.

    Rueckgabe: (edit_offset, shifted_beats, shifted_drop_timestamp)
    """
    beats = [float(b) for b in beat_times]
    drop_ts = float(drop_timestamp or 0.0)
    preroll_beats = parse_preroll_beats(preroll_choice)

    if is_manual or preroll_beats <= 0 or drop_ts <= 0.2:
        return 0.0, beats, drop_ts

    inner = [beats[k + 1] - beats[k] for k in range(len(beats) - 1)]
    inner = [d for d in inner if 0.15 < d < 2.0]
    beat_len = float(np.median(inner)) if inner else 0.5
    target = drop_ts - (preroll_beats * beat_len)

    if target <= 0.3:
        return 0.0, beats, drop_ts
    if target >= total_duration - 1.0:
        return 0.0, beats, drop_ts

    edit_offset = float(target)
    shifted_beats = [0.0] + [b - edit_offset for b in beats if b > edit_offset + 0.02]
    shifted_drop = drop_ts - edit_offset
    return edit_offset, shifted_beats, shifted_drop


def quantize_beats_to_frames(beat_times, effective_duration, fps):
    """
    Quantisiert Beat-Zeiten driftfrei auf exakte Frame-Indizes.

    Rueckgabe: (clean_frame_indices, frame_counts, durations)
    """
    fps = max(1, int(fps))
    raw_frame_indices = [int(round(float(t) * fps)) for t in beat_times]
    total_target_frames = max(1, int(round(float(effective_duration) * fps)))
    min_cut_frames = 5 if fps >= 60 else 3

    clean_frame_indices = [0]
    for fi in raw_frame_indices[1:-1]:
        if fi - clean_frame_indices[-1] >= min_cut_frames and total_target_frames - fi >= min_cut_frames:
            clean_frame_indices.append(fi)
    clean_frame_indices.append(total_target_frames)

    frame_counts = [
        clean_frame_indices[k + 1] - clean_frame_indices[k]
        for k in range(len(clean_frame_indices) - 1)
    ]
    durations = [fc / float(fps) for fc in frame_counts]
    return clean_frame_indices, frame_counts, durations


def build_metronome_click(sr=None):
    """Kurzer, perkussiver Klick fuer Latenz-Kalibrierung und Cut-Review."""
    sr = int(sr) if sr else get_mixer_sample_rate(44100)
    dur = 0.055
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    body = 0.55 * np.sin(2 * np.pi * 1650.0 * t) * np.exp(-t * 90.0)
    tick = 0.45 * np.sin(2 * np.pi * 5200.0 * t) * np.exp(-t * 260.0)
    mono = np.clip(body + tick, -1.0, 1.0)
    stereo = np.stack([mono, mono], axis=1)
    data = (stereo * 32767 * 0.85).astype(np.int16)
    try:
        return pygame.sndarray.make_sound(np.ascontiguousarray(data))
    except Exception as e:
        print(f"[Calibration] Klick-Sound konnte nicht erzeugt werden: {e}")
        return None


def analyze_cuts_for_range(
    audio_path,
    start_t,
    end_t,
    mode="auto",
    pace_choice="1x (Jeder Takt)",
    enable_snap=True,
    preroll_choice="Aus (Edit startet am Drop)",
    ai_audio_analysis=True,
    sr=22050,
):
    """
    Analysiert einen Musikbereich und liefert Schnittpunkte, rohe Beats, Drop und
    effektive Dauer (inkl. Pre-Roll) - z. B. fuer den EDL/XML/Marker-Export.
    """
    total_duration = max(0.5, float(end_t) - float(start_t))
    y, _ = librosa.load(audio_path, sr=sr, offset=float(start_t), duration=total_duration, mono=True)
    y_percussive = librosa.effects.percussive(y, margin=2.2)
    env_low = librosa.onset.onset_strength(y=y_percussive, sr=sr, fmax=280)
    env_high = librosa.onset.onset_strength(y=y_percussive, sr=sr, fmin=800, fmax=5500)
    onset_env = env_low * 1.0 + env_high * 0.65

    drop_ts = 0.0
    if ai_audio_analysis:
        try:
            drop_ts = float(ai_detect_beat_drop(y, sr, total_duration))
        except Exception:
            drop_ts = 0.0

    hop_len = 512
    raw_beats = []
    if mode == "onsets":
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=hop_len, backtrack=True, wait=6, delta=0.07
        )
        beat_times = [float(b) for b in librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_len)]
        raw_beats = list(beat_times)
        if enable_snap:
            beat_times = snap_beats_to_transients(beat_times, onset_env, sr, hop=hop_len, max_shift=0.06)
    else:
        _tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        beat_frames = librosa.onset.onset_backtrack(beat_frames, energy=onset_env)
        raw_beats = [float(b) for b in librosa.frames_to_time(beat_frames, sr=sr)]
        rms = librosa.feature.rms(y=y)[0]
        mean_rms = float(np.mean(rms)) if len(rms) > 0 else 0.01

        if drop_ts > 0.05 and raw_beats:
            nearest_idx = int(np.argmin(np.abs(np.array(raw_beats) - drop_ts)))
            drop_ts = float(raw_beats[nearest_idx])

        beat_times = list(raw_beats)
        if len(beat_times) > 1:
            merged = []
            idx = 0
            while idx < len(beat_times) - 1:
                t_cur, t_next = beat_times[idx], beat_times[idx + 1]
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
            beat_times = snap_beats_to_transients(beat_times, onset_env, sr, hop=hop_len, max_shift=0.06)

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

    if "2x Schnell" in str(pace_choice):
        fast_beats = []
        for k in range(len(beat_times) - 1):
            fast_beats.append(beat_times[k])
            mid = (beat_times[k] + beat_times[k + 1]) / 2.0
            if (mid - beat_times[k]) >= 0.15:
                fast_beats.append(mid)
        fast_beats.append(beat_times[-1])
        beat_times = fast_beats
    elif "0.5x Entspannt" in str(pace_choice):
        calm_beats = [beat_times[0]]
        for k in range(1, len(beat_times) - 1, 2):
            calm_beats.append(beat_times[k])
        calm_beats.append(beat_times[-1])
        beat_times = calm_beats

    sanitized = [beat_times[0]]
    for b in beat_times[1:]:
        if b - sanitized[-1] >= 0.15:
            sanitized.append(b)
    sanitized[-1] = total_duration

    edit_offset, shifted_cuts, shifted_drop = compute_preroll_offset(
        sanitized, drop_ts, total_duration, preroll_choice, is_manual=False
    )
    shifted_raw = [b - edit_offset for b in raw_beats if b > edit_offset + 0.02]
    return {
        "cut_times": shifted_cuts,
        "beat_times": shifted_raw,
        "drop_time": shifted_drop if shifted_drop > 0.05 else None,
        "edit_offset": edit_offset,
        "effective_duration": max(0.5, total_duration - edit_offset),
    }
