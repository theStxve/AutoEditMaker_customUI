"""Timeline & Marker export for DaVinci Resolve, Adobe Premiere Pro, Audacity, and Reaper."""

import csv
import os
import urllib.parse
import xml.etree.ElementTree as ET
from xml.dom import minidom


def seconds_to_smpte(seconds, fps=60, start_hour=1):
    """Konvertiert Sekunden in Non-Drop-Frame SMPTE-Timecode (HH:MM:SS:FF)."""
    fps = max(1, int(round(fps)))
    total_frames = max(0, int(round(float(seconds) * fps)))
    ff = total_frames % fps
    total_secs = total_frames // fps
    ss = total_secs % 60
    total_mins = total_secs // 60
    mm = total_mins % 60
    hh = start_hour + (total_mins // 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def build_timeline_events(
    cut_times,
    total_duration,
    clip_paths=None,
    drop_time=None,
    beat_times=None,
    is_manual=False,
):
    """
    Erzeugt strukturierte Cut-Events und Marker fuer EDL/XML/DAW-Export.

    cut_times: Liste relativer Schnittpunkte [0.0, t1, t2, ..., total_duration].
    """
    dur = max(0.05, float(total_duration))
    cleaned = [0.0]
    for t in sorted(float(c) for c in (cut_times or [])):
        if 0.02 < t < dur - 0.02 and (t - cleaned[-1]) >= 0.02:
            cleaned.append(t)
    cleaned.append(dur)

    clips = list(clip_paths or [])
    events = []
    for idx in range(len(cleaned) - 1):
        rec_in = cleaned[idx]
        rec_out = cleaned[idx + 1]
        seg_dur = max(0.01, rec_out - rec_in)
        clip_path = clips[idx % len(clips)] if clips else ""
        clip_name = os.path.basename(clip_path) if clip_path else f"Clip_{idx + 1:03d}"
        is_drop = drop_time is not None and drop_time > 0.05 and abs(rec_in - float(drop_time)) < 0.25
        events.append(
            {
                "index": idx + 1,
                "rec_in": rec_in,
                "rec_out": rec_out,
                "duration": seg_dur,
                "src_in": 0.0,
                "src_out": seg_dur,
                "clip_path": clip_path,
                "clip_name": clip_name,
                "is_drop": is_drop,
                "kind": "MANUAL_CUT" if is_manual else "BEAT_CUT",
            }
        )

    markers = []
    if drop_time is not None and 0.0 < float(drop_time) < dur:
        markers.append(
            {
                "time": float(drop_time),
                "label": "BEAT DROP",
                "kind": "drop",
                "color_resolve": "ResolveColorRed",
                "color_hex": "FF0000",
            }
        )

    for idx, t in enumerate(cleaned[1:-1], start=1):
        if drop_time is not None and abs(t - float(drop_time)) < 0.08:
            continue
        markers.append(
            {
                "time": float(t),
                "label": f"{'MANUAL CUT' if is_manual else 'CUT'} {idx:02d}",
                "kind": "manual_cut" if is_manual else "cut",
                "color_resolve": "ResolveColorGreen" if is_manual else "ResolveColorBlue",
                "color_hex": "22C55E" if is_manual else "38BDF8",
            }
        )

    if beat_times:
        for idx, b in enumerate(sorted(float(x) for x in beat_times), start=1):
            if not (0.0 < b < dur):
                continue
            if any(abs(m["time"] - b) < 0.06 for m in markers):
                continue
            markers.append(
                {
                    "time": b,
                    "label": f"BEAT {idx:03d}",
                    "kind": "beat",
                    "color_resolve": "ResolveColorCyan",
                    "color_hex": "06B6D4",
                }
            )

    markers.sort(key=lambda m: m["time"])
    return events, markers


def export_cmx3600_edl(
    out_path,
    title,
    cut_times,
    total_duration,
    fps=60,
    clip_paths=None,
    drop_time=None,
    beat_times=None,
    is_manual=False,
):
    """Exportiert eine CMX 3600 EDL-Datei fuer DaVinci Resolve & Premiere Pro."""
    fps = max(1, int(round(fps)))
    events, markers = build_timeline_events(
        cut_times,
        total_duration,
        clip_paths=clip_paths,
        drop_time=drop_time,
        beat_times=beat_times,
        is_manual=is_manual,
    )
    safe_title = "".join(ch if ch.isalnum() or ch in ("_", "-", " ") else "_" for ch in (title or "AutoEdit"))[:64]

    lines = [
        f"TITLE: {safe_title}",
        "FCM: NON-DROP FRAME",
        "",
    ]

    for ev in events:
        src_in = seconds_to_smpte(ev["src_in"], fps=fps, start_hour=0)
        src_out = seconds_to_smpte(ev["src_out"], fps=fps, start_hour=0)
        rec_in = seconds_to_smpte(ev["rec_in"], fps=fps, start_hour=1)
        rec_out = seconds_to_smpte(ev["rec_out"], fps=fps, start_hour=1)
        lines.append(f"{ev['index']:03d}  AX       V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {ev['clip_name']}")
        if ev["is_drop"]:
            lines.append(f"|C:ResolveColorRed |M:BEAT DROP |D:1")
        elif is_manual:
            lines.append(f"|C:ResolveColorGreen |M:MANUAL CUT {ev['index']:02d} |D:1")
        else:
            lines.append(f"|C:ResolveColorBlue |M:CUT {ev['index']:02d} |D:1")
        lines.append("")

    # Zusaetzliche Beat-/Drop-Marker als Timeline-Marker-Kommentare anhaengen
    if markers:
        lines.append("* AUTOEDIT MARKERS SUMMARY")
        for m in markers:
            tc = seconds_to_smpte(m["time"], fps=fps, start_hour=1)
            lines.append(f"* {tc} |C:{m['color_resolve']} |M:{m['label']} |D:1")

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return {"events": len(events), "markers": len(markers), "format": "edl"}


def _path_to_file_url(path):
    if not path:
        return ""
    abs_p = os.path.abspath(path).replace("\\", "/")
    if not abs_p.startswith("/"):
        abs_p = "/" + abs_p
    return "file://localhost" + urllib.parse.quote(abs_p, safe="/:")


def export_premiere_xml(
    out_path,
    title,
    cut_times,
    total_duration,
    fps=60,
    width=1080,
    height=1920,
    clip_paths=None,
    audio_path=None,
    audio_start=0.0,
    drop_time=None,
    beat_times=None,
    is_manual=False,
):
    """Exportiert eine Final Cut Pro / Premiere Pro / DaVinci Resolve XMEML v5 XML-Timeline."""
    fps = max(1, int(round(fps)))
    events, markers = build_timeline_events(
        cut_times,
        total_duration,
        clip_paths=clip_paths,
        drop_time=drop_time,
        beat_times=beat_times,
        is_manual=is_manual,
    )
    total_frames = max(1, int(round(float(total_duration) * fps)))

    xmeml = ET.Element("xmeml", version="5")
    seq = ET.SubElement(xmeml, "sequence", id="sequence-1")
    ET.SubElement(seq, "name").text = title or "AutoEdit Timeline"
    ET.SubElement(seq, "duration").text = str(total_frames)

    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(fps)
    ET.SubElement(rate, "ntsc").text = "FALSE"

    tc = ET.SubElement(seq, "timecode")
    tc_rate = ET.SubElement(tc, "rate")
    ET.SubElement(tc_rate, "timebase").text = str(fps)
    ET.SubElement(tc_rate, "ntsc").text = "FALSE"
    ET.SubElement(tc, "string").text = "01:00:00:00"
    ET.SubElement(tc, "frame").text = str(3600 * fps)
    ET.SubElement(tc, "displayformat").text = "NDF"

    # Sequence-level markers (Beats, Drops, Manual Cuts)
    for m in markers:
        mk = ET.SubElement(seq, "marker")
        frame_pos = max(0, int(round(m["time"] * fps)))
        ET.SubElement(mk, "name").text = m["label"]
        ET.SubElement(mk, "comment").text = f"{m['kind']} @ {m['time']:.3f}s"
        ET.SubElement(mk, "in").text = str(frame_pos)
        ET.SubElement(mk, "out").text = "-1"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    fmt = ET.SubElement(video, "format")
    sc = ET.SubElement(fmt, "samplecharacteristics")
    ET.SubElement(sc, "width").text = str(int(width))
    ET.SubElement(sc, "height").text = str(int(height))

    v_track = ET.SubElement(video, "track")
    file_ids = {}

    for ev in events:
        start_f = int(round(ev["rec_in"] * fps))
        end_f = max(start_f + 1, int(round(ev["rec_out"] * fps)))
        dur_f = end_f - start_f

        ci = ET.SubElement(v_track, "clipitem", id=f"clipitem-{ev['index']}")
        ET.SubElement(ci, "name").text = ev["clip_name"]
        ET.SubElement(ci, "duration").text = str(dur_f)
        ci_rate = ET.SubElement(ci, "rate")
        ET.SubElement(ci_rate, "timebase").text = str(fps)
        ET.SubElement(ci_rate, "ntsc").text = "FALSE"
        ET.SubElement(ci, "start").text = str(start_f)
        ET.SubElement(ci, "end").text = str(end_f)
        ET.SubElement(ci, "in").text = "0"
        ET.SubElement(ci, "out").text = str(dur_f)

        path_key = ev["clip_path"] or ev["clip_name"]
        if path_key not in file_ids:
            fid = f"file-{len(file_ids) + 1}"
            file_ids[path_key] = fid
            fe = ET.SubElement(ci, "file", id=fid)
            ET.SubElement(fe, "name").text = ev["clip_name"]
            if ev["clip_path"]:
                ET.SubElement(fe, "pathurl").text = _path_to_file_url(ev["clip_path"])
            f_rate = ET.SubElement(fe, "rate")
            ET.SubElement(f_rate, "timebase").text = str(fps)
            ET.SubElement(f_rate, "ntsc").text = "FALSE"
        else:
            ET.SubElement(ci, "file", id=file_ids[path_key])

    if audio_path:
        audio = ET.SubElement(media, "audio")
        a_track = ET.SubElement(audio, "track")
        aci = ET.SubElement(a_track, "clipitem", id="audioitem-1")
        ET.SubElement(aci, "name").text = os.path.basename(audio_path)
        ET.SubElement(aci, "duration").text = str(total_frames)
        a_rate = ET.SubElement(aci, "rate")
        ET.SubElement(a_rate, "timebase").text = str(fps)
        ET.SubElement(a_rate, "ntsc").text = "FALSE"
        ET.SubElement(aci, "start").text = "0"
        ET.SubElement(aci, "end").text = str(total_frames)
        in_f = max(0, int(round(float(audio_start) * fps)))
        ET.SubElement(aci, "in").text = str(in_f)
        ET.SubElement(aci, "out").text = str(in_f + total_frames)
        afe = ET.SubElement(aci, "file", id="file-audio-1")
        ET.SubElement(afe, "name").text = os.path.basename(audio_path)
        ET.SubElement(afe, "pathurl").text = _path_to_file_url(audio_path)

    raw_xml = ET.tostring(xmeml, encoding="utf-8")
    pretty = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(pretty)
    return {"events": len(events), "markers": len(markers), "format": "xml"}


def export_audacity_labels(
    out_path,
    cut_times,
    total_duration,
    drop_time=None,
    beat_times=None,
    time_offset=0.0,
    is_manual=False,
):
    """Exportiert Audacity-Label-Datei (.txt: start_sec<TAB>end_sec<TAB>label)."""
    events, markers = build_timeline_events(
        cut_times,
        total_duration,
        drop_time=drop_time,
        beat_times=beat_times,
        is_manual=is_manual,
    )
    offset = float(time_offset or 0.0)
    lines = []
    for m in markers:
        t = offset + m["time"]
        lines.append(f"{t:.6f}\t{t:.6f}\t{m['label']}")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return {"events": len(events), "markers": len(markers), "format": "audacity"}


def export_reaper_markers(
    out_path,
    cut_times,
    total_duration,
    drop_time=None,
    beat_times=None,
    time_offset=0.0,
    is_manual=False,
):
    """Exportiert Reaper Region/Marker-CSV (.csv)."""
    events, markers = build_timeline_events(
        cut_times,
        total_duration,
        drop_time=drop_time,
        beat_times=beat_times,
        is_manual=is_manual,
    )
    offset = float(time_offset or 0.0)

    def _fmt_reaper_time(sec):
        sec = max(0.0, float(sec))
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f"{mins}:{rem:06.3f}"

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["#", "Name", "Start", "End", "Length", "Color"])
        for idx, m in enumerate(markers, start=1):
            t_str = _fmt_reaper_time(offset + m["time"])
            writer.writerow([f"M{idx}", m["label"], t_str, "", "", m["color_hex"]])
    return {"events": len(events), "markers": len(markers), "format": "reaper"}


def export_timeline(
    out_path,
    title,
    cut_times,
    total_duration,
    fps=60,
    width=1080,
    height=1920,
    clip_paths=None,
    audio_path=None,
    audio_start=0.0,
    drop_time=None,
    beat_times=None,
    is_manual=False,
):
    """Waehlt das Exportformat anhand der Dateiendung (.edl, .xml, .txt, .csv)."""
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".xml":
        return export_premiere_xml(
            out_path,
            title=title,
            cut_times=cut_times,
            total_duration=total_duration,
            fps=fps,
            width=width,
            height=height,
            clip_paths=clip_paths,
            audio_path=audio_path,
            audio_start=audio_start,
            drop_time=drop_time,
            beat_times=beat_times,
            is_manual=is_manual,
        )
    if ext == ".txt":
        return export_audacity_labels(
            out_path,
            cut_times=cut_times,
            total_duration=total_duration,
            drop_time=drop_time,
            beat_times=beat_times,
            time_offset=audio_start,
            is_manual=is_manual,
        )
    if ext == ".csv":
        return export_reaper_markers(
            out_path,
            cut_times=cut_times,
            total_duration=total_duration,
            drop_time=drop_time,
            beat_times=beat_times,
            time_offset=audio_start,
            is_manual=is_manual,
        )
    return export_cmx3600_edl(
        out_path,
        title=title,
        cut_times=cut_times,
        total_duration=total_duration,
        fps=fps,
        clip_paths=clip_paths,
        drop_time=drop_time,
        beat_times=beat_times,
        is_manual=is_manual,
    )
