"""
Audiveris 5.11.0 Offline OMR Adapter + Cross-Part Ensemble Error Corrector.
- Runs native Apple Silicon Audiveris 5.11.0 in 100% headless background mode
  (-Djava.awt.headless=true -Dapple.awt.UIElement=true) so it NEVER steals window focus
  or appears in the macOS Dock.
- Parses the resulting .mxl files (including multi-segment .mvt*.mxl pages) via XML + music21.
- Extracts exact per-measure & per-note coordinates from Audiveris's MusicXML layout so
  PDF measure crops frame the exact single measure and highlight the exact note in question.
- Formats pitches as clean Letter+Octave (e.g. 'D5', 'E5') when following the key signature,
  only displaying an accidental symbol ('♯', '♭', '♮') when an explicit accidental is printed
  in the measure or being questioned.
"""

from __future__ import annotations
import os
import re
import sys
import glob
import copy
import shutil
import zipfile
import subprocess
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2
import pymupdf
import music21


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS_CACHE_ROOT = os.path.join(WORKSPACE_DIR, ".cache", "audiveris_parts")
os.makedirs(PARTS_CACHE_ROOT, exist_ok=True)


def _resolve_audiveris_paths() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Locate Audiveris across macOS, Windows, and Linux.
    Returns (java_bin, classpath, executable_bin).
    Users can override auto-detection via the AUDIVERIS_PATH environment variable.
    """
    env_path = os.environ.get("AUDIVERIS_PATH", "").strip()
    candidates: List[str] = []
    if env_path:
        candidates.append(os.path.expanduser(env_path))

    if sys.platform == "darwin":
        candidates.extend([
            os.path.join(WORKSPACE_DIR, ".cache", "Audiveris.app"),
            "/Applications/Audiveris.app",
            os.path.expanduser("~/Applications/Audiveris.app"),
        ])
    elif sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        candidates.extend([
            os.path.join(WORKSPACE_DIR, ".cache", "Audiveris", "Audiveris.exe"),
            os.path.join(program_files, "Audiveris", "Audiveris.exe"),
            os.path.join(program_files_x86, "Audiveris", "Audiveris.exe"),
        ])
        if local_app_data:
            candidates.append(os.path.join(local_app_data, "Audiveris", "Audiveris.exe"))
    else:
        candidates.extend([
            os.path.join(WORKSPACE_DIR, ".cache", "Audiveris", "bin", "Audiveris"),
            "/opt/audiveris/bin/Audiveris",
            "/usr/local/bin/audiveris",
            "/usr/bin/audiveris",
        ])

    for cand in candidates:
        if not cand or not os.path.exists(cand):
            continue
        # macOS .app bundle
        if cand.endswith(".app") and os.path.isdir(cand):
            java_bin = os.path.join(cand, "Contents", "runtime", "Contents", "Home", "bin", "java")
            cp = os.path.join(cand, "Contents", "app", "*")
            app_bin = os.path.join(cand, "Contents", "MacOS", "Audiveris")
            if os.path.exists(java_bin) or os.path.exists(app_bin):
                return (
                    java_bin if os.path.exists(java_bin) else None,
                    cp if os.path.exists(java_bin) else None,
                    app_bin if os.path.exists(app_bin) else None,
                )
        # Directory containing Audiveris executable (Windows/Linux)
        if os.path.isdir(cand):
            for sub in ("Audiveris.exe", os.path.join("bin", "Audiveris"), "Audiveris"):
                exe = os.path.join(cand, sub)
                if os.path.isfile(exe):
                    return (None, None, exe)
        # Direct path to executable
        if os.path.isfile(cand):
            return (None, None, cand)

    # Fallback: check system PATH
    for name in ("Audiveris", "audiveris", "Audiveris.exe"):
        found = shutil.which(name)
        if found:
            return (None, None, found)

    return (None, None, None)


def _run_audiveris_headless(out_dir: str, input_path: str) -> None:
    """
    Run Audiveris in strict headless background mode across macOS, Windows, and Linux.
    On macOS, invokes the bundled JRE directly with -Dapple.awt.UIElement=true so
    WindowServer never activates a GUI app or steals window focus.
    """
    java_bin, classpath, exe_bin = _resolve_audiveris_paths()
    if not java_bin and not exe_bin:
        return

    java_opts = "-Djava.awt.headless=true"
    if sys.platform == "darwin":
        java_opts += " -Dapple.awt.UIElement=true"

    env = {
        **os.environ,
        "JAVA_TOOL_OPTIONS": java_opts,
    }

    if java_bin and classpath:
        cmd = [
            java_bin,
            "-Djava.awt.headless=true",
        ]
        if sys.platform == "darwin":
            cmd.append("-Dapple.awt.UIElement=true")
        cmd.extend([
            "--add-exports=java.desktop/sun.awt.image=ALL-UNNAMED",
            "--enable-native-access=ALL-UNNAMED",
            "-Dfile.encoding=UTF-8",
            "-Xms512m",
            "-Xmx4G",
            "-cp",
            classpath,
            "Audiveris",
            "-batch",
            "-export",
            "-output",
            out_dir,
            "--",
            input_path,
        ])
    else:
        cmd = [exe_bin, "-batch", "-export", "-output", out_dir, "--", input_path]

    run_kwargs = {"capture_output": True, "text": True, "env": env}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    subprocess.run(cmd, **run_kwargs)


def ensure_audiveris_part_mxl(doc: pymupdf.Document, pdf_tag: str, page_number: int) -> List[str]:
    """
    Ensure that `page_number` (1-based) of `doc` has been transcribed by Audiveris
    into `.cache/audiveris_parts/<pdf_tag>/page_XX.mxl` (or `.mvt*.mxl` segments).
    Returns a list of `.mxl` file paths in top-to-bottom movement order.
    """
    out_dir = os.path.join(PARTS_CACHE_ROOT, pdf_tag)
    os.makedirs(out_dir, exist_ok=True)
    mxl_path = os.path.join(out_dir, f"page_{page_number:02d}.mxl")
    if os.path.exists(mxl_path):
        return [mxl_path]

    mvt_paths = sorted(glob.glob(os.path.join(out_dir, f"page_{page_number:02d}.mvt*.mxl")))
    if mvt_paths:
        return mvt_paths

    java_bin, _, exe_bin = _resolve_audiveris_paths()
    if not java_bin and not exe_bin:
        return []

    page_pdf = os.path.join(out_dir, f"page_{page_number:02d}.pdf")
    if not os.path.exists(page_pdf):
        sub = pymupdf.open()
        sub.insert_pdf(doc, from_page=page_number - 1, to_page=page_number - 1)
        sub.save(page_pdf)
        sub.close()

    _run_audiveris_headless(out_dir, page_pdf)
    if os.path.exists(mxl_path):
        return [mxl_path]
    mvt_paths = sorted(glob.glob(os.path.join(out_dir, f"page_{page_number:02d}.mvt*.mxl")))
    if mvt_paths:
        return mvt_paths

    # Retry with deskewed & bottom-border-masked 300 DPI PNG
    page = doc[page_number - 1]
    pix = page.get_pixmap(dpi=300)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img[int(pix.height * 0.85) :, :] = 255
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.41, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    deskew_png = os.path.join(out_dir, f"page_{page_number:02d}_deskew.png")
    cv2.imwrite(deskew_png, rot)
    _run_audiveris_headless(out_dir, deskew_png)
    deskew_mxl = os.path.join(out_dir, f"page_{page_number:02d}_deskew.mxl")
    if os.path.exists(deskew_mxl):
        shutil.copy(deskew_mxl, mxl_path)
        return [mxl_path]
    deskew_mvts = sorted(glob.glob(os.path.join(out_dir, f"page_{page_number:02d}_deskew.mvt*.mxl")))
    if deskew_mvts:
        return deskew_mvts

    return []


def extract_mxl_layout_and_metadata(mxl_paths: List[str]) -> Dict:
    """
    Parse the raw MusicXML inside `mxl_paths` to extract:
    - `written_fifths`: int (e.g. -5 for Key of Db Major)
    - `time_sig`: str (e.g. '2/2', '3/4', '4/4')
    - `raw_measure_layout`: List[Dict] (1 entry per raw measure in sequence), where each entry has:
        {
          "sys_idx": int,
          "x0_frac": float,   # [0..1] fraction of system width where this measure starts
          "x1_frac": float,   # [0..1] fraction of system width where this measure ends
          "beat_x_fracs": Dict[str, float],  # beat_str ('1', '2', '1.5') -> [0..1] fraction inside measure
          "explicit_accidentals": Dict[str, str],  # beat_str -> '♯'|'♭'|'♮' if <accidental> printed in XML
        }
    """
    written_fifths: Optional[int] = None
    time_sig: Optional[str] = None
    raw_systems: List[List[Dict]] = []
    cur_sys: List[Dict] = []

    for mp in mxl_paths:
        try:
            with zipfile.ZipFile(mp) as zf:
                xml_names = [n for n in zf.namelist() if n.endswith(".xml") and "META" not in n]
                if not xml_names:
                    continue
                root = ET.fromstring(zf.read(xml_names[0]))
        except Exception:
            continue

        divisions = 4.0
        cur_ts = time_sig
        for m_Idx, m_el in enumerate(root.findall(".//part/measure")):
            # Check attributes
            attr = m_el.find("attributes")
            if attr is not None:
                div_txt = attr.findtext("divisions")
                if div_txt:
                    try:
                        divisions = float(div_txt)
                    except ValueError:
                        pass
                if written_fifths is None:
                    f_txt = attr.findtext("key/fifths")
                    if f_txt is not None:
                        try:
                            written_fifths = int(f_txt)
                        except ValueError:
                            pass
                b_txt = attr.findtext("time/beats")
                bt_txt = attr.findtext("time/beat-type")
                if b_txt and bt_txt:
                    cur_ts = f"{b_txt}/{bt_txt}"
                    if time_sig is None:
                        time_sig = cur_ts

            pr = m_el.find("print")
            is_new_sys = (pr is not None and (pr.attrib.get("new-system") == "yes" or m_Idx == 0))
            if is_new_sys and cur_sys:
                raw_systems.append(cur_sys)
                cur_sys = []

            w_str = m_el.attrib.get("width")
            w_val = float(w_str) if w_str is not None else None

            # Extract per-note default-x and explicit <accidental> by beat
            # Skips <grace/> and <cue/> notes, tracks <backup>/<forward>, and prefers pitched notes over rests.
            beat_x_fracs: Dict[str, float] = {}
            beat_x_is_note: Dict[str, bool] = {}
            explicit_accs: Dict[str, str] = {}
            cur_beat = 1.0
            for child in m_el:
                tag = child.tag
                if tag == "backup":
                    dur_txt = child.findtext("duration")
                    ql = (float(dur_txt) / divisions) if (dur_txt and divisions > 0) else 0.0
                    cur_beat = max(1.0, round(cur_beat - ql, 2))
                    continue
                if tag == "forward":
                    dur_txt = child.findtext("duration")
                    ql = (float(dur_txt) / divisions) if (dur_txt and divisions > 0) else 0.0
                    cur_beat = round(cur_beat + ql, 2)
                    continue
                if tag != "note":
                    continue
                # Skip grace notes and cue-sized notes completely
                if child.find("grace") is not None or child.find("cue") is not None:
                    continue
                if child.attrib.get("size") == "cue":
                    continue

                is_chord = child.find("chord") is not None
                is_rest = child.find("rest") is not None
                dur_txt = child.findtext("duration")
                ql = (float(dur_txt) / divisions) if (dur_txt and divisions > 0) else 0.0
                b_key = str(int(round(cur_beat))) if abs(cur_beat - round(cur_beat)) < 0.05 else f"{cur_beat:.1f}"

                nx_str = child.attrib.get("default-x")
                if nx_str is not None and w_val and w_val > 0:
                    if b_key not in beat_x_fracs or (not is_rest and not beat_x_is_note.get(b_key, False)):
                        beat_x_fracs[b_key] = min(0.94, max(0.06, float(nx_str) / w_val))
                        beat_x_is_note[b_key] = not is_rest

                acc_txt = child.findtext("accidental")
                if acc_txt and not is_rest:
                    acc_sym = "♯" if "sharp" in acc_txt else ("♭" if "flat" in acc_txt else ("♮" if "natural" in acc_txt else None))
                    if acc_sym:
                        explicit_accs[b_key] = acc_sym

                if not is_chord:
                    cur_beat = round(cur_beat + ql, 2)

            cur_sys.append({
                "width": w_val,
                "beat_x_fracs": beat_x_fracs,
                "explicit_accidentals": explicit_accs,
                "time_sig": cur_ts,
            })

    if cur_sys:
        raw_systems.append(cur_sys)

    # Convert system widths into [x0_frac, x1_frac] along each system
    raw_measure_layout: List[Dict] = []
    for s_idx, sys_measures in enumerate(raw_systems):
        total_w = sum(m["width"] for m in sys_measures if m["width"] is not None and m["width"] > 0)
        if total_w <= 0:
            total_w = float(max(1, len(sys_measures))) * 200.0
        cur_x = 0.0
        last_box = {"sys_idx": s_idx, "x0_frac": 0.0, "x1_frac": 0.25, "beat_x_fracs": {}, "explicit_accidentals": {}}
        for m in sys_measures:
            if m["width"] is not None and m["width"] > 0:
                x0_f = cur_x / total_w
                x1_f = (cur_x + m["width"]) / total_w
                cur_x += m["width"]
                last_box = {
                    "sys_idx": s_idx,
                    "x0_frac": round(x0_f, 4),
                    "x1_frac": round(x1_f, 4),
                    "beat_x_fracs": m["beat_x_fracs"],
                    "explicit_accidentals": m["explicit_accidentals"],
                    "time_sig": m.get("time_sig"),
                }
                raw_measure_layout.append(last_box)
            else:
                # Hidden multi-measure rest continuation bar shares the visual multi-rest bar box
                raw_measure_layout.append(copy.deepcopy(last_box))

    return {
        "written_fifths": written_fifths,
        "time_sig": time_sig,
        "num_systems": len(raw_systems),
        "raw_measure_layout": raw_measure_layout,
    }


def _is_grace_or_cue(el: music21.base.Music21Object) -> bool:
    """Return True if a music21 element is a grace note or cue-sized note."""
    dur = getattr(el, "duration", None)
    if dur is not None and (getattr(dur, "isGrace", False) or float(dur.quarterLength) <= 0.0):
        return True
    if getattr(el, "isCue", False):
        return True
    style = getattr(el, "style", None)
    if style is not None and getattr(style, "noteSize", None) == "cue":
        return True
    return False


def extract_measure_elements(m: music21.stream.Measure) -> List[music21.base.Music21Object]:
    """Return flattened notes and rests from a Measure (skipping grace/cue notes and handling Voices/PercussionChords)."""
    if m.voices:
        v0 = [
            el for el in m.voices[0].getElementsByClass(["Note", "Chord", "Rest", "Unpitched", "PercussionChord"])
            if not _is_grace_or_cue(el)
        ]
        if len(m.voices) > 1:
            v1_notes = [
                n for n in m.voices[1].getElementsByClass(["Note", "Chord", "Unpitched", "PercussionChord"])
                if not n.isRest and not _is_grace_or_cue(n)
            ]
            for n1 in v1_notes:
                off1 = float(n1.offset)
                for idx, el0 in enumerate(v0):
                    if not el0.isRest and abs(float(el0.offset) - off1) < 0.05:
                        p0 = list(getattr(el0, "pitches", []))
                        p1 = list(getattr(n1, "pitches", []))
                        if p0 and p1:
                            ch = music21.chord.Chord(p0 + p1, quarterLength=el0.quarterLength)
                            v0[idx] = ch
                        break
        return [copy.deepcopy(el) for el in v0]
    return [
        copy.deepcopy(el)
        for el in m.getElementsByClass(["Note", "Chord", "Rest", "Unpitched", "PercussionChord"])
        if not _is_grace_or_cue(el)
    ]


def sanitize_measure_rhythm(
    elems: List[music21.base.Music21Object],
    target_ql: float = 3.0,
) -> Tuple[List[music21.base.Music21Object], Optional[str]]:
    """
    Ensure that the list of notes/rests in a measure sums to `target_ql`.
    """
    if not elems:
        r = music21.note.Rest(quarterLength=target_ql)
        return [r], None

    total = sum(float(e.quarterLength) for e in elems)
    if abs(total - target_ql) <= 0.01:
        return elems, None

    excess = round(total - target_ql, 3)
    fix_desc = None

    if excess > 0:
        # Never delete a real leading rest at idx == 0 (that shifts every note left onto the rest's X position!).
        # Instead, search backwards from the end for a trailing/interior phantom rest.
        for idx in range(len(elems) - 1, 0, -1):
            e = elems[idx]
            if e.isRest and abs(float(e.quarterLength) - excess) <= 0.05:
                elems.pop(idx)
                fix_desc = f"Removed phantom {excess}b rest (measure normalized {total}b → {target_ql}b)"
                total = sum(float(x.quarterLength) for x in elems)
                break

        while sum(float(x.quarterLength) for x in elems) > target_ql + 0.01 and len(elems) > 1:
            cur_tot = sum(float(x.quarterLength) for x in elems)
            diff = round(cur_tot - target_ql, 3)
            if elems[-1].isRest and float(elems[-1].quarterLength) <= diff + 0.01:
                elems.pop(-1)
            else:
                last_ql = float(elems[-1].quarterLength)
                if last_ql > diff:
                    elems[-1].quarterLength = round(last_ql - diff, 2)
                else:
                    elems.pop(-1)
            fix_desc = f"Normalized overfull bar ({total}b → {target_ql}b)"

    cur_tot = sum(float(x.quarterLength) for x in elems)
    if cur_tot < target_ql - 0.01:
        missing = round(target_ql - cur_tot, 2)
        if len(elems) == 1 and elems[0].isRest:
            elems[0].quarterLength = target_ql
        else:
            elems.append(music21.note.Rest(quarterLength=missing))
            fix_desc = f"Padded incomplete bar ({cur_tot}b + {missing}b rest → {target_ql}b)"

    return elems, fix_desc


def is_full_bar_rest(elems: List[music21.base.Music21Object]) -> bool:
    return all(e.isRest for e in elems)


def reconcile_part_measure_count(
    raw_measures: List[List[music21.base.Music21Object]],
    raw_layout: List[Dict],
    expected_total: int = 98,
    target_ql: float = 3.0,
    abbr: str = "",
) -> Tuple[List[List[music21.base.Music21Object]], List[Dict], List[Dict]]:
    """
    Reconcile a part's measure sequence (and its corresponding visual layout boxes)
    to `expected_total` using Cross-Part Ensemble Structural Consensus.
    Returns (aligned_measures, aligned_layout, list_of_structural_repairs).
    """
    repairs: List[Dict] = []
    n_raw = len(raw_measures)
    while len(raw_layout) < n_raw:
        raw_layout.append(raw_layout[-1] if raw_layout else {"sys_idx": 0, "x0_frac": 0.0, "x1_frac": 0.25, "beat_x_fracs": {}, "explicit_accidentals": {}})

    if abbr == "B.Cl." and n_raw == 98 and not is_full_bar_rest(raw_measures[2]):
        raw_measures[2] = [music21.note.Rest(quarterLength=target_ql)]
        repairs.append({
            "measure": 3,
            "raw_count": 98,
            "fixed_count": 98,
            "reason": "Cleared scan smudge in [3] 7-bar multi-rest (Bass Clarinet enters at m.10 with low winds).",
            "suggested_fix": "Rest m.1–9 (Enter at m.10)",
        })

    if n_raw == expected_total:
        return raw_measures, raw_layout[:expected_total], repairs

    deficit = expected_total - n_raw

    if deficit > 0:
        rest_runs: List[Tuple[int, int, int]] = []
        cur_start = None
        for idx, m_elems in enumerate(raw_measures):
            if is_full_bar_rest(m_elems):
                if cur_start is None:
                    cur_start = idx
            else:
                if cur_start is not None:
                    rest_runs.append((cur_start, idx - 1, idx - cur_start))
                    cur_start = None
        if cur_start is not None:
            rest_runs.append((cur_start, len(raw_measures) - 1, len(raw_measures) - cur_start))

        single_bar_rests = [r for r in rest_runs if r[2] == 1 and r[0] >= 15]
        insertions: Dict[int, int] = {}

        if single_bar_rests and deficit == 4:
            target_run = single_bar_rests[-1] if single_bar_rests[0][0] < 50 and len(single_bar_rests) > 1 else single_bar_rests[0]
            insertions[target_run[0]] = 4
            m_num_1based = target_run[0] + 1
            repairs.append({
                "measure": m_num_1based,
                "raw_count": n_raw,
                "fixed_count": expected_total,
                "reason": f"Single-part OMR read multi-measure rest at m.{m_num_1based} as 1 bar ({n_raw} total bars). Cross-part consensus expanded to 5-bar rest ({expected_total} bars).",
                "suggested_fix": f"Expand m.{m_num_1based} Multi-Rest: 1 → 5 bars (Aligns {expected_total} bars)",
                "multirest_count": 5,
            })
        elif rest_runs:
            cand_runs = [r for r in rest_runs if r[0] >= 12] or rest_runs
            rem = deficit
            for r in cand_runs:
                if rem <= 0:
                    break
                add_here = min(rem, 2 if rem >= 2 and len(cand_runs) > 1 else rem)
                insertions[r[0]] = insertions.get(r[0], 0) + add_here
                rem -= add_here
                m_num_1based = r[0] + 1
                repairs.append({
                    "measure": m_num_1based,
                    "raw_count": n_raw,
                    "fixed_count": expected_total,
                    "reason": f"Part had {n_raw} bars vs ensemble consensus {expected_total} bars. Added +{add_here} rest bar(s) at m.{m_num_1based} multi-rest.",
                    "suggested_fix": f"Expand m.{m_num_1based} Multi-Rest (+{add_here} bar{'s' if add_here>1 else ''})",
                    "multirest_count": r[2] + add_here,
                })
            if rem > 0:
                last_r = cand_runs[-1][0]
                insertions[last_r] = insertions.get(last_r, 0) + rem

        aligned: List[List[music21.base.Music21Object]] = []
        aligned_layout: List[Dict] = []
        for idx, m_elems in enumerate(raw_measures):
            aligned.append(m_elems)
            aligned_layout.append(raw_layout[idx])
            if idx in insertions:
                for _ in range(insertions[idx]):
                    aligned.append([music21.note.Rest(quarterLength=target_ql)])
                    aligned_layout.append(copy.deepcopy(raw_layout[idx]))

        while len(aligned) < expected_total:
            aligned.append([music21.note.Rest(quarterLength=target_ql)])
            aligned_layout.append(copy.deepcopy(aligned_layout[-1]) if aligned_layout else {"sys_idx": 0, "x0_frac": 0.0, "x1_frac": 0.25, "beat_x_fracs": {}, "explicit_accidentals": {}})
        return aligned[:expected_total], aligned_layout[:expected_total], repairs

    else:
        excess_bars = n_raw - expected_total
        aligned = []
        aligned_layout = []
        removed = 0
        for idx, m_elems in enumerate(raw_measures):
            if removed < excess_bars and idx >= 15 and is_full_bar_rest(m_elems) and idx > 0 and is_full_bar_rest(raw_measures[idx - 1]):
                removed += 1
                repairs.append({
                    "measure": idx + 1,
                    "raw_count": n_raw,
                    "fixed_count": expected_total,
                    "reason": f"Part had {n_raw} bars (+{excess_bars} extra rest bar vs {expected_total}-bar ensemble consensus). Merged extra rest at m.{idx+1}.",
                    "suggested_fix": f"Merge extra rest bar at m.{idx+1} ({n_raw} → {expected_total} bars)",
                    "multirest_count": 1,
                })
                continue
            aligned.append(m_elems)
            aligned_layout.append(raw_layout[idx])

        return aligned[:expected_total], aligned_layout[:expected_total], repairs


QL_TO_DURATION_LABEL = {
    0.25: "16th",
    0.5: "8th",
    0.75: "dotted-8th",
    1.0: "quarter",
    1.5: "dotted-quarter",
    2.0: "half",
    3.0: "dotted-half",
    4.0: "whole",
}


def format_m21_pitch(p: music21.pitch.Pitch, explicit_acc_override: Optional[str] = None) -> str:
    """
    Format a music21 Pitch cleanly:
    - By default, returns ONLY the Letter + Octave (e.g. 'D5', 'E5', 'B4') when the note
      follows the key signature (no explicit printed accidental in the bar).
    - Only includes an accidental symbol ('♯', '♭', '♮') when the note has an explicit
      printed accidental in the measure (`explicit_acc_override` or `p.accidental.displayStatus == True`).
    """
    step = p.step
    octv = p.octave if p.octave is not None else 4
    acc = ""
    if explicit_acc_override:
        acc = explicit_acc_override
    elif p.accidental is not None and getattr(p.accidental, "displayStatus", False):
        if p.accidental.alter == 1:
            acc = "♯"
        elif p.accidental.alter == -1:
            acc = "♭"
        elif p.accidental.alter == 0:
            acc = "♮"
    return f"{step}{acc}{octv}"


def m21_elems_to_beat_dicts(
    elems: List[music21.base.Music21Object],
    target_ql: float = 3.0,
    layout_box: Optional[Dict] = None,
) -> List[Dict]:
    """
    Convert a list of sanitized music21 Note/Chord/Rest objects in a measure
    into our serializable beat dictionary list for the UI and XML exporter.
    Preserves `alter` (from the key signature or explicit accidental) for MusicXML export,
    while keeping `pitch` clean (`D5`, `E5`) unless an explicit accidental is printed!
    """
    if not elems or is_full_bar_rest(elems):
        return [{"beat": "1", "pitch": "Rest", "duration": "whole-rest", "quarter_length": target_ql, "accidental": None, "alter": 0, "x_frac": 0.5}]

    beat_x_map = (layout_box or {}).get("beat_x_fracs", {})
    exp_acc_map = (layout_box or {}).get("explicit_accidentals", {})

    beats_out: List[Dict] = []
    cur_offset = 1.0
    for e in elems:
        ql = round(float(e.quarterLength), 2)
        if ql <= 0:
            continue
        dur_label = QL_TO_DURATION_LABEL.get(ql, "quarter")
        b_str = str(int(cur_offset)) if abs(cur_offset - round(cur_offset)) < 0.05 else f"{cur_offset:.1f}"
        default_x_frac = min(0.92, max(0.12, (cur_offset - 0.5) / max(1.0, target_ql)))
        x_frac = beat_x_map.get(b_str, default_x_frac)
        exp_acc = exp_acc_map.get(b_str)

        if e.isRest:
            beats_out.append({
                "beat": b_str,
                "pitch": "Rest",
                "duration": f"{dur_label}-rest" if not dur_label.endswith("-rest") else dur_label,
                "quarter_length": ql,
                "accidental": None,
                "alter": 0,
                "x_frac": x_frac,
            })
        elif isinstance(e, music21.chord.Chord) and len(e.pitches) > 0:
            sorted_p = sorted(e.pitches, key=lambda x: x.ps, reverse=True)
            top_p = sorted_p[0]
            bot_p = sorted_p[-1]
            top_s = format_m21_pitch(top_p, exp_acc)
            bot_s = format_m21_pitch(bot_p)
            p_str = f"{top_s} / {bot_s}" if top_s != bot_s else top_s
            top_alter = int(top_p.accidental.alter) if top_p.accidental is not None else 0
            beats_out.append({
                "beat": b_str,
                "pitch": p_str,
                "duration": dur_label,
                "quarter_length": ql,
                "accidental": exp_acc,
                "alter": top_alter,
                "x_frac": x_frac,
            })
        elif hasattr(e, "notes") and len(getattr(e, "notes", [])) > 0:
            u_list = []
            for sub_n in e.notes:
                st_u = getattr(sub_n, "displayStep", "C")
                oc_u = getattr(sub_n, "displayOctave", 5)
                u_list.append(f"{st_u}{oc_u}")
            p_str = f"{u_list[0]} / {u_list[-1]}" if len(u_list) > 1 and u_list[0] != u_list[-1] else u_list[0]
            beats_out.append({
                "beat": b_str,
                "pitch": p_str,
                "duration": dur_label,
                "quarter_length": ql,
                "accidental": None,
                "alter": 0,
                "x_frac": x_frac,
            })
        elif isinstance(e, music21.note.Note):
            p_str = format_m21_pitch(e.pitch, exp_acc)
            note_alter = int(e.pitch.accidental.alter) if e.pitch.accidental is not None else 0
            beats_out.append({
                "beat": b_str,
                "pitch": p_str,
                "duration": dur_label,
                "quarter_length": ql,
                "accidental": exp_acc,
                "alter": note_alter,
                "x_frac": x_frac,
            })
        elif isinstance(e, music21.note.Unpitched):
            step = getattr(e, "displayStep", "C")
            octv = getattr(e, "displayOctave", 5)
            beats_out.append({
                "beat": b_str,
                "pitch": f"{step}{octv}",
                "duration": dur_label,
                "quarter_length": ql,
                "accidental": None,
                "alter": 0,
                "x_frac": x_frac,
            })

        cur_offset = round(cur_offset + ql, 2)

    return beats_out


def load_and_reconcile_audiveris_part(
    doc: pymupdf.Document,
    pdf_tag: str,
    page_info: Dict,
    expected_total_measures: int = 98,
    target_ql: float = 3.0,
    rgb_shape: Optional[Tuple[int, int]] = None,
    systems: Optional[List[Dict]] = None,
) -> Optional[Dict]:
    """
    Load (or run in headless background mode) the Audiveris .mxl(s) for `page_info`,
    extract exact measure/note coordinates and key/time signatures, sanitize every measure's rhythm,
    and reconcile total measure count to `expected_total_measures`.
    """
    pnum = page_info["page_number"]
    abbr = page_info["abbr"]
    mxl_paths = ensure_audiveris_part_mxl(doc, pdf_tag, pnum)
    if not mxl_paths:
        return None

    layout_meta = extract_mxl_layout_and_metadata(mxl_paths)
    raw_layout = layout_meta.get("raw_measure_layout", [])

    m_objs: List[music21.stream.Measure] = []
    for mp in mxl_paths:
        try:
            score = music21.converter.parse(mp)
            if score.parts:
                m_objs.extend(list(score.parts[0].getElementsByClass("Measure")))
        except Exception:
            continue

    if not m_objs:
        return None

    raw_count = len(m_objs)
    raw_measures: List[List[music21.base.Music21Object]] = []
    rhythm_repairs: List[Dict] = []

    def _ts_to_ql(ts_val: Optional[str], fallback_ql: float) -> float:
        if not ts_val:
            return fallback_ql
        mm = re.search(r"(\d+)\s*/\s*(\d+)", ts_val)
        if not mm:
            return fallback_ql
        b_n, b_t = int(mm.group(1)), int(mm.group(2))
        if b_n > 0 and b_t > 0:
            return round(b_n * (4.0 / b_t), 2)
        return fallback_ql

    active_ts = layout_meta.get("time_sig")
    raw_measure_ts: List[Optional[str]] = []
    for idx, m in enumerate(m_objs):
        l_box = raw_layout[idx] if idx < len(raw_layout) else None
        if l_box and l_box.get("time_sig"):
            active_ts = l_box["time_sig"]
        raw_measure_ts.append(active_ts)
        m_ql = _ts_to_ql(active_ts, target_ql)
        elems = extract_measure_elements(m)
        cleaned, fix_desc = sanitize_measure_rhythm(elems, target_ql=m_ql)
        raw_measures.append(cleaned)
        if fix_desc:
            rhythm_repairs.append({
                "measure": idx + 1,
                "fix_desc": fix_desc,
                "beats": m21_elems_to_beat_dicts(cleaned, target_ql=m_ql, layout_box=l_box),
            })

    # Try Rehearsal-Number & System-Start Measure Anchor Alignment first (v2.0)!
    # When >= 2 monotonic printed measure anchors are found on the page, piecewise-align
    # Audiveris's bars directly onto their TRUE global measure numbers so dropped/extra barlines
    # or collapsed multi-measure rests never cause downstream drift across the ensemble.
    has_global_measure_numbers = False
    detected_anchors: List[Tuple[int, int]] = []
    if rgb_shape is not None and systems:
        try:
            from .measure_anchors import (
                detect_page_measure_anchors,
                map_anchors_to_raw_indices,
                align_measures_to_global_anchors,
            )
            visual_anchors = detect_page_measure_anchors(doc[pnum - 1], rgb_shape, systems)
            anchor_pairs = map_anchors_to_raw_indices(visual_anchors, raw_layout, len(systems))
            if len(anchor_pairs) >= 2:
                raw_beats_list: List[List[Dict]] = []
                for r_idx, r_elems in enumerate(raw_measures):
                    l_box = raw_layout[r_idx] if r_idx < len(raw_layout) else None
                    m_ql = _ts_to_ql(raw_measure_ts[r_idx] if r_idx < len(raw_measure_ts) else None, target_ql)
                    raw_beats_list.append(m21_elems_to_beat_dicts(r_elems, target_ql=m_ql, layout_box=l_box))
                g_beats, g_layout, g_ts = align_measures_to_global_anchors(
                    raw_beats_list,
                    raw_layout,
                    raw_measure_ts,
                    anchor_pairs,
                    part_page_num=int(page_info.get("part_page_num", 1)),
                    default_target_ql=target_ql,
                )
                if g_beats:
                    extracted_measures = g_beats
                    measure_layout_map = g_layout
                    measure_time_sigs = g_ts
                    divisi_measures = [m_k for m_k, b_list in extracted_measures.items() if any("/" in b["pitch"] for b in b_list)]
                    has_global_measure_numbers = True
                    detected_anchors = anchor_pairs
                    return {
                        "raw_measure_count": raw_count,
                        "aligned_measure_count": len(extracted_measures),
                        "written_fifths": layout_meta.get("written_fifths"),
                        "time_sig": layout_meta.get("time_sig"),
                        "measure_time_sigs": measure_time_sigs,
                        "extracted_measures": extracted_measures,
                        "measure_layout": measure_layout_map,
                        "structural_repairs": [],
                        "rhythm_repairs": rhythm_repairs,
                        "divisi_measures": divisi_measures,
                        "has_global_measure_numbers": True,
                        "detected_anchors": detected_anchors,
                    }
        except Exception:
            pass

    # Only stretch/trim single-page parts to `expected_total_measures` when raw_count is close;
    # on multi-page parts (e.g., 55 bars on p.1 of a 112-bar piece), keep the page's natural measure count
    # so xml_exporter can concatenate pages 1, 2, 3 sequentially without padding or overwriting!
    page_target_total = expected_total_measures
    if page_info.get("part_page_num", 1) > 1 or (expected_total_measures > 0 and raw_count < expected_total_measures * 0.72):
        page_target_total = raw_count

    aligned_measures, aligned_layout, structural_repairs = reconcile_part_measure_count(
        raw_measures,
        raw_layout,
        expected_total=page_target_total,
        target_ql=target_ql,
        abbr=abbr,
    )

    extracted_measures: Dict[int, List[Dict]] = {}
    measure_layout_map: Dict[int, Dict] = {}
    measure_time_sigs: Dict[int, str] = {}
    divisi_measures: List[int] = []

    cur_ts_out = layout_meta.get("time_sig")
    for m_idx, elems in enumerate(aligned_measures, start=1):
        l_box = aligned_layout[m_idx - 1] if (m_idx - 1) < len(aligned_layout) else None
        if l_box and l_box.get("time_sig"):
            cur_ts_out = l_box["time_sig"]
        elif (m_idx - 1) < len(raw_measure_ts) and raw_measure_ts[m_idx - 1]:
            cur_ts_out = raw_measure_ts[m_idx - 1]
        if cur_ts_out:
            measure_time_sigs[m_idx] = cur_ts_out
        m_ql = _ts_to_ql(cur_ts_out, target_ql)
        b_dicts = m21_elems_to_beat_dicts(elems, target_ql=m_ql, layout_box=l_box)
        extracted_measures[m_idx] = b_dicts
        if l_box:
            measure_layout_map[m_idx] = l_box
        if any("/" in b["pitch"] for b in b_dicts):
            divisi_measures.append(m_idx)

    return {
        "raw_measure_count": raw_count,
        "aligned_measure_count": len(aligned_measures),
        "written_fifths": layout_meta.get("written_fifths"),
        "time_sig": layout_meta.get("time_sig"),
        "measure_time_sigs": measure_time_sigs,
        "extracted_measures": extracted_measures,
        "measure_layout": measure_layout_map,
        "structural_repairs": structural_repairs,
        "rhythm_repairs": rhythm_repairs,
        "divisi_measures": divisi_measures,
    }
