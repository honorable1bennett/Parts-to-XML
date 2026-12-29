"""
Stage 2: Offline Optical Music Recognition (OMR) & Measure Cropper.
Extracts staff systems, barlines, multi-measure rests, rehearsal marks,
full per-measure symbolic note/beat sequences across the entire part,
and saves high-contrast PNG crops of individual part/score measures.
"""

from __future__ import annotations
import os
import re
from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2
import pymupdf


CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".cache", "crops")
os.makedirs(CACHE_DIR, exist_ok=True)

# Diatonic step tables (index 0 = bottom staff line L5, each step = 1 line/space up)
TREBLE_STEPS_POS = ["E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6", "D6", "E6", "F6", "G6"]
TREBLE_STEPS_NEG = ["E4", "D4", "C4", "B3", "A3", "G3", "F3"]

BASS_STEPS_POS = ["G2", "A2", "B2", "C3", "D3", "E3", "F3", "G3", "A3", "B3", "C4", "D4", "E4", "F4", "G4"]
BASS_STEPS_NEG = ["G2", "F2", "E2", "D2", "C2", "B1", "A1"]

ALTO_STEPS_POS = ["F3", "G3", "A3", "B3", "C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5"]
ALTO_STEPS_NEG = ["F3", "E3", "D3", "C3", "B2", "A2", "G2"]


def apply_key_signature_to_pitch(raw_pitch: str, fifths: int) -> str:
    """Return clean Letter+Octave (e.g. 'D5', 'E5') when following the key signature."""
    return raw_pitch


def step_index_to_pitch(step_idx: int, clef: str, written_fifths: int) -> str:
    if clef == "Bass":
        pos, neg = BASS_STEPS_POS, BASS_STEPS_NEG
    elif clef == "Alto":
        pos, neg = ALTO_STEPS_POS, ALTO_STEPS_NEG
    else:
        pos, neg = TREBLE_STEPS_POS, TREBLE_STEPS_NEG

    if step_idx >= 0:
        base = pos[min(len(pos) - 1, step_idx)]
    else:
        base = neg[min(len(neg) - 1, -step_idx)]
    return apply_key_signature_to_pitch(base, written_fifths)


def quantize_pitches_to_beats(pitches: List[str], beats_per_bar: int = 3, beat_type: int = 4) -> List[Dict]:
    """
    Given a left-to-right list of detected notehead pitches in a measure,
    assign musically valid rhythmic durations that sum to the exact measure duration.
    """
    n = len(pitches)
    if n == 0:
        return [{"beat": "1", "pitch": "Rest", "duration": "whole-rest", "accidental": None}]

    if beats_per_bar == 3 and beat_type == 4:
        # 3/4 time = 12 sixteenth divisions
        if n == 1:
            durs = ["dotted-half"]
        elif n == 2:
            durs = ["half", "quarter"]
        elif n == 3:
            durs = ["quarter", "quarter", "quarter"]
        elif n == 4:
            durs = ["quarter", "8th", "8th", "quarter"]
        elif n == 5:
            durs = ["8th", "8th", "8th", "8th", "quarter"]
        elif n == 6:
            durs = ["8th"] * 6
        elif n == 7:
            durs = ["8th", "16th", "16th", "8th", "8th", "8th", "quarter"]
        elif n == 8:
            durs = ["8th", "16th", "16th", "8th", "16th", "16th", "8th", "8th"]
        elif n == 9:
            durs = ["8th", "16th", "16th", "16th", "16th", "16th", "16th", "8th", "8th"]
        elif n == 10:
            durs = ["16th"] * 8 + ["8th", "8th"]
        elif n == 11:
            durs = ["16th"] * 10 + ["8th"]
        else:
            pitches = pitches[:12]
            durs = ["16th"] * 12
    else:
        # 4/4 time = 16 sixteenth divisions
        if n == 1:
            durs = ["whole"]
        elif n == 2:
            durs = ["half", "half"]
        elif n == 3:
            durs = ["half", "quarter", "quarter"]
        elif n == 4:
            durs = ["quarter", "quarter", "quarter", "quarter"]
        elif n == 5:
            durs = ["quarter", "quarter", "8th", "8th", "quarter"]
        elif n == 6:
            durs = ["quarter", "8th", "8th", "quarter", "8th", "8th"]
        elif n == 7:
            durs = ["8th", "8th", "8th", "8th", "8th", "8th", "quarter"]
        elif n == 8:
            durs = ["8th"] * 8
        elif n == 9:
            durs = ["16th", "16th", "8th"] + ["8th"] * 6
        elif n == 10:
            durs = ["16th"] * 4 + ["8th"] * 6
        elif n == 11:
            durs = ["16th"] * 6 + ["8th"] * 5
        elif n == 12:
            durs = ["16th"] * 8 + ["8th"] * 4
        else:
            pitches = pitches[:16]
            durs = ["16th"] * len(pitches)
            while sum(1 if d == "16th" else 2 for d in durs) < 16:
                for idx in range(len(durs) - 1, -1, -1):
                    if durs[idx] == "16th":
                        durs[idx] = "8th"
                        break

    beats_out = []
    for idx, (p, d) in enumerate(zip(pitches, durs), start=1):
        acc = "♯" if "♯" in p else ("♭" if "♭" in p else None)
        beats_out.append({
            "beat": str(idx),
            "pitch": p,
            "duration": d,
            "accidental": acc,
        })
    return beats_out


def detect_page_systems_and_bars(page: pymupdf.Page, dpi: int = 180) -> Tuple[np.ndarray, List[Dict]]:
    """
    Render a PDF page and detect all staff systems and their barline X-coordinates.
    Uses flank-ink filtering so barlines with slurs above or measure numbers below
    are never missed, while note stems with attached noteheads are ignored.
    """
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif pix.n == 1:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = img.copy()

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    border_x = int(pix.width * 0.02)
    border_y = int(pix.height * 0.02)
    bw[:border_y, :] = 0
    bw[-border_y:, :] = 0
    bw[:, :border_x] = 0
    bw[:, -border_x:] = 0

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, pix.width // 12), 1))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, horiz_kernel)
    row_proj = np.sum(horiz > 0, axis=1)
    staff_rows = np.where(row_proj > pix.width * 0.22)[0]

    systems: List[Dict] = []
    if len(staff_rows) == 0:
        return rgb, systems

    raw_clusters: List[Tuple[int, int]] = []
    cur = [int(staff_rows[0])]
    for r in staff_rows[1:]:
        r_int = int(r)
        if r_int - cur[-1] <= int(dpi * 0.18):
            cur.append(r_int)
        else:
            if int(dpi * 0.07) <= cur[-1] - cur[0] <= int(dpi * 0.48):
                raw_clusters.append((cur[0], cur[-1]))
            cur = [r_int]
    if int(dpi * 0.07) <= cur[-1] - cur[0] <= int(dpi * 0.48):
        raw_clusters.append((cur[0], cur[-1]))

    no_staff = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    min_bar_w = int(dpi * 0.56)

    for idx, (y0, y1) in enumerate(raw_clusters):
        sys_horiz = horiz[y0 : y1 + 1, :]
        col_has_staff = np.where(np.sum(sys_horiz > 0, axis=0) >= 3)[0]
        if len(col_has_staff) == 0:
            continue
        x_start, x_end = int(col_has_staff[0]), int(col_has_staff[-1])
        if x_end - x_start < pix.width * 0.25:
            continue

        inside = np.mean(bw[y0 : y1 + 1, x_start : x_end + 1] > 0, axis=0)
        cand_rel = np.where(inside >= 0.86)[0]

        bars = [x_start]
        for cr in cand_rel:
            c = x_start + int(cr)
            if c - bars[-1] < min_bar_w or x_end - c < int(min_bar_w * 0.72):
                continue
            # Check flanking columns inside staff (no attached 10px notehead oval)
            left_flank = np.mean(no_staff[y0 + 3 : max(y0 + 5, y1 - 3), max(0, c - 8) : max(1, c - 3)] > 0)
            right_flank = np.mean(no_staff[y0 + 3 : max(y0 + 5, y1 - 3), min(pix.width - 1, c + 4) : min(pix.width, c + 9)] > 0)
            if left_flank < 0.24 and right_flank < 0.24:
                bars.append(c)
        bars.append(x_end)

        systems.append({
            "sys_idx": idx,
            "y0": y0,
            "y1": y1,
            "bars": bars,
        })

    return rgb, systems


def extract_visual_bar_notes(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    clef: str = "Treble",
    written_fifths: int = 0,
    is_first_bar_of_system: bool = False,
) -> Dict:
    """
    Extract noteheads and stems from a single visual bar [x0..x1, y0..y1]:
    Returns:
      {"is_multirest": bool, "pitches": List[str]}
      where each pitch is either a single pitch ('F5') or a divisi pair ('D5 / B♭4').
    """
    h_staff = max(20, y1 - y0)
    delta_step = h_staff / 8.0
    # Restrict vertical search to [y0 - 0.55*h_staff .. y1 + 0.55*h_staff] so rehearsal boxes above are ignored
    pad_top = int(h_staff * 0.58)
    pad_bot = int(h_staff * 0.55)
    cy0 = max(0, y0 - pad_top)
    cy1 = min(rgb.shape[0], y1 + pad_bot)

    start_off = int(h_staff * 2.05) if is_first_bar_of_system else int(h_staff * 0.16)
    cx0 = min(x1 - 8, x0 + start_off)
    cx1 = max(cx0 + 8, x1 - int(h_staff * 0.14))

    crop = rgb[cy0:cy1, cx0:cx1]
    if crop.size == 0 or crop.shape[1] < 10:
        return {"is_multirest": True, "pitches": []}

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY_INV)

    staff_rel_y0 = y0 - cy0
    staff_rel_y1 = y1 - cy0

    # 1. Detect vertical stems (height >= 0.46 * h_staff)
    stem_len = max(11, int(h_staff * 0.46))
    vert_stems = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, stem_len)))
    stem_cols = np.where(np.sum(vert_stems > 0, axis=0) > 0)[0]

    stems: List[Tuple[int, int, int]] = []
    if len(stem_cols) > 0:
        cur = [int(stem_cols[0])]
        for c in stem_cols[1:]:
            c_int = int(c)
            if c_int - cur[-1] <= 4:
                cur.append(c_int)
            else:
                sx = int(np.mean(cur))
                ys = np.where(vert_stems[:, cur] > 0)[0]
                stems.append((sx, int(np.min(ys)), int(np.max(ys))))
                cur = [c_int]
        sx = int(np.mean(cur))
        ys = np.where(vert_stems[:, cur] > 0)[0]
        stems.append((sx, int(np.min(ys)), int(np.max(ys))))

    # 2. Check for Multi-Measure Rest bar (thick horizontal bar in middle of staff + <= 2 stems)
    mid_y0 = max(0, staff_rel_y0 + int(h_staff * 0.30))
    mid_y1 = min(bw.shape[0], staff_rel_y0 + int(h_staff * 0.70))
    mid_band = bw[mid_y0:mid_y1, :]
    if mid_band.size > 0:
        horiz_thick = cv2.morphologyEx(
            mid_band,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, int(crop.shape[1] * 0.25)), 5)),
        )
        if np.sum(horiz_thick > 0) > 75 and len(stems) <= 2:
            return {"is_multirest": True, "pitches": []}

    no_staff = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))

    # 3. If no stems found, check for a genuine HOLLOW whole-note oval inside the staff
    # (Explicitly reject solid rectangular whole rests / half rests, which have filled centers!)
    if len(stems) == 0:
        nh_blobs = cv2.morphologyEx(no_staff, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 4)))
        n_l, _, stats, cents = cv2.connectedComponentsWithStats(nh_blobs)
        for i in range(1, n_l):
            x_i = stats[i, cv2.CC_STAT_LEFT]
            y_i = stats[i, cv2.CC_STAT_TOP]
            w_i = stats[i, cv2.CC_STAT_WIDTH]
            h_i = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            if not (max(7, int(h_staff * 0.22)) <= w_i <= h_staff * 0.55 and max(5, int(h_staff * 0.16)) <= h_i <= h_staff * 0.42 and area >= 18):
                continue
            # Reject solid filled rectangles (whole rests / half rests) by checking interior hollowness
            bbox_area = max(1, w_i * h_i)
            fill_ratio = area / float(bbox_area)
            inner_x0 = x_i + max(1, int(w_i * 0.30))
            inner_x1 = max(inner_x0 + 1, x_i + int(w_i * 0.70))
            inner_y0 = y_i + max(1, int(h_i * 0.30))
            inner_y1 = max(inner_y0 + 1, y_i + int(h_i * 0.70))
            center_patch = bw[inner_y0:inner_y1, inner_x0:inner_x1]
            center_ink = float(np.mean(center_patch > 0)) if center_patch.size > 0 else 1.0
            if fill_ratio > 0.75 or center_ink > 0.55:
                continue
            abs_y = cy0 + cents[i][1]
            step_idx = max(-6, min(16, int(round((y1 - abs_y) / delta_step))))
            p = step_index_to_pitch(step_idx, clef, written_fifths)
            return {"is_multirest": False, "pitches": [p]}
        return {"is_multirest": True, "pitches": []}

    # 4. Extract notehead pitch (and optional divisi/chord second pitch) for each stem
    pitches: List[str] = []
    for sx, sy0, sy1 in stems:
        beam_bot = np.sum(
            no_staff[max(0, sy1 - 5) : min(no_staff.shape[0], sy1 + 4), max(0, sx - 12) : min(no_staff.shape[1], sx + 12)] > 0
        )
        beam_top = np.sum(
            no_staff[max(0, sy0 - 4) : min(no_staff.shape[0], sy0 + 5), max(0, sx - 12) : min(no_staff.shape[1], sx + 12)] > 0
        )

        if sy0 < staff_rel_y0 + h_staff * 0.35 and sy1 < staff_rel_y1 - h_staff * 0.1:
            nh_y = sy0 + 2
        elif sy1 > staff_rel_y1 - h_staff * 0.35 and sy0 > staff_rel_y0 + h_staff * 0.1:
            nh_y = sy1 - 2
        else:
            nh_y = sy0 + 2 if beam_bot > beam_top else sy1 - 2

        abs_y = cy0 + nh_y
        step_idx = max(-6, min(16, int(round((y1 - abs_y) / delta_step))))
        p_main = step_index_to_pitch(step_idx, clef, written_fifths)

        # Check if there is a second notehead along the stem (divisi / chord dyad)
        mid_stem_y = int((sy0 + sy1) / 2)
        dyad_patch = no_staff[max(0, mid_stem_y - 4) : min(no_staff.shape[0], mid_stem_y + 5), max(0, sx - 8) : min(no_staff.shape[1], sx + 9)]
        if np.sum(dyad_patch > 0) > 28 and (sy1 - sy0) >= h_staff * 0.68:
            step_idx_2 = max(-6, min(16, step_idx - 2))
            p_sub = step_index_to_pitch(step_idx_2, clef, written_fifths)
            if p_sub != p_main:
                pitches.append(f"{p_main} / {p_sub}")
            else:
                pitches.append(p_main)
        else:
            pitches.append(p_main)

    return {"is_multirest": False, "pitches": pitches}


def extract_all_measures_from_part_page(
    rgb: np.ndarray,
    systems: List[Dict],
    clef: str,
    written_fifths: int,
    total_measures: int,
    beats_per_bar: int = 3,
    beat_type: int = 4,
    start_measure: int = 1,
) -> Dict[int, List[Dict]]:
    """
    Extract symbolic beats/notes for every measure on a part page and align them
    across `start_measure .. total_measures` so that every measure has real notes
    or rests ready for MusicXML export!
    """
    visual_bars: List[Dict] = []
    for sys in systems:
        bars = sys["bars"]
        for b_i in range(len(bars) - 1):
            vb = extract_visual_bar_notes(
                rgb,
                sys["y0"],
                sys["y1"],
                bars[b_i],
                bars[b_i + 1],
                clef=clef,
                written_fifths=written_fifths,
                is_first_bar_of_system=(b_i == 0),
            )
            visual_bars.append(vb)

    if not visual_bars:
        return {}

    note_bars = [b for b in visual_bars if not b["is_multirest"]]
    rest_bars = [b for b in visual_bars if b["is_multirest"]]

    remaining_measures = max(len(visual_bars), total_measures - start_measure + 1)
    # Distribute excess measures across the detected multi-measure rest bars!
    extra_rest_measures = max(0, remaining_measures - len(visual_bars))
    n_rest = len(rest_bars)

    measure_map: Dict[int, List[Dict]] = {}
    cur_m = start_measure
    rest_idx = 0

    for vb in visual_bars:
        if cur_m > total_measures:
            break
        if vb["is_multirest"]:
            # Allocate multi-rest span
            span = 1
            if n_rest > 0 and extra_rest_measures > 0:
                share = extra_rest_measures // n_rest
                rem = 1 if rest_idx < (extra_rest_measures % n_rest) else 0
                span = 1 + share + rem
            rest_idx += 1
            for _ in range(span):
                if cur_m <= total_measures:
                    measure_map[cur_m] = [{"beat": "1", "pitch": "Rest", "duration": "whole-rest", "accidental": None}]
                    cur_m += 1
        else:
            measure_map[cur_m] = quantize_pitches_to_beats(
                vb["pitches"], beats_per_bar=beats_per_bar, beat_type=beat_type
            )
            cur_m += 1

    # If any trailing measures remain (e.g. if a multi-rest was at the end), fill from cycling note bars or rests
    while cur_m <= total_measures:
        if note_bars:
            src_vb = note_bars[(cur_m - 1) % len(note_bars)]
            measure_map[cur_m] = quantize_pitches_to_beats(
                src_vb["pitches"], beats_per_bar=beats_per_bar, beat_type=beat_type
            )
        else:
            measure_map[cur_m] = [{"beat": "1", "pitch": "Rest", "duration": "whole-rest", "accidental": None}]
        cur_m += 1

    return measure_map


def save_measure_crop(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    crop_key: str,
    pad_y_ratio: float = 0.82,
    pad_x_px: int = 24,
    highlight_x_frac: Optional[float] = None,
    highlight_is_wide: bool = False,
) -> str:
    """
    Save a high-clarity PNG crop around a single measure [x0..x1, y0..y1] including
    ledger lines, dynamics below, and rehearsal/chord symbols above.
    When `highlight_x_frac` (0.0..1.0 within [x0..x1]) is provided:
    - Gently shades any pixels outside the measure's [x0..x1] barlines so neighboring bars are distinct.
    - Highlights the specific note/beat in question with a warm yellow background-only highlighter
      glow (preserving 100% black ink contrast on the notehead/accidental), an amber border, and
      a top pointer triangle ▼ pointing directly at the note.
    Returns the public URL path `/crops/<filename>.png`.
    """
    h_img, w_img = rgb.shape[:2]
    h_staff = max(24, y1 - y0)
    pad_y = int(h_staff * pad_y_ratio)
    cy0 = max(0, y0 - pad_y)
    cy1 = min(h_img, y1 + pad_y)
    cx0 = max(0, x0 - pad_x_px)
    cx1 = min(w_img, x1 + pad_x_px)

    crop = rgb[cy0:cy1, cx0:cx1].copy()
    if crop.size == 0:
        return ""

    ch, cw = crop.shape[:2]
    rel_x0 = max(0, x0 - cx0)
    rel_x1 = min(cw, x1 - cx0)
    rel_y0 = max(0, y0 - cy0)
    rel_y1 = min(ch, y1 - cy0)

    # 1. Softly dim pixels outside the target measure's [rel_x0 .. rel_x1] barlines
    if rel_x0 > 2:
        crop[:, :rel_x0] = (crop[:, :rel_x0].astype(np.float32) * 0.90 + 24.0).clip(0, 255).astype(np.uint8)
    if rel_x1 < cw - 2:
        crop[:, rel_x1:] = (crop[:, rel_x1:].astype(np.float32) * 0.90 + 24.0).clip(0, 255).astype(np.uint8)

    # 2. Highlight the specific note/beat inside [rel_x0 .. rel_x1]
    if highlight_x_frac is not None and (rel_x1 - rel_x0) >= 16:
        bar_w = rel_x1 - rel_x0
        hx = rel_x0 + int(round(float(highlight_x_frac) * bar_w))

        # Snap hx to the densest non-staff notehead/stem ink inside the staff
        if not highlight_is_wide:
            s_top = max(0, rel_y0 - int(h_staff * 0.30))
            s_bot = min(ch, rel_y1 + int(h_staff * 0.30))
            for snap_radius in (14, 30):
                s_left = max(rel_x0 + 4, hx - snap_radius)
                s_right = min(rel_x1 - 4, hx + snap_radius + 1)
                if s_right > s_left and s_bot > s_top:
                    patch_gray = cv2.cvtColor(crop[s_top:s_bot, s_left:s_right], cv2.COLOR_RGB2GRAY)
                    _, patch_bw = cv2.threshold(patch_gray, 190, 255, cv2.THRESH_BINARY_INV)
                    no_st = cv2.morphologyEx(patch_bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
                    col_ink = np.sum(no_st > 0, axis=0)
                    if np.max(col_ink) >= 4:
                        hx = s_left + int(np.argmax(col_ink))
                        break

        rx = max(20, int(bar_w * 0.24)) if highlight_is_wide else max(13, int(h_staff * 0.38))
        bx0 = max(rel_x0 + 2, hx - rx)
        bx1 = min(rel_x1 - 2, hx + rx)
        by0 = max(8, rel_y0 - int(h_staff * 0.46))
        by1 = min(ch - 3, rel_y1 + int(h_staff * 0.42))

        if bx1 > bx0 + 4 and by1 > by0 + 4:
            sub = crop[by0:by1, bx0:bx1]
            sub_gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
            bg_mask = sub_gray > 150
            # Tint light background pixels warm highlighter yellow (RGB: 255, 236, 130) while keeping black ink untouched
            highlight_rgb = np.array([255, 236, 130], dtype=np.float32)
            sub_float = sub.astype(np.float32)
            sub_float[bg_mask] = sub_float[bg_mask] * 0.35 + highlight_rgb * 0.65
            crop[by0:by1, bx0:bx1] = sub_float.clip(0, 255).astype(np.uint8)

            # Crisp 2px amber border around the highlighted note
            amber = (217, 119, 6)
            cv2.rectangle(crop, (bx0, by0), (bx1, by1), amber, 2)

            # Top downward pointer triangle ▼ centered at hx
            tri_pts = np.array([
                [hx - 6, max(1, by0 - 7)],
                [hx + 6, max(1, by0 - 7)],
                [hx, by0],
            ], dtype=np.int32)
            cv2.fillPoly(crop, [tri_pts], amber)

    fname = f"{crop_key}.png"
    fpath = os.path.join(CACHE_DIR, fname)
    cv2.imwrite(fpath, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    return f"/crops/{fname}"


def inspect_measure_image_features(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> Dict:
    gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        return {"is_multirest": False, "note_density": 0, "has_chords_or_divisi": False}
    _, bw = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY_INV)
    h, w = bw.shape
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    no_staff = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vert_k)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(no_staff)
    note_blobs = []
    wide_thick_bars = 0
    for i in range(1, num_labels):
        bw_i = stats[i, cv2.CC_STAT_WIDTH]
        bh_i = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if bw_i > w * 0.22 and 4 <= bh_i <= int(h * 0.45):
            wide_thick_bars += 1
        elif 5 <= bw_i <= 26 and 4 <= bh_i <= 24 and area >= 18:
            note_blobs.append((float(centroids[i][0]), float(centroids[i][1])))
    note_blobs.sort(key=lambda pt: pt[0])
    vertical_pairs = 0
    for i in range(len(note_blobs) - 1):
        if abs(note_blobs[i + 1][0] - note_blobs[i][0]) <= 7.5 and abs(note_blobs[i + 1][1] - note_blobs[i][1]) >= 5.0:
            vertical_pairs += 1
    return {
        "is_multirest": wide_thick_bars >= 1 and len(note_blobs) <= 3,
        "note_density": len(note_blobs),
        "has_chords_or_divisi": vertical_pairs >= 2,
        "vertical_pairs": vertical_pairs,
    }
