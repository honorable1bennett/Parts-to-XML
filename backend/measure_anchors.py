"""
Rehearsal-Number & System-Start Measure Anchor Alignment (v2.0).

Detects printed system-start measure numbers (left margin above each staff) and
boxed rehearsal measure numbers (above each staff system) directly from each PDF
part page, filters them to a consistent monotonic sequence, and piecewise-aligns
Audiveris's extracted measures onto their true global measure numbers.

This prevents a single dropped/hallucinated barline or collapsed multi-measure rest
from shifting the rest of an instrument part out of vertical sync with the ensemble.
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple
import pymupdf

from .pdf_classifier import vision_ocr_clip


def detect_page_measure_anchors(
    page: pymupdf.Page,
    rgb_shape: Tuple[int, int],
    systems: List[Dict],
    min_expected_measure: int = 1,
) -> List[Dict]:
    """
    Scan the clean white strip directly above each detected staff system to extract
    printed system-start measure numbers (x < 0.08) and boxed rehearsal numbers (x >= 0.08).
    Returns a monotonically increasing list of anchors:
      [{"sys_idx": int, "x_frac": float, "measure": int, "is_sys_start": bool}, ...]
    """
    if not systems:
        return []

    h_img, _w_img = rgb_shape[:2]
    pr = page.rect
    raw_candidates: List[Dict] = []

    for s_idx, sys_obj in enumerate(systems):
        y0_px, y1_px = sys_obj["y0"], sys_obj["y1"]
        hs = max(20, y1_px - y0_px)
        sy0 = max(0.0, (y0_px - hs * 1.48) / h_img * pr.height)
        sy1 = max(sy0 + 4.0, (y0_px - hs * 0.10) / h_img * pr.height)
        if sy1 <= sy0 + 2.0:
            continue

        strip = pymupdf.Rect(0, sy0, pr.width, sy1)
        items = vision_ocr_clip(page, strip, dpi=220)

        sys_cands: List[Dict] = []
        for it in items:
            t = it["text"].strip().strip("[]()")
            if not re.fullmatch(r"\d{1,3}", t):
                continue
            val = int(t)
            x_f = float(it["x"])
            # Ignore page numbers in far top-right corner of system 0, and tiny tuplet/rest digits (1..3)
            if s_idx == 0 and x_f > 0.88:
                continue
            if val < max(4, min_expected_measure) or val > 450:
                continue
            # Ignore multi-measure rest counts (typically 2..8 sitting mid-bar) unless they are at sys-start
            # or fit a strictly increasing sequence with surrounding anchors
            sys_cands.append({
                "sys_idx": s_idx,
                "x_frac": round(x_f, 4),
                "measure": val,
                "is_sys_start": x_f < 0.08,
            })

        # Sort left-to-right within each system
        sys_cands.sort(key=lambda c: c["x_frac"])
        raw_candidates.extend(sys_cands)

    if not raw_candidates:
        return []

    # Filter to the Longest Strictly Increasing Subsequence (by measure number)
    # with plausible spacing between systems (1..25 measures per system jump, or >=1 within same system).
    n = len(raw_candidates)
    dp = [1] * n
    parent = [-1] * n
    for i in range(n):
        ci = raw_candidates[i]
        for j in range(i):
            cj = raw_candidates[j]
            dm = ci["measure"] - cj["measure"]
            ds = ci["sys_idx"] - cj["sys_idx"]
            if dm <= 0:
                continue
            if ds == 0:
                # Same system: must be further right and at least 1 measure ahead, at most 12
                if ci["x_frac"] <= cj["x_frac"] + 0.04 or dm > 12:
                    continue
            else:
                # Later system: plausible jump is at least ds measures and at most 24 * ds (accounting for multi-rests)
                if dm < ds or dm > 24 * ds:
                    continue
            # Prefer anchors that are system-start numbers slightly (+0.1 tie-break via weight)
            if dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                parent[i] = j

    best_end = max(range(n), key=lambda i: dp[i])
    seq: List[Dict] = []
    cur = best_end
    while cur != -1:
        seq.append(raw_candidates[cur])
        cur = parent[cur]
    seq.reverse()

    # Require at least 2 mutually consistent anchors to trust page anchor alignment
    if len(seq) < 2:
        return []
    return seq


def map_anchors_to_raw_indices(
    anchors: List[Dict],
    raw_layout: List[Dict],
    num_pdf_systems: int,
) -> List[Tuple[int, int]]:
    """
    Map each visual anchor (sys_idx, x_frac, measure) onto the closest Audiveris
    raw measure index `raw_idx` (0-based) using `raw_layout`.
    Returns sorted, strictly increasing pairs: [(raw_idx, true_measure_num), ...]
    """
    if not anchors or not raw_layout:
        return []

    max_mxl_sys = max((b.get("sys_idx", 0) for b in raw_layout), default=0)

    # Group raw_layout indices by MXL system index
    by_mxl_sys: Dict[int, List[int]] = {}
    for idx, box in enumerate(raw_layout):
        by_mxl_sys.setdefault(box.get("sys_idx", 0), []).append(idx)

    mapped: List[Tuple[int, int]] = []
    for anc in anchors:
        pdf_s = anc["sys_idx"]
        if num_pdf_systems > 1 and max_mxl_sys > 0:
            mxl_s = min(max_mxl_sys, max(0, int(round(pdf_s * max_mxl_sys / (num_pdf_systems - 1)))))
        else:
            mxl_s = min(max_mxl_sys, max(0, pdf_s))

        sys_indices = by_mxl_sys.get(mxl_s)
        if not sys_indices:
            continue

        if anc["is_sys_start"]:
            raw_idx = sys_indices[0]
        else:
            # Find the measure in this system whose x0_frac is closest to anc["x_frac"]
            raw_idx = min(sys_indices, key=lambda ri: abs(raw_layout[ri].get("x0_frac", 0.0) - anc["x_frac"]))

        mapped.append((raw_idx, anc["measure"]))

    # Enforce strict monotonicity on BOTH raw_idx and true_measure_num
    cleaned: List[Tuple[int, int]] = []
    for ri, tm in sorted(mapped, key=lambda x: x[0]):
        if not cleaned:
            cleaned.append((ri, tm))
        else:
            prev_ri, prev_tm = cleaned[-1]
            if ri > prev_ri and tm > prev_tm:
                cleaned.append((ri, tm))
    return cleaned


def align_measures_to_global_anchors(
    raw_beats_list: List[List[Dict]],
    raw_layout: List[Dict],
    raw_ts_list: List[Optional[str]],
    anchor_pairs: List[Tuple[int, int]],
    part_page_num: int = 1,
    default_target_ql: float = 4.0,
) -> Tuple[Dict[int, List[Dict]], Dict[int, Dict], Dict[int, str]]:
    """
    Piecewise-align Audiveris's per-page measures onto their TRUE global measure numbers
    using `anchor_pairs = [(raw_idx, true_measure_num), ...]`.

    - Between anchors (raw_a -> M_a) and (raw_b -> M_b):
      * If Audiveris has fewer bars than (M_b - M_a), expands full-bar rests first (multi-measure rests!),
        or pads missing bar(s) right before M_b so M_b snaps into exact vertical sync.
      * If Audiveris has more bars than (M_b - M_a), trims excess phantom bar(s) right before M_b.
    - Before the first anchor:
      * On page 1 (`part_page_num == 1`), anchors (0 -> 1) automatically so m.1..M_first align cleanly!
      * On continuation pages (`part_page_num > 1`), counts backwards from the first anchor (`M_first - raw_first`).
    """
    n_raw = len(raw_beats_list)
    if n_raw == 0 or not anchor_pairs:
        return {}, {}, {}

    def _is_rest_bar(beats: List[Dict]) -> bool:
        return (not beats) or all("rest" in str(b.get("pitch", "")).lower() for b in beats)

    def _make_rest_bar(ql: float) -> List[Dict]:
        return [{"beat": "1", "pitch": "Rest", "duration": "whole-rest", "quarter_length": ql, "accidental": None, "alter": 0, "x_frac": 0.5}]

    # Build full anchor list including page start
    anchors = list(anchor_pairs)
    first_ri, first_m = anchors[0]
    if part_page_num == 1 and first_ri > 0 and first_m > 1:
        anchors.insert(0, (0, 1))
    elif first_ri > 0:
        inferred_start_m = max(1, first_m - first_ri)
        anchors.insert(0, (0, inferred_start_m))

    global_beats: Dict[int, List[Dict]] = {}
    global_layout: Dict[int, Dict] = {}
    global_ts: Dict[int, str] = {}

    # 1. Process every segment [a_ri .. b_ri) -> [a_m .. b_m)
    for seg_i in range(len(anchors) - 1):
        a_ri, a_m = anchors[seg_i]
        b_ri, b_m = anchors[seg_i + 1]
        n_seg_raw = b_ri - a_ri
        n_seg_true = b_m - a_m
        if n_seg_true <= 0:
            continue

        seg_raw_indices = list(range(a_ri, b_ri))

        if n_seg_raw == n_seg_true:
            for k, ri in enumerate(seg_raw_indices):
                gm = a_m + k
                global_beats[gm] = raw_beats_list[ri]
                if ri < len(raw_layout):
                    global_layout[gm] = raw_layout[ri]
                if ri < len(raw_ts_list) and raw_ts_list[ri]:
                    global_ts[gm] = raw_ts_list[ri]
        elif n_seg_raw < n_seg_true:
            # Missing bars (e.g., collapsed multi-measure rest or dropped barline)
            missing = n_seg_true - n_seg_raw
            rest_positions = [k for k, ri in enumerate(seg_raw_indices) if _is_rest_bar(raw_beats_list[ri])]
            expanded: List[Tuple[Optional[int], List[Dict]]] = []
            if rest_positions:
                # Distribute missing bars onto the rest bar(s) in this segment (expands multi-rests!)
                per_rest = missing // len(rest_positions)
                rem = missing % len(rest_positions)
                rest_set = set(rest_positions)
                for k, ri in enumerate(seg_raw_indices):
                    expanded.append((ri, raw_beats_list[ri]))
                    if k in rest_set:
                        extra = per_rest + (1 if rem > 0 else 0)
                        if rem > 0:
                            rem -= 1
                        for _ in range(extra):
                            expanded.append((ri, _make_rest_bar(default_target_ql)))
            else:
                for ri in seg_raw_indices:
                    expanded.append((ri, raw_beats_list[ri]))
                last_ri = seg_raw_indices[-1] if seg_raw_indices else a_ri
                for _ in range(missing):
                    expanded.append((last_ri, _make_rest_bar(default_target_ql)))

            for k, (ri, beats) in enumerate(expanded[:n_seg_true]):
                gm = a_m + k
                global_beats[gm] = beats
                if ri is not None and ri < len(raw_layout):
                    global_layout[gm] = raw_layout[ri]
                if ri is not None and ri < len(raw_ts_list) and raw_ts_list[ri]:
                    global_ts[gm] = raw_ts_list[ri]
        else:
            # Too many raw bars (hallucinated extra barline): keep first n_seg_true bars
            for k in range(n_seg_true):
                ri = seg_raw_indices[k]
                gm = a_m + k
                global_beats[gm] = raw_beats_list[ri]
                if ri < len(raw_layout):
                    global_layout[gm] = raw_layout[ri]
                if ri < len(raw_ts_list) and raw_ts_list[ri]:
                    global_ts[gm] = raw_ts_list[ri]

    # 2. Process tail from last anchor [last_ri .. n_raw) sequentially starting at last_m
    last_ri, last_m = anchors[-1]
    for k, ri in enumerate(range(last_ri, n_raw)):
        gm = last_m + k
        global_beats[gm] = raw_beats_list[ri]
        if ri < len(raw_layout):
            global_layout[gm] = raw_layout[ri]
        if ri < len(raw_ts_list) and raw_ts_list[ri]:
            global_ts[gm] = raw_ts_list[ri]

    return global_beats, global_layout, global_ts
