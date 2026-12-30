"""
Stage 4: Sibelius- & Logic-Compatible Full-Score MusicXML (.musicxml) Exporter.
Outputs each instrument (including split combined parts like 'Alto Sax 1-2' -> 2 staves)
onto its own independent stave in standard orchestral/band score order, incorporating
all user reviews, cross-part consensus fixes, and inline beat/pitch tweaks.
"""

from __future__ import annotations
import os
import re
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import List, Dict, Optional


DURATION_TO_XML = {
    "16th": ("16th", 1, False),
    "16th-rest": ("16th", 1, True),
    "16th-group": ("quarter", 4, False),
    "8th": ("eighth", 2, False),
    "8th-rest": ("eighth", 2, True),
    "dotted-8th": ("eighth", 3, False),
    "dotted-8th-rest": ("eighth", 3, True),
    "8th-pair": ("quarter", 4, False),
    "8th+16th-pair": ("quarter", 4, False),
    "8th-tied": ("eighth", 2, False),
    "quarter": ("quarter", 4, False),
    "quarter-rest": ("quarter", 4, True),
    "dotted-quarter": ("quarter", 6, False),
    "dotted-quarter-rest": ("quarter", 6, True),
    "half": ("half", 8, False),
    "half-rest": ("half", 8, True),
    "dotted-half": ("half", 12, False),
    "dotted-half-rest": ("half", 12, True),
    "whole": ("whole", 16, False),
    "whole-rest": ("whole", 16, True),
}


from .reconciler import concert_key_to_fifths


FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]
SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]


def parse_pitch_xml(pitch_str: str, written_fifths: int = 0) -> Optional[Dict]:
    """
    Parse a pitch string like 'D5' (follows key signature) or 'F♯5' / 'E♮5' (explicit accidental)
    into step, alter, octave, and optional printed accidental.
    """
    if not pitch_str or "rest" in pitch_str.lower() or "cue" in pitch_str.lower():
        return None
    m = re.search(r"([A-G])([♯♭♮#b]?)(\d)?", pitch_str)
    if not m:
        return None
    step = m.group(1)
    acc = m.group(2)
    octv = int(m.group(3)) if m.group(3) else 4
    alter = 0
    acc_name = None
    if acc in ("♯", "#"):
        alter = 1
        acc_name = "sharp"
    elif acc in ("♭", "b"):
        alter = -1
        acc_name = "flat"
    elif acc == "♮":
        alter = 0
        acc_name = "natural"
    else:
        # No explicit accidental symbol in label -> apply the part's written key signature automatically!
        if written_fifths < 0 and step in FLAT_ORDER[: abs(written_fifths)]:
            alter = -1
        elif written_fifths > 0 and step in SHARP_ORDER[:written_fifths]:
            alter = 1
    return {"step": step, "alter": alter, "octave": octv, "accidental": acc_name}


def generate_score_musicxml(session: Dict, output_path: Optional[str] = None) -> str:
    """
    Generate a clean, well-formed MusicXML 4.0 score-partwise document from the session state.
    """
    structure = session.get("structure", {})
    title = structure.get("title", "Reconstructed Ensemble Score")
    composer = structure.get("composer", "")
    tempo_str = structure.get("tempo", "Moderato ♩ = 120")
    time_sig = structure.get("time_signature", "4/4")
    total_measures = int(structure.get("total_measures", 32))
    rehearsal_map = {int(r["measure"]): r["label"] for r in structure.get("rehearsal_marks", [])}

    # Parse time signature
    ts_match = re.search(r"(\d+)\s*/\s*(\d+)", time_sig)
    beats_num = int(ts_match.group(1)) if ts_match else 4
    beat_type = int(ts_match.group(2)) if ts_match else 4
    divisions = 4  # 4 divisions per quarter note
    measure_divisions = int(beats_num * (4 / beat_type) * divisions)

    # Collect unique split staves across all non-duplicate part pages in standard score order.
    # Concatenate multi-page parts sequentially (p.1 -> m.1..N, p.2 -> m.N+1..M) instead of overwriting m.1!
    # Also guard against un-flagged duplicate part copies (a second part_page_num == 1 for the same abbr).
    from collections import Counter
    staves: List[Dict] = []
    seen_stave_ids = set()
    part_measures_by_abbr: Dict[str, Dict[int, List[Dict]]] = {}
    part_ts_by_abbr: Dict[str, Dict[int, str]] = {}
    page_measure_offset: Dict[int, int] = {}
    skip_duplicate_copy_abbrs: set = set()
    last_seen_abbr: Optional[str] = None

    for p in session.get("pages", []):
        if p.get("page_type") != "part" or p.get("is_duplicate"):
            continue
        abbr = p["abbr"]
        pnum = int(p.get("page_number", 0))
        ppnum = int(p.get("part_page_num", 1))

        # If we encounter a fresh page 1 for an instrument we already collected, treat this copy as a duplicate
        if ppnum == 1 and abbr in part_measures_by_abbr and len(part_measures_by_abbr[abbr]) > 0:
            skip_duplicate_copy_abbrs.add(abbr)
            last_seen_abbr = abbr
            continue
        if abbr in skip_duplicate_copy_abbrs and last_seen_abbr == abbr:
            continue
        if abbr != last_seen_abbr:
            skip_duplicate_copy_abbrs.discard(abbr)
        last_seen_abbr = abbr

        if p.get("extracted_measures"):
            if abbr not in part_measures_by_abbr:
                part_measures_by_abbr[abbr] = {}
                part_ts_by_abbr[abbr] = {}
            is_global_numbered = bool(p.get("has_global_measure_numbers"))
            offset = 0 if is_global_numbered else (max(part_measures_by_abbr[abbr].keys(), default=0))
            page_measure_offset[pnum] = offset
            page_ts_map = p.get("measure_time_sigs") or {}
            for k_m in sorted(int(k) for k in p["extracted_measures"].keys()):
                v_beats = p["extracted_measures"].get(k_m) or p["extracted_measures"].get(str(k_m))
                global_m = k_m if is_global_numbered else (offset + k_m)
                part_measures_by_abbr[abbr][global_m] = v_beats
                ts_here = page_ts_map.get(k_m) or page_ts_map.get(str(k_m))
                if ts_here:
                    part_ts_by_abbr[abbr][global_m] = ts_here

        for st in p.get("split_staves", []):
            sid = st["stave_id"]
            if sid not in seen_stave_ids:
                seen_stave_ids.add(sid)
                staves.append({
                    **st,
                    "source_abbr": abbr,
                    "unpitched": p.get("family") == "Percussion" and ("Drums" in abbr or "Perc." in abbr),
                })

    if part_measures_by_abbr:
        sorted_maxes = sorted(max(m_dict.keys()) for m_dict in part_measures_by_abbr.values() if m_dict)
        if sorted_maxes:
            # Use 85th-percentile max measure number so a single runaway part can't double the score length
            p85 = sorted_maxes[min(len(sorted_maxes) - 1, int(len(sorted_maxes) * 0.85))]
            total_measures = max(total_measures, p85)

    # Build ONE global ensemble-consensus meter map so stray single-part Audiveris misreads
    # never inject dozens of conflicting time signatures across parts.
    # Optional manual override: structure["meter_map"] = {1: "4/4", 42: "5/8", ...}
    global_meter_map: Dict[int, str] = {}
    manual_meter_map = structure.get("meter_map")
    if isinstance(manual_meter_map, dict) and manual_meter_map:
        for k_m, v_ts in manual_meter_map.items():
            global_meter_map[int(k_m)] = str(v_ts)
    else:
        num_parts = max(1, len(part_ts_by_abbr))
        min_votes = max(3, int(num_parts * 0.25))
        prev_consensus = f"{beats_num}/{beat_type}"
        for m_num in range(2, total_measures + 1):
            # Count parts that explicitly transition to a new meter at m_num
            votes: Counter = Counter()
            for p_ts in part_ts_by_abbr.values():
                t_here = p_ts.get(m_num)
                t_prev = p_ts.get(m_num - 1)
                if t_here and t_here != t_prev and t_here != prev_consensus:
                    votes[t_here] += 1
            if votes:
                top_ts, cnt = votes.most_common(1)[0]
                if cnt >= min_votes:
                    global_meter_map[m_num] = top_ts
                    prev_consensus = top_ts

    staves.sort(key=lambda s: (s.get("score_order", 500), s["name"]))

    # Index issues by (source_abbr, global_measure) so user fixes & tweaks are written into the XML measures
    issue_overrides: Dict[tuple, Dict] = {}
    for iss in session.get("issues", []):
        p_off = page_measure_offset.get(int(iss.get("page_number", 0)), 0)
        issue_overrides[(iss["abbr"], p_off + int(iss["measure"]))] = iss

    root = ET.Element("score-partwise", version="4.0")

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = title

    ident = ET.SubElement(root, "identification")
    if composer:
        creator = ET.SubElement(ident, "creator", type="composer")
        creator.text = composer
    encoding = ET.SubElement(ident, "encoding")
    ET.SubElement(encoding, "software").text = "Parts to XML (Offline Ensemble OMR Reconstructor)"

    part_list = ET.SubElement(root, "part-list")
    for idx, st in enumerate(staves, start=1):
        pid = f"P{idx}"
        st["xml_part_id"] = pid
        sp = ET.SubElement(part_list, "score-part", id=pid)
        ET.SubElement(sp, "part-name").text = st["name"]
        ET.SubElement(sp, "part-abbreviation").text = st["abbr"]

    # Determine concert fifths from structure (supports D♭, A♭, E♭, B♭, F, C, G, D, A, E...)
    concert_fifths = concert_key_to_fifths(structure.get("concert_key", ""))

    # Build <part> elements
    for st_idx, st in enumerate(staves):
        part_el = ET.SubElement(root, "part", id=st["xml_part_id"])
        st_num_in_group = 2 if (st["abbr"].endswith(" 2") or st["abbr"].endswith(" 3") or st["abbr"].endswith(" 4")) else 1
        trans_c = int(st.get("transpose_chromatic", 0))
        fifth_offset = 2 if trans_c in (-2, -14) else (3 if trans_c in (-9, -21, 3) else (1 if trans_c == -7 else 0))
        written_fifths = max(-7, min(7, concert_fifths + fifth_offset))

        cur_beats_num = beats_num
        cur_beat_type = beat_type
        cur_measure_divs = measure_divisions

        for m_num in range(1, total_measures + 1):
            m_el = ET.SubElement(part_el, "measure", number=str(m_num))

            # Apply unified global ensemble meter map across every part
            ts_here = global_meter_map.get(m_num)
            ts_changed = False
            if ts_here:
                ts_m2 = re.search(r"(\d+)\s*/\s*(\d+)", ts_here)
                if ts_m2:
                    nb, nbt = int(ts_m2.group(1)), int(ts_m2.group(2))
                    if nb > 0 and nbt > 0 and (nb != cur_beats_num or nbt != cur_beat_type):
                        cur_beats_num, cur_beat_type = nb, nbt
                        cur_measure_divs = max(1, int(round(cur_beats_num * (4.0 / cur_beat_type) * divisions)))
                        ts_changed = True

            if m_num == 1:
                attrs = ET.SubElement(m_el, "attributes")
                ET.SubElement(attrs, "divisions").text = str(divisions)

                key_el = ET.SubElement(attrs, "key")
                ET.SubElement(key_el, "fifths").text = str(written_fifths)

                time_el = ET.SubElement(attrs, "time")
                ET.SubElement(time_el, "beats").text = str(cur_beats_num)
                ET.SubElement(time_el, "beat-type").text = str(cur_beat_type)

                clef_el = ET.SubElement(attrs, "clef")
                clef_name = st.get("clef", "Treble")
                if clef_name == "Bass":
                    ET.SubElement(clef_el, "sign").text = "F"
                    ET.SubElement(clef_el, "line").text = "4"
                elif clef_name == "Alto":
                    ET.SubElement(clef_el, "sign").text = "C"
                    ET.SubElement(clef_el, "line").text = "3"
                elif clef_name == "Percussion":
                    ET.SubElement(clef_el, "sign").text = "percussion"
                    ET.SubElement(clef_el, "line").text = "2"
                else:
                    ET.SubElement(clef_el, "sign").text = "G"
                    ET.SubElement(clef_el, "line").text = "2"

                if trans_c != 0:
                    tr_el = ET.SubElement(attrs, "transpose")
                    ET.SubElement(tr_el, "diatonic").text = str(st.get("transpose_diatonic", 0))
                    ET.SubElement(tr_el, "chromatic").text = str(trans_c)

                if st_idx == 0:
                    dir_el = ET.SubElement(m_el, "direction", placement="above")
                    dt_el = ET.SubElement(dir_el, "direction-type")
                    ET.SubElement(dt_el, "words", {"font-weight": "bold"}).text = tempo_str
                    bpm_m = re.search(r"=\s*(\d{2,3})", tempo_str)
                    if bpm_m:
                        ET.SubElement(dir_el, "sound", tempo=bpm_m.group(1))
            elif ts_changed:
                attrs = ET.SubElement(m_el, "attributes")
                time_el = ET.SubElement(attrs, "time")
                ET.SubElement(time_el, "beats").text = str(cur_beats_num)
                ET.SubElement(time_el, "beat-type").text = str(cur_beat_type)

            # Add rehearsal mark on top stave
            if st_idx == 0 and m_num in rehearsal_map:
                dir_el = ET.SubElement(m_el, "direction", placement="above")
                dt_el = ET.SubElement(dir_el, "direction-type")
                reh_el = ET.SubElement(dt_el, "rehearsal", enclosure="square")
                reh_el.text = str(rehearsal_map[m_num])

            # Check if there is a reviewed/tweaked issue at (source_abbr, m_num), else use OMR extracted measure notes!
            ovr = issue_overrides.get((st["source_abbr"], m_num))
            active_beats = (
                ovr["beats"]
                if (ovr and ovr.get("beats"))
                else part_measures_by_abbr.get(st["source_abbr"], {}).get(m_num)
            )

            if active_beats:
                used_divs = 0
                is_single_whole_rest = (
                    len(active_beats) == 1
                    and ("rest" in str(active_beats[0].get("pitch", "")).lower() or "rest" in str(active_beats[0].get("duration", "")).lower())
                )
                if is_single_whole_rest:
                    note_el = ET.SubElement(m_el, "note")
                    ET.SubElement(note_el, "rest", measure="yes")
                    ET.SubElement(note_el, "duration").text = str(cur_measure_divs)
                else:
                    for b_item in active_beats:
                        raw_p = str(b_item.get("pitch", "Rest"))
                        # If divisi pitch "D5 / B♭4 (div.)", pick top note for Stave 1 and bottom note for Stave 2
                        if "/" in raw_p:
                            parts_p = [x.strip() for x in raw_p.split("/")]
                            raw_p = parts_p[0] if st_num_in_group == 1 else parts_p[-1]
                        dur_key = str(b_item.get("duration", "quarter"))
                        xml_type, d_val, is_rest = DURATION_TO_XML.get(dur_key, ("quarter", 4, False))
                        if b_item.get("quarter_length") is not None:
                            d_val = max(1, int(round(float(b_item["quarter_length"]) * divisions)))
                        p_info = parse_pitch_xml(raw_p, written_fifths=written_fifths)

                        note_el = ET.SubElement(m_el, "note")
                        if is_rest or p_info is None:
                            ET.SubElement(note_el, "rest")
                        elif st.get("unpitched"):
                            unp_el = ET.SubElement(note_el, "unpitched")
                            ET.SubElement(unp_el, "display-step").text = p_info["step"]
                            ET.SubElement(unp_el, "display-octave").text = str(p_info["octave"])
                        else:
                            pitch_el = ET.SubElement(note_el, "pitch")
                            ET.SubElement(pitch_el, "step").text = p_info["step"]
                            if p_info["alter"] != 0:
                                ET.SubElement(pitch_el, "alter").text = str(p_info["alter"])
                            ET.SubElement(pitch_el, "octave").text = str(p_info["octave"])

                        ET.SubElement(note_el, "duration").text = str(d_val)
                        ET.SubElement(note_el, "type").text = xml_type
                        if dur_key.startswith("dotted-") or d_val in (3, 6, 12):
                            ET.SubElement(note_el, "dot")
                        if p_info and p_info.get("accidental") and not st.get("unpitched"):
                            ET.SubElement(note_el, "accidental").text = p_info["accidental"]
                        used_divs += d_val

                    # Pad remaining divisions in measure if needed
                    if used_divs < cur_measure_divs:
                        rem = cur_measure_divs - used_divs
                        note_el = ET.SubElement(m_el, "note")
                        ET.SubElement(note_el, "rest")
                        ET.SubElement(note_el, "duration").text = str(rem)
                        ET.SubElement(note_el, "type").text = "quarter" if rem <= 4 else "half"
            else:
                note_el = ET.SubElement(m_el, "note")
                ET.SubElement(note_el, "rest", measure="yes")
                ET.SubElement(note_el, "duration").text = str(cur_measure_divs)

    raw_xml = ET.tostring(root, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(pretty_xml)

    return pretty_xml
