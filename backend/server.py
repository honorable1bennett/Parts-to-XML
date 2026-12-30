"""
FastAPI Streaming Backend for Parts-to-XML Desktop App.
Streams PDF page classification, real measure crop extraction, and ensemble
reconciliation events via Server-Sent Events (SSE) while allowing live human
reviews and concert-pitch confidence propagation.
"""

from __future__ import annotations
import os
import re
import json
import time
import glob
import asyncio
from typing import Dict, List, Optional
import pymupdf
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from pydantic import BaseModel

from .pdf_classifier import classify_pdf_page
from .instruments import parse_part_header
from .omr_engine import CACHE_DIR
from .reconciler import (
    build_global_structure,
    generate_page_issues,
    concert_to_written_pitch,
    written_to_concert_pitch,
)
from .xml_exporter import generate_score_musicxml


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(WORKSPACE_DIR, "frontend")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIR, exist_ok=True)

app = FastAPI(title="Parts to XML — Ensemble OMR & Score Reconstructor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/crops", StaticFiles(directory=CACHE_DIR), name="crops")

# Active in-memory session state
CURRENT_SESSION: Dict = {
    "pdf_name": None,
    "engine_mode": "engraved",  # 'engraved' or 'manuscript'
    "threshold": 90,
    "status": "idle",
    "processed_pages": 0,
    "total_pages": 0,
    "structure": {},
    "pages": [],
    "issues": [],
}


class ResolveIssueRequest(BaseModel):
    issue_id: str
    action_id: str
    concert_pitch: Optional[str] = None
    custom_label: Optional[str] = None
    threshold: int = 90


class TweakIssueRequest(BaseModel):
    issue_id: str
    operation: str  # 'slide_left', 'slide_right', 'insert_rest', 'delete_beat', 'set_multirest', 'set_beat_pitch', 'set_beat_duration', 'set_beat_accidental', 'shift_octave'
    beat_index: Optional[int] = 0
    value: Optional[str] = None
    multirest_count: Optional[int] = None
    threshold: int = 90


class UndoIssueRequest(BaseModel):
    issue_id: str


class UpdatePageRosterRequest(BaseModel):
    page_number: int
    is_duplicate: Optional[bool] = None
    part_name: Optional[str] = None
    abbr: Optional[str] = None
    key_label: Optional[str] = None


class UpdateMeterMapRequest(BaseModel):
    meter_map_text: str


def _parse_meter_map_text(text: str) -> Dict[int, str]:
    """
    Parse human-readable global meter map entries such as:
      "1-41: 4/4, 42: 5/8, 43-44: 3/4, 45: 2/4, 46: 3/8, 47: 2/4, 48-54: 4/4"
    or:
      "mm1-41 4/4, 42 5/8, 43-44 3/4"
    Returns a sorted dict mapping measure_number -> "beats/beat-type".
    """
    result: Dict[int, str] = {}
    if not text or not text.strip():
        return result
    # Match optional 'mm'/'m.', start measure, optional '-end', separator, and 'N/D' time sig
    pattern = re.compile(
        r"(?:mm?\.?\s*)?(\d+)(?:\s*[-–]\s*\d+)?\s*[:=\s]+\s*(\d+\s*/\s*\d+)",
        re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        start_m = int(m.group(1))
        ts = re.sub(r"\s+", "", m.group(2))
        if start_m >= 1:
            result[start_m] = ts
    return dict(sorted(result.items()))


@app.get("/api/files")
def list_workspace_pdfs():
    """Return all PDF files in the workspace folder."""
    pdfs = sorted(glob.glob(os.path.join(WORKSPACE_DIR, "*.[pP][dD][fF]")))
    result = []
    for p in pdfs:
        fname = os.path.basename(p)
        size_mb = round(os.path.getsize(p) / (1024 * 1024), 2)
        try:
            doc = pymupdf.open(p)
            pages = len(doc)
        except Exception:
            pages = 0
        result.append({
            "filename": fname,
            "size_mb": size_mb,
            "pages": pages,
            "recommended_mode": "manuscript" if "boogie" in fname.lower() else "engraved",
        })
    return {"files": result}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Save an uploaded PDF into the workspace directory."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")
    safe_name = os.path.basename(file.filename)
    dest = os.path.join(WORKSPACE_DIR, safe_name)
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    return {"filename": safe_name, "status": "uploaded"}


@app.get("/api/session")
def get_current_session():
    return CURRENT_SESSION


@app.get("/api/stream")
async def stream_pdf_pipeline(
    filename: str = Query(...),
    engine_mode: str = Query("engraved"),
    threshold: int = Query(90),
):
    """
    Server-Sent Events (SSE) endpoint that runs the pipeline on `filename`
    and streams each page's Part Roster classification, global structure,
    and extracted Issue Queue rows with real PDF measure crops in real time!
    """
    pdf_path = os.path.join(WORKSPACE_DIR, os.path.basename(filename))
    if not os.path.exists(pdf_path):
        raise HTTPException(404, f"PDF not found: {filename}")

    async def event_generator():
        doc = pymupdf.open(pdf_path)
        total_pages = len(doc)
        pdf_tag = re.sub(r"[^a-zA-Z0-9]+", "_", os.path.splitext(filename)[0]).strip("_").lower()

        CURRENT_SESSION["pdf_name"] = filename
        CURRENT_SESSION["engine_mode"] = engine_mode
        CURRENT_SESSION["threshold"] = threshold
        CURRENT_SESSION["status"] = "processing"
        CURRENT_SESSION["processed_pages"] = 0
        CURRENT_SESSION["total_pages"] = total_pages
        CURRENT_SESSION["pages"] = []
        CURRENT_SESSION["issues"] = []

        yield f"data: {json.dumps({'type': 'start', 'filename': filename, 'total_pages': total_pages, 'engine_mode': engine_mode})}\n\n"
        await asyncio.sleep(0.02)

        prev_part = None
        seen_hashes = []
        score_page_cache = {}

        # Stream page by page so the user can begin reviewing immediately!
        for i in range(total_pages):
            page_info = await asyncio.to_thread(classify_pdf_page, doc, i, prev_part, seen_hashes)
            if not page_info["is_duplicate"]:
                prev_part = page_info
            CURRENT_SESSION["pages"].append(page_info)

            # Build or refresh global structure as soon as page 1 or first part is classified
            structure = build_global_structure(filename, CURRENT_SESSION["pages"])
            CURRENT_SESSION["structure"] = structure

            # Extract measure crops and generate OMR / reconciliation issues for this page
            detected_m, page_issues = await asyncio.to_thread(
                generate_page_issues, doc, pdf_tag, page_info, structure, score_page_cache
            )
            page_info["detected_measures"] = detected_m

            # Apply current auto-accept threshold
            for iss in page_issues:
                if iss["confidence"] >= CURRENT_SESSION["threshold"]:
                    iss["status"] = "auto_resolved"
                    if not iss.get("resolution"):
                        iss["resolution"] = f"Auto-Accepted ({iss['confidence']}% ≥ {CURRENT_SESSION['threshold']}%)"
                else:
                    iss["status"] = "needs_review"
                CURRENT_SESSION["issues"].append(iss)

            CURRENT_SESSION["processed_pages"] = i + 1

            light_page_info = {k: v for k, v in page_info.items() if k != "extracted_measures"}
            payload = {
                "type": "page_processed",
                "processed_pages": i + 1,
                "total_pages": total_pages,
                "page_info": light_page_info,
                "structure": structure,
                "new_issues": page_issues,
            }
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.03)

        CURRENT_SESSION["status"] = "complete"
        yield f"data: {json.dumps({'type': 'complete', 'processed_pages': total_pages, 'total_pages': total_pages})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/resolve")
def resolve_issue(req: ResolveIssueRequest):
    """
    Resolve an issue in the queue AND propagate Concert-Pitch / Structural
    Confidence to all coupled ensemble parts at the same measure & beat!
    """
    CURRENT_SESSION["threshold"] = req.threshold
    target_issue = None
    for iss in CURRENT_SESSION["issues"]:
        if iss["id"] == req.issue_id:
            target_issue = iss
            break
    if not target_issue:
        raise HTTPException(404, "Issue not found")

    # Find chosen action label & concert pitch
    chosen_action = None
    for act in target_issue.get("actions", []):
        if act["id"] == req.action_id:
            chosen_action = act
            break

    chosen_label = req.custom_label or (chosen_action["label"] if chosen_action else req.action_id)
    chosen_concert = req.concert_pitch or (chosen_action.get("concert_pitch") if chosen_action else target_issue.get("concert_pitch"))
    chosen_written = chosen_action.get("written_pitch") if chosen_action else None

    # If the user clicked a pitch action (e.g. 'Confirm B5' or 'Use A5'), ensure the target beat pill matches!
    if chosen_written and target_issue.get("beats"):
        target_b_str = str(target_issue.get("beat", "1"))
        for b_item in target_issue["beats"]:
            if str(b_item.get("beat")) == target_b_str:
                b_item["pitch"] = chosen_written
                break

    target_issue["status"] = "human_resolved"
    target_issue["confidence"] = 100
    target_issue["resolution"] = f"Confirmed by User: {chosen_label}"
    target_issue["suggested_fix"] = chosen_label

    # Handle duplicate page toggle on page roster if applicable
    if target_issue["category"] == "Page & Part Mapping":
        pnum = target_issue["page_number"]
        for p in CURRENT_SESSION["pages"]:
            if p["page_number"] == pnum:
                p["is_duplicate"] = (req.action_id == "skip_dup")

    # Handle structural measure alignment fix -> update part's detected_measures to match ensemble consensus!
    if target_issue["category"] == "Measure Alignment" and req.action_id == "accept_consensus_rest":
        pnum = target_issue["page_number"]
        for p in CURRENT_SESSION["pages"]:
            if p["page_number"] == pnum:
                p["detected_measures"] = CURRENT_SESSION["structure"].get("total_measures", 98)

    # =========================================================================
    # CROSS-PART HARMONIC / STRUCTURAL CONFIDENCE PROPAGATION
    # =========================================================================
    propagated_updates = []
    group_id = target_issue.get("ensemble_group_id")
    if group_id:
        for other in CURRENT_SESSION["issues"]:
            if other["id"] == target_issue["id"] or other.get("ensemble_group_id") != group_id:
                continue
            if other["status"] == "human_resolved":
                continue

            # Boost confidence by +18% because a human confirmed a coupled part at the exact same measure/beat!
            old_conf = int(other["confidence"])
            new_conf = min(98, old_conf + 18)
            other["confidence"] = new_conf

            # If a concert pitch was confirmed, translate it into `other`'s written transposition!
            if chosen_concert and chosen_concert not in ("ShoutCue",):
                has_explicit_acc = any(sym in chosen_concert for sym in ("♯", "♭", "♮"))
                other_written = concert_to_written_pitch(
                    chosen_concert,
                    int(other.get("transpose_chromatic", 0)),
                    show_accidental=has_explicit_acc,
                )
                other["suggested_fix"] = f"Written {other_written} (Concert {chosen_concert} via {target_issue['abbr']})"
                if other.get("beats") and len(other["beats"]) >= 1:
                    # Update matching beat pitch
                    b_idx = min(len(other["beats"]) - 1, max(0, int(other.get("beat", 1)) - 1))
                    other["beats"][b_idx]["pitch"] = other_written
            elif chosen_concert == "ShoutCue":
                other["suggested_fix"] = f"Use Score: Unpitched Shout Cue (via {target_issue['abbr']})"
            elif other["category"] == "Measure Alignment" and req.action_id == "accept_consensus_rest":
                rest_c = other.get("multirest_count") or 8
                other["suggested_fix"] = f"Set Multi-Rest = {rest_c} bars (Verified via {target_issue['abbr']})"

            # Check if the boosted confidence now surpasses the user's Auto-Accept Threshold!
            if new_conf >= req.threshold:
                other["status"] = "auto_resolved"
                other["resolution"] = f"Ensemble Consensus ({new_conf}% ≥ {req.threshold}% after {target_issue['abbr']} review)"
                # If it was a measure alignment issue, also mark that page's measure count aligned
                if other["category"] == "Measure Alignment":
                    for p in CURRENT_SESSION["pages"]:
                        if p["page_number"] == other["page_number"]:
                            p["detected_measures"] = CURRENT_SESSION["structure"].get("total_measures", 98)

            propagated_updates.append({
                "id": other["id"],
                "abbr": other["abbr"],
                "loc_compact": other["loc_compact"],
                "old_confidence": old_conf,
                "new_confidence": new_conf,
                "status": other["status"],
                "suggested_fix": other["suggested_fix"],
                "resolution": other["resolution"],
            })

    return {
        "resolved_issue": target_issue,
        "propagated_updates": propagated_updates,
        "pages": CURRENT_SESSION["pages"],
    }


@app.post("/api/tweak")
def tweak_issue_measure(req: TweakIssueRequest):
    """
    Apply surgical Rhythm/Beat Shifter or Pitch/Accidental Picker edits to a measure
    row in the queue, and propagate any concert-pitch change to coupled parts.
    """
    target_issue = None
    for iss in CURRENT_SESSION["issues"]:
        if iss["id"] == req.issue_id:
            target_issue = iss
            break
    if not target_issue:
        raise HTTPException(404, "Issue not found")

    beats = target_issue.get("beats", [])
    b_idx = max(0, min(len(beats) - 1, req.beat_index or 0)) if beats else 0

    if req.operation == "slide_right":
        beats.insert(0, {"beat": "1", "pitch": "Rest", "duration": "quarter-rest", "accidental": "♮"})
        for idx, b in enumerate(beats, start=1):
            b["beat"] = str(idx)
        target_issue["suggested_fix"] = f"Slid notes +1 beat right ({len(beats)} beats)"
    elif req.operation == "slide_left":
        if len(beats) > 1:
            beats.pop(0)
            for idx, b in enumerate(beats, start=1):
                b["beat"] = str(idx)
        target_issue["suggested_fix"] = f"Slid notes -1 beat left ({len(beats)} beats)"
    elif req.operation == "insert_rest":
        beats.insert(b_idx, {"beat": str(b_idx + 1), "pitch": "Rest", "duration": "8th-rest", "accidental": "♮"})
        for idx, b in enumerate(beats, start=1):
            b["beat"] = str(idx)
        target_issue["suggested_fix"] = f"Inserted rest at beat {b_idx + 1}"
    elif req.operation == "delete_beat":
        if len(beats) > 1:
            beats.pop(b_idx)
            for idx, b in enumerate(beats, start=1):
                b["beat"] = str(idx)
        target_issue["suggested_fix"] = f"Deleted beat {b_idx + 1}"
    elif req.operation == "set_multirest" and req.multirest_count is not None:
        target_issue["multirest_count"] = req.multirest_count
        target_issue["beats"] = [{"beat": "1", "pitch": f"Multi-Rest ({req.multirest_count} bars)", "duration": "whole-rest", "accidental": "♮"}]
        target_issue["suggested_fix"] = f"Multi-Measure Rest = {req.multirest_count} bars"
    elif req.operation == "set_beat_accidental" and beats and req.value:
        cur_p = beats[b_idx]["pitch"]
        clean_p = re.sub(r"[♯♭♮#b]", "", cur_p)
        if req.value == "none":
            new_p = clean_p
            beats[b_idx]["accidental"] = None
        else:
            new_p = re.sub(r"^([A-G])", lambda m: m.group(1) + req.value, clean_p)
            beats[b_idx]["accidental"] = req.value
        beats[b_idx]["pitch"] = new_p
        concert_p = written_to_concert_pitch(new_p, int(target_issue.get("transpose_chromatic", 0)), show_accidental=(req.value != "none"))
        target_issue["concert_pitch"] = concert_p
        target_issue["suggested_fix"] = f"Written {new_p} (Concert {concert_p})"
    elif req.operation == "set_beat_pitch" and beats and req.value:
        beats[b_idx]["pitch"] = req.value
        concert_p = written_to_concert_pitch(req.value, int(target_issue.get("transpose_chromatic", 0)))
        target_issue["concert_pitch"] = concert_p
        target_issue["suggested_fix"] = f"Written {req.value} (Concert {concert_p})"
    elif req.operation == "set_beat_duration" and beats and req.value:
        beats[b_idx]["duration"] = req.value
        target_issue["suggested_fix"] = f"Beat {b_idx + 1} duration → {req.value}"
    elif req.operation == "shift_octave" and beats and req.value:
        delta = 1 if req.value == "up" else -1
        cur_p = beats[b_idx]["pitch"]
        m = re.match(r"^([A-G][♯♭♮#b]?)(\d)(.*)$", cur_p)
        if m:
            new_oct = max(1, min(7, int(m.group(2)) + delta))
            new_p = f"{m.group(1)}{new_oct}{m.group(3)}"
            beats[b_idx]["pitch"] = new_p
            target_issue["suggested_fix"] = f"Shifted octave → {new_p}"

    return {"issue": target_issue}


@app.post("/api/threshold")
def update_threshold(threshold: int = Query(...)):
    """Dynamically re-evaluate Needs Review vs Auto-Resolved when user moves the threshold slider."""
    CURRENT_SESSION["threshold"] = threshold
    for iss in CURRENT_SESSION["issues"]:
        if iss["status"] == "human_resolved":
            continue
        if iss["confidence"] >= threshold:
            iss["status"] = "auto_resolved"
            if not iss.get("resolution"):
                iss["resolution"] = f"Auto-Accepted ({iss['confidence']}% ≥ {threshold}%)"
        else:
            iss["status"] = "needs_review"
            iss["resolution"] = None
    return {"threshold": threshold, "issues": CURRENT_SESSION["issues"]}


@app.post("/api/undo")
def undo_issue_resolution(req: UndoIssueRequest):
    """Move an item from Completed / Auto-Resolved back into the active Needs Review queue."""
    for iss in CURRENT_SESSION["issues"]:
        if iss["id"] == req.issue_id:
            iss["status"] = "needs_review"
            iss["confidence"] = min(iss["confidence"], CURRENT_SESSION["threshold"] - 5)
            iss["resolution"] = None
            return {"issue": iss}
    raise HTTPException(404, "Issue not found")


@app.post("/api/roster/update")
def update_roster_page(req: UpdatePageRosterRequest):
    """Allow toggling duplicate status or editing a part header/transposition in Zone B."""
    for p in CURRENT_SESSION["pages"]:
        if p["page_number"] == req.page_number:
            if req.is_duplicate is not None:
                p["is_duplicate"] = req.is_duplicate
            if req.part_name is not None:
                parsed = parse_part_header([req.part_name])
                if parsed["abbr"] != "Unk.":
                    p.update({
                        "part_name": parsed["part_name"],
                        "abbr": parsed["abbr"],
                        "detected_header": parsed["detected_header"],
                        "family": parsed["family"],
                        "key_label": parsed["key_label"],
                        "clef": parsed["clef"],
                        "transpose_chromatic": parsed["transpose_chromatic"],
                        "transpose_diatonic": parsed["transpose_diatonic"],
                        "score_order": parsed["score_order"],
                        "is_combined": parsed["is_combined"],
                        "split_staves": parsed["split_staves"],
                        "needs_part_verification": False,
                    })
                else:
                    p["part_name"] = req.part_name
                    p["needs_part_verification"] = False
            if req.abbr is not None:
                p["abbr"] = req.abbr
            if req.key_label is not None:
                p["key_label"] = req.key_label
            return {"page": p}
    raise HTTPException(404, "Page not found")


@app.post("/api/meter-map")
def update_meter_map(req: UpdateMeterMapRequest):
    """Save a user-verified global meter map for the current session."""
    parsed = _parse_meter_map_text(req.meter_map_text)
    if "structure" not in CURRENT_SESSION or not isinstance(CURRENT_SESSION["structure"], dict):
        CURRENT_SESSION["structure"] = {}
    CURRENT_SESSION["structure"]["meter_map"] = parsed
    CURRENT_SESSION["structure"]["meter_map_text"] = req.meter_map_text.strip()
    if 1 in parsed:
        CURRENT_SESSION["structure"]["time_signature"] = parsed[1]
    return {
        "meter_map": parsed,
        "count": len(parsed),
        "structure": CURRENT_SESSION["structure"],
    }


@app.get("/api/export")
def export_musicxml():
    """Export the full reconstructed score as a Sibelius/Logic-compatible .musicxml file."""
    if not CURRENT_SESSION.get("pages"):
        raise HTTPException(400, "No score/parts loaded to export.")
    base_name = os.path.splitext(CURRENT_SESSION.get("pdf_name") or "Reconstructed_Score")[0]
    safe_out = re.sub(r"[^a-zA-Z0-9_-]+", "_", base_name) + "_Full_Score.musicxml"
    out_path = os.path.join(WORKSPACE_DIR, safe_out)
    xml_content = generate_score_musicxml(CURRENT_SESSION, output_path=out_path)
    return Response(
        content=xml_content.encode("utf-8"),
        media_type="application/vnd.recordare.musicxml+xml",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_out}"',
            "X-Saved-Path": out_path,
        },
    )


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Parts to XML Frontend Loading...</h1>"
