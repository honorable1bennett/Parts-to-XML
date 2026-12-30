"""
Stage 1: Fast Offline Page & Part Classifier + Duplicate Page Detector.
Uses PyMuPDF + macOS Vision Framework (on macOS) or RapidOCR / Tesseract
(on Windows & Linux), with OpenCV perceptual hash for duplicate detection.
"""

from __future__ import annotations
import os
import re
import sys
import hashlib
from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2
import pymupdf

_HAS_MACOS_VISION = False
if sys.platform == "darwin":
    try:
        import Quartz
        import Vision
        from Foundation import NSData
        _HAS_MACOS_VISION = True
    except ImportError:
        _HAS_MACOS_VISION = False

_RAPID_OCR_ENGINE = None

from .instruments import parse_part_header, clean_ocr_header_text, INSTRUMENT_CATALOG


def _macos_vision_ocr(pix: pymupdf.Pixmap) -> List[Dict]:
    """Run native offline macOS Vision OCR on a PyMuPDF pixmap."""
    png_bytes = pix.tobytes("png")
    ns_data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
    ci_image = Quartz.CIImage.imageWithData_(ns_data)
    handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(ci_image, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)
    handler.performRequests_error_([req], None)

    items = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)[0]
        bbox = obs.boundingBox()
        # Convert bottom-left origin [0..1] to top-left origin [0..1]
        x = float(bbox.origin.x)
        y = float(1.0 - bbox.origin.y - bbox.size.height)
        w = float(bbox.size.width)
        h = float(bbox.size.height)
        items.append({
            "text": str(cand.string()).strip(),
            "confidence": round(float(cand.confidence()), 3),
            "x": round(x, 3),
            "y": round(y, 3),
            "w": round(w, 3),
            "h": round(h, 3),
        })
    return items


def _rapidocr_ocr(pix: pymupdf.Pixmap) -> Optional[List[Dict]]:
    """Run cross-platform offline OCR via rapidocr-onnxruntime if installed."""
    global _RAPID_OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None

    if _RAPID_OCR_ENGINE is None:
        _RAPID_OCR_ENGINE = RapidOCR()

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    result, _ = _RAPID_OCR_ENGINE(img)
    items: List[Dict] = []
    pw = max(1, pix.width)
    ph = max(1, pix.height)
    for entry in result or []:
        box, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        items.append({
            "text": text,
            "confidence": round(score, 3),
            "x": round(float(x0) / pw, 3),
            "y": round(float(y0) / ph, 3),
            "w": round(float(x1 - x0) / pw, 3),
            "h": round(float(y1 - y0) / ph, 3),
        })
    return items


def _pytesseract_ocr(pix: pymupdf.Pixmap) -> Optional[List[Dict]]:
    """Fallback cross-platform OCR via pytesseract if installed."""
    try:
        import pytesseract
    except ImportError:
        return None

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    pw = max(1, pix.width)
    ph = max(1, pix.height)
    lines: Dict[Tuple[int, int, int], Dict] = {}
    for i, raw_text in enumerate(data.get("text", [])):
        word = str(raw_text).strip()
        if not word:
            continue
        conf = float(data["conf"][i])
        if conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x0 = data["left"][i]
        y0 = data["top"][i]
        x1 = x0 + data["width"][i]
        y1 = y0 + data["height"][i]
        if key not in lines:
            lines[key] = {"words": [word], "confs": [conf / 100.0], "x0": x0, "y0": y0, "x1": x1, "y1": y1}
        else:
            ln = lines[key]
            ln["words"].append(word)
            ln["confs"].append(conf / 100.0)
            ln["x0"] = min(ln["x0"], x0)
            ln["y0"] = min(ln["y0"], y0)
            ln["x1"] = max(ln["x1"], x1)
            ln["y1"] = max(ln["y1"], y1)

    items: List[Dict] = []
    for ln in lines.values():
        items.append({
            "text": " ".join(ln["words"]).strip(),
            "confidence": round(sum(ln["confs"]) / len(ln["confs"]), 3),
            "x": round(float(ln["x0"]) / pw, 3),
            "y": round(float(ln["y0"]) / ph, 3),
            "w": round(float(ln["x1"] - ln["x0"]) / pw, 3),
            "h": round(float(ln["y1"] - ln["y0"]) / ph, 3),
        })
    return items


def _embedded_pdf_text(page: pymupdf.Page, clip_rect: pymupdf.Rect) -> List[Dict]:
    """Extract embedded text spans from vector PDFs as a zero-dependency fallback."""
    cw = max(1.0, float(clip_rect.width))
    ch = max(1.0, float(clip_rect.height))
    items: List[Dict] = []
    text_dict = page.get_text("dict", clip=clip_rect)
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if not text:
                continue
            bx0, by0, bx1, by1 = line["bbox"]
            items.append({
                "text": text,
                "confidence": 1.0,
                "x": round(max(0.0, (bx0 - clip_rect.x0) / cw), 3),
                "y": round(max(0.0, (by0 - clip_rect.y0) / ch), 3),
                "w": round(max(0.0, (bx1 - bx0) / cw), 3),
                "h": round(max(0.0, (by1 - by0) / ch), 3),
            })
    return items


def vision_ocr_clip(page: pymupdf.Page, clip_rect: pymupdf.Rect, dpi: int = 250) -> List[Dict]:
    """
    Run offline OCR on a rectangular clip of a PDF page.
    Uses macOS Vision on macOS, and falls back to RapidOCR, pytesseract,
    or embedded PDF text on Windows and Linux.
    """
    pix = page.get_pixmap(dpi=dpi, clip=clip_rect)

    items: Optional[List[Dict]] = None
    if _HAS_MACOS_VISION:
        items = _macos_vision_ocr(pix)
    else:
        items = _rapidocr_ocr(pix)
        if items is None:
            items = _pytesseract_ocr(pix)
        if items is None:
            items = _embedded_pdf_text(page, clip_rect)

    items.sort(key=lambda it: (it["y"], it["x"]))
    return items


ocr_clip = vision_ocr_clip


def compute_page_dhash(page: pymupdf.Page) -> int:
    """Compute a 64-bit difference perceptual hash (dHash) of the music area to detect duplicate scan pages."""
    rect = page.rect
    # Crop inner 80% to ignore page edge scan noise
    clip = pymupdf.Rect(rect.width * 0.08, rect.height * 0.08, rect.width * 0.92, rect.height * 0.92)
    pix = page.get_pixmap(dpi=36, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n >= 3 else img
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")


def is_instrument_label(text: str) -> bool:
    t = clean_ocr_header_text(text).lower()
    if len(t) < 3 or len(t) > 36:
        return False
    if t in ("arco", "pizz", "pizz.", "div", "div.", "solo", "tutti"):
        return False
    # Ignore tempo / copyright / dynamics / expressions / piece titles
    ignore_words = [
        "commissioned", "copyright", "arranged", "moderate", "with ", "energy",
        "glee", "fanfare", "rights", "reserved", "division", "music", "shout",
        "coda", "cresc", "loco", "keep it", "rws-", "christmas", "ring those",
        "quasi", "available", "if ", "use ", "words", "fisher", "levene", "ades",
    ]
    if any(w in t for w in ignore_words):
        return False
    for pattern, _ in INSTRUMENT_CATALOG:
        if re.search(pattern, t):
            return True
    return False


def has_full_score_system_line(page: pymupdf.Page) -> bool:
    """
    Detect a Full Conductor's Score page geometrically by checking for a tall
    continuous vertical system barline in the left margin (x=5%..26%) spanning
    >=40% of the page height. Individual instrument part pages (including 2-staff
    piano/percussion parts) never have a single vertical barline that tall.
    """
    pix = page.get_pixmap(dpi=100)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n >= 3 else img
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)
    band = bw[int(h * 0.04) : int(h * 0.96), int(w * 0.05) : int(w * 0.26)]
    if band.size == 0:
        return False
    # Strip horizontal staff lines, keep vertical strokes, then bridge tiny scan/tilt gaps
    vert_only = cv2.morphologyEx(band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    closed = cv2.morphologyEx(vert_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 24)))
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for i in range(1, num_l):
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        bw_i = stats[i, cv2.CC_STAT_WIDTH]
        if bh >= int(h * 0.40) and bw_i <= int(w * 0.10):
            return True
    return False


def classify_pdf_page(
    doc: pymupdf.Document,
    page_index: int,
    prev_part_info: Optional[Dict] = None,
    seen_hashes: Optional[List[Tuple[int, int, str]]] = None,
) -> Dict:
    """
    Classify a single PDF page in ~80ms:
    - Determines if it's a 'score' page or 'part' page
    - Extracts part name, abbreviation, transposition, split staves
    - Detects continuation pages (e.g. 'Flute 1, p.2' or 'Piano' p.2/3)
    - Detects duplicate scanned pages (via perceptual dHash + header match)
    """
    page = doc[page_index]
    rect = page.rect

    # 1. Scan top 18% header + left 20% margin strip
    top_clip = pymupdf.Rect(0, 0, rect.width, rect.height * 0.18)
    top_items = vision_ocr_clip(page, top_clip, dpi=250)

    # Also check left margin (y=0.15..0.85, x=0..0.20) to detect Full Score pages with vertical instrument list
    left_clip = pymupdf.Rect(0, rect.height * 0.15, rect.width * 0.20, rect.height * 0.85)
    left_margin_items = vision_ocr_clip(page, left_clip, dpi=200)

    left_inst_matches = [it["text"] for it in left_margin_items if is_instrument_label(it["text"])]
    top_left_items = [it for it in top_items if it["x"] < 0.28 and it["w"] < 0.42]
    top_center_items = [it for it in top_items if (0.25 <= it["x"] <= 0.78) or it["w"] >= 0.42]

    # Compute perceptual hash for duplicate detection
    dhash = compute_page_dhash(page)
    duplicate_of_page: Optional[int] = None
    if seen_hashes is not None:
        for prev_pnum, prev_hash, prev_abbr in seen_hashes:
            if hamming_distance(dhash, prev_hash) <= 5:
                duplicate_of_page = prev_pnum
                break

    # Check if this page is a Full Score page via left-margin instrument list OR tall system barline geometry
    distinct_left_insts = list(dict.fromkeys(left_inst_matches))
    matched_left_ids = set()
    matched_left_families = set()
    for lbl in distinct_left_insts:
        p_lbl = parse_part_header([lbl])
        if p_lbl["abbr"] != "Unk.":
            matched_left_ids.add(p_lbl["abbr"].split()[0])
            matched_left_families.add(p_lbl["family"])

    is_full_score = (len(matched_left_ids) >= 3 and len(matched_left_families) >= 2) or has_full_score_system_line(page)

    if is_full_score:
        title_candidates = [
            it["text"] for it in top_center_items
            if len(it["text"]) >= 4 and not re.search(r"commissioned|arranged|copyright|by\s", it["text"], re.I)
        ]
        if seen_hashes is not None:
            seen_hashes.append((page_index + 1, dhash, "Score"))
        header_summary = f"Score ({', '.join(distinct_left_insts[:4])}...)" if distinct_left_insts else "Full Conductor's Score"
        return {
            "page_number": page_index + 1,
            "page_type": "score",
            "part_name": f"Full Score (p. {page_index + 1})",
            "abbr": f"Score p.{page_index + 1}",
            "detected_header": header_summary,
            "family": "Score",
            "key_label": "Concert",
            "clef": "Multi",
            "transpose_chromatic": 0,
            "transpose_diatonic": 0,
            "score_order": 0,
            "is_combined": False,
            "split_staves": [],
            "part_page_num": page_index + 1,
            "is_duplicate": duplicate_of_page is not None,
            "duplicate_of": duplicate_of_page,
            "title_hint": title_candidates[0] if title_candidates else None,
            "ocr_confidence": 0.96,
        }

    # Otherwise it's an Individual Part page!
    # Look for explicit continuation header like "Flute 1, p.2" or "Piano" on center header
    continuation_match = None
    part_page_num = 1
    for it in top_items:
        m = re.search(r"([A-Za-z0-9\s♭♯.,-]+?)[,\s]+p\.?\s*(\d+)\b", it["text"], re.IGNORECASE)
        if m and is_instrument_label(m.group(1)):
            continuation_match = m.group(1).strip()
            part_page_num = int(m.group(2))
            break

    header_candidates = []
    if continuation_match:
        header_candidates.append(continuation_match)
    else:
        for it in top_left_items:
            if is_instrument_label(it["text"]):
                header_candidates.append(it["text"])
        if not header_candidates:
            for it in top_center_items:
                if is_instrument_label(it["text"]):
                    header_candidates.append(it["text"])
                    part_page_num = (prev_part_info["part_page_num"] + 1) if prev_part_info else 2

    # Detect whether this page has a new-part title block (tempo/composer/arranged)
    # so we NEVER silently dump an unrecognized new part (like an OCR typo) into the previous instrument!
    top_all_text = " ".join(it["text"] for it in top_items)
    looks_like_new_part_page1 = bool(
        re.search(r"arranged|adapted|commissioned|composer|=\s*\d{2,3}", top_all_text, re.I)
    )
    unrecognized_top_left = [
        it["text"].strip() for it in top_left_items
        if len(it["text"].strip()) >= 4 and not re.match(r"^\d+$", it["text"].strip())
    ]

    needs_part_verification = False
    if part_page_num == 1 and not header_candidates:
        if looks_like_new_part_page1 or not (prev_part_info and prev_part_info.get("page_type") == "part"):
            # Do NOT assume it belongs to prev_part_info — flag it to ask the user!
            needs_part_verification = True
        else:
            # Genuine continuation page (no title block, follows an active part page)
            header_candidates = [prev_part_info["detected_header"]]
            part_page_num = prev_part_info.get("part_page_num", 1) + 1
    elif part_page_num == 1 and header_candidates and prev_part_info:
        parsed_test = parse_part_header(header_candidates)
        if parsed_test["part_name"] == prev_part_info.get("part_name") and duplicate_of_page is None:
            part_page_num = prev_part_info.get("part_page_num", 1) + 1

    if needs_part_verification:
        raw_hdr = unrecognized_top_left[0] if unrecognized_top_left else f"Unrecognized Header (p.{page_index + 1})"
        parsed = {
            "detected_header": raw_hdr,
            "part_name": f"Unidentified Part (p. {page_index + 1})",
            "abbr": f"Unk. p.{page_index + 1}",
            "family": "Other",
            "key_label": "C",
            "clef": "Treble",
            "transpose_chromatic": 0,
            "transpose_diatonic": 0,
            "score_order": 999,
            "is_combined": False,
            "split_staves": [{
                "stave_id": f"unk_p{page_index + 1}",
                "name": f"Unidentified Part (p. {page_index + 1})",
                "abbr": f"Unk. p.{page_index + 1}",
                "clef": "Treble",
                "transpose_chromatic": 0,
                "transpose_diatonic": 0,
                "key_label": "C",
                "score_order": 999,
            }],
        }
    else:
        parsed = parse_part_header(header_candidates) if header_candidates else {
            "detected_header": f"Page {page_index + 1}",
            "part_name": f"Unidentified Part (p. {page_index + 1})",
            "abbr": f"Unk. p.{page_index + 1}",
            "family": "Other",
            "key_label": "C",
            "clef": "Treble",
            "transpose_chromatic": 0,
            "transpose_diatonic": 0,
            "score_order": 999,
            "is_combined": False,
            "split_staves": [],
        }

    if seen_hashes is not None:
        seen_hashes.append((page_index + 1, dhash, parsed["abbr"]))

    # Extract title / tempo hints from page 1 of a part
    title_hint = None
    tempo_hint = None
    for it in top_items:
        txt = it["text"]
        if re.search(r"=\s*\d{2,3}|\bboogie\b|\bglee\b|\benergy\b|\ballegro\b|\bmoderato\b", txt, re.I):
            tempo_hint = txt
        elif 0.28 <= it["x"] <= 0.72 and it["y"] < 0.12 and len(txt) >= 5:
            if not re.search(r"commissioned|honors band|copyright|arranged|ascap|project", txt, re.I):
                if not is_instrument_label(txt):
                    title_hint = txt

    return {
        "page_number": page_index + 1,
        "page_type": "part",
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
        "part_page_num": part_page_num,
        "is_duplicate": duplicate_of_page is not None,
        "duplicate_of": duplicate_of_page,
        "needs_part_verification": needs_part_verification,
        "title_hint": title_hint,
        "tempo_hint": tempo_hint,
        "ocr_confidence": 0.45 if needs_part_verification else (0.95 if header_candidates else 0.78),
    }
