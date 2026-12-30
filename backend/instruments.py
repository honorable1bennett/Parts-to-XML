"""
Canonical Instrument Catalog, Abbreviations, Transpositions, Score Order,
and Stave-Splitting Rules for Concert Band, Orchestra, and Jazz/Pop Ensembles.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class InstrumentSpec:
    id: str
    name: str
    abbr: str               # Compact abbreviation for Zone C Column 1 (e.g. "B♭ Cl. 1")
    family: str             # Woodwinds, Brass, Percussion, Keys/Gtr, Strings
    score_order: int        # Standard vertical score order (lower = higher on page)
    clef: str               # Treble, Bass, Alto, Percussion, Grand
    transpose_chromatic: int = 0   # Concert pitch offset in semitones (written -> concert)
    transpose_diatonic: int = 0    # Diatonic step offset (written -> concert)
    key_label: str = "C"           # C, B♭, E♭, F
    unpitched: bool = False


# Canonical instrument specifications in standard orchestral / symphonic band order
INSTRUMENT_CATALOG: List[Tuple[str, InstrumentSpec]] = [
    # --- Woodwinds ---
    (r"\bpicc(olo)?\b", InstrumentSpec("piccolo", "Piccolo", "Picc.", "Woodwinds", 10, "Treble", 12, 7, "C")),
    (r"\bfl(ute|ts?)?s?\b", InstrumentSpec("flute", "Flute", "Fl.", "Woodwinds", 20, "Treble", 0, 0, "C")),
    (r"\bob(oe|oes)?\b", InstrumentSpec("oboe", "Oboe", "Ob.", "Woodwinds", 30, "Treble", 0, 0, "C")),
    (r"\beng(lish)?\s*h(or)?n\b", InstrumentSpec("english_horn", "English Horn", "E.Hn.", "Woodwinds", 35, "Treble", -7, -4, "F")),
    (r"\bbassoon|bsn\b", InstrumentSpec("bassoon", "Bassoon", "Bsn.", "Woodwinds", 40, "Bass", 0, 0, "C")),
    (r"\be[b♭]\s*cl(ar(inet)?)?\b", InstrumentSpec("eb_clarinet", "E♭ Clarinet", "E♭ Cl.", "Woodwinds", 45, "Treble", 3, 2, "E♭")),
    (r"\b(e[b♭]\s*)?alto\s*cl(ar(inet)?)?\b", InstrumentSpec("alto_clarinet", "E♭ Alto Clarinet", "E♭ A.Cl.", "Woodwinds", 58, "Treble", -9, -5, "E♭")),
    (r"\bbass\s*cl(ar(inet)?)?\b", InstrumentSpec("bass_clarinet", "B♭ Bass Clarinet", "B.Cl.", "Woodwinds", 60, "Treble", -14, -8, "B♭")),
    (r"\bcontra\s*(alto|bass)?\s*cl(ar(inet)?)?\b", InstrumentSpec("contra_clarinet", "Contra Clarinet", "C.Cl.", "Woodwinds", 65, "Treble", -21, -12, "E♭")),
    (r"\bcl(ar(inet)?s?)?\b", InstrumentSpec("bb_clarinet", "B♭ Clarinet", "B♭ Cl.", "Woodwinds", 50, "Treble", -2, -1, "B♭")),
    (r"\bsop(rano)?\s*sax(ophone)?\b", InstrumentSpec("soprano_sax", "B♭ Soprano Sax", "S.Sax", "Woodwinds", 68, "Treble", -2, -1, "B♭")),
    (r"\balto\s*sax(ophone)?|a\.?\s*sax\b", InstrumentSpec("alto_sax", "E♭ Alto Saxophone", "E♭ A.Sax", "Woodwinds", 70, "Treble", -9, -5, "E♭")),
    (r"\bten(or)?\s*sax(ophone)?|t\.?\s*sax\b", InstrumentSpec("tenor_sax", "B♭ Tenor Saxophone", "B♭ T.Sax", "Woodwinds", 80, "Treble", -14, -8, "B♭")),
    (r"\bbar(i(tone)?)?\s*sax(ophone)?|b\.?\s*sax\b", InstrumentSpec("bari_sax", "E♭ Baritone Saxophone", "E♭ B.Sax", "Woodwinds", 90, "Treble", -21, -12, "E♭")),

    # --- Brass ---
    (r"\bcornets?|cnts?\b", InstrumentSpec("bb_cornet", "B♭ Cornet", "B♭ Cnt.", "Brass", 98, "Treble", -2, -1, "B♭")),
    (r"\bt(rum)?p(e)?ts?\b", InstrumentSpec("bb_trumpet", "B♭ Trumpet", "B♭ Tpt.", "Brass", 100, "Treble", -2, -1, "B♭")),
    (r"\bh(or)?ns?\b", InstrumentSpec("f_horn", "F Horn", "F Hn.", "Brass", 110, "Treble", -7, -4, "F")),
    (r"\bt(rom)?b(o)?n(es?)?\b", InstrumentSpec("trombone", "Trombone", "Tbn.", "Brass", 120, "Bass", 0, 0, "C")),
    (r"\bbaritone\s*(&|t\.?c\.?|treble)", InstrumentSpec("baritone_tc", "Baritone T.C.", "Bar. T.C.", "Brass", 132, "Treble", -14, -8, "B♭")),
    (r"\beuph(onium)?|baritone\b", InstrumentSpec("euphonium", "Euphonium", "Euph.", "Brass", 130, "Bass", 0, 0, "C")),
    (r"\bbass\s*\(arco\)|string\s*bass|contrabass|arco\s*bass(es)?\b", InstrumentSpec("string_bass", "String Bass", "Cb.", "Strings", 250, "Bass", -12, -7, "C")),
    (r"\belec(tric)?\.?\s*bass|fender\b", InstrumentSpec("elec_bass", "Electric Bass", "E.Bass", "Keys/Plucked", 170, "Bass", -12, -7, "C")),
    (r"\btuba|\bbasses\b|bass(es)?\s*\(tuba\)\b", InstrumentSpec("tuba", "Tuba", "Tuba", "Brass", 140, "Bass", 0, 0, "C")),

    # --- Rhythm / Keys / Guitar ---
    (r"\bguit(ar)?\b", InstrumentSpec("guitar", "Guitar", "Gtr.", "Keys/Plucked", 150, "Treble", -12, -7, "C")),
    (r"\bpiano|kybd|keyboard\b", InstrumentSpec("piano", "Piano", "Pno.", "Keys/Plucked", 160, "Grand", 0, 0, "C")),

    # --- Percussion ---
    (r"\btimp(ani)?\b.*\btamb(ourine)?\b|\btamb(ourine)?\b.*\btimp(ani)?\b", InstrumentSpec("timp_tamb", "Timpani / Tambourine", "Timp./Tamb.", "Percussion", 180, "Bass", 0, 0, "C")),
    (r"\btimp(ani)?\b", InstrumentSpec("timpani", "Timpani", "Timp.", "Percussion", 182, "Bass", 0, 0, "C")),
    (r"\bvibes|vibraphone\b", InstrumentSpec("vibes", "Vibes", "Vibes", "Percussion", 185, "Treble", 0, 0, "C")),
    (r"\bsleigh\s*bells\b", InstrumentSpec("sleigh_bells", "Sleigh Bells", "Sl. Bells", "Percussion", 197, "Percussion", 0, 0, "C", unpitched=True)),
    (r"\bmallet\s*(perc(ussion)?)?\s*1|xylophone\b", InstrumentSpec("mallet_1", "Mallet Percussion 1", "Mall. 1", "Percussion", 186, "Treble", 0, 0, "C")),
    (r"\bmallet\s*(perc(ussion)?)?\s*2|chimes|bells|glock(enspiel)?\b", InstrumentSpec("mallet_2", "Mallet Percussion 2", "Mall. 2", "Percussion", 188, "Treble", 0, 0, "C")),
    (r"\bmallet\b", InstrumentSpec("mallets", "Mallet Percussion", "Mall.", "Percussion", 189, "Treble", 0, 0, "C")),
    (r"\bdrums|drum\s*set\b", InstrumentSpec("drums", "Drums", "Drums", "Percussion", 192, "Percussion", 0, 0, "C", unpitched=True)),
    (r"\bperc(ussion)?\s*1|snare\b", InstrumentSpec("perc_1", "Percussion 1", "Perc. 1", "Percussion", 194, "Percussion", 0, 0, "C", unpitched=True)),
    (r"\bperc(ussion)?\s*2\b", InstrumentSpec("perc_2", "Percussion 2", "Perc. 2", "Percussion", 196, "Percussion", 0, 0, "C", unpitched=True)),
    (r"\bperc(ussion)?\s*3\b", InstrumentSpec("perc_3", "Percussion 3", "Perc. 3", "Percussion", 198, "Percussion", 0, 0, "C", unpitched=True)),
    (r"\bperc(ussion)?\b", InstrumentSpec("percussion", "Percussion", "Perc.", "Percussion", 199, "Percussion", 0, 0, "C", unpitched=True)),

    # --- Strings ---
    (r"\b(1st|first|i)\s*violin|violin\s*1|violins?\s*i\b", InstrumentSpec("violin_1", "1st Violin", "Vln. 1", "Strings", 210, "Treble", 0, 0, "C")),
    (r"\b(2nd|second|ii)\s*violin|violin\s*2|violins?\s*ii\b", InstrumentSpec("violin_2", "2nd Violin", "Vln. 2", "Strings", 220, "Treble", 0, 0, "C")),
    (r"\bviolins?\b", InstrumentSpec("violin", "Violin", "Vln.", "Strings", 215, "Treble", 0, 0, "C")),
    (r"\bviolas?\b", InstrumentSpec("viola", "Viola", "Vla.", "Strings", 230, "Alto", 0, 0, "C")),
    (r"\bcell(o|i|os)|violoncello\b", InstrumentSpec("cello", "Cello", "Vc.", "Strings", 240, "Bass", 0, 0, "C")),
    (r"\bbass\s*\(arco\)|string\s*bass|contrabass|arco\s*bass(es)?\b", InstrumentSpec("string_bass", "String Bass", "Cb.", "Strings", 250, "Bass", -12, -7, "C")),
]


def clean_ocr_header_text(raw: str) -> str:
    """Normalize common OCR quirks in instrument headers."""
    s = raw.strip()
    # Fix OCR reading 'Bb' as 'B,' or 'B.' or 'Bь' or 'Bo' before instrument names
    s = re.sub(r"\bB[,.\u044c\u0431o]\s*(Clar|Trump|Tenor|Sop|Cornet|Bass)", r"Bb \1", s, flags=re.IGNORECASE)
    s = re.sub(r"\bE[.,\u044c\u0431]\s*(Alto|Bari|Clar)", r"Eb \1", s, flags=re.IGNORECASE)
    s = re.sub(r"\b[I1l]st\b", "1st", s)
    s = re.sub(r"\bHor\s+in\s+F\b", "Horn in F", s, flags=re.IGNORECASE)
    s = re.sub(r"[:;]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def parse_part_header(header_lines: List[str]) -> Dict:
    """
    Given top-left / header text lines from a part page, identify:
    - detected_header: raw cleaned string
    - primary_spec: InstrumentSpec
    - split_staves: list of dicts [{"stave_id", "name", "abbr", "clef", "transpose_chromatic", "transpose_diatonic", "key_label", "score_order"}]
      When a part combines multiple players (e.g. '1st and 2nd Flutes / Piccolo' or 'Eb Alto Saxophone 1-2'),
      each player gets its own independent target stave in the score!
    """
    cleaned_lines = [clean_ocr_header_text(line) for line in header_lines if line.strip()]
    joined = " / ".join(cleaned_lines)
    low = joined.lower()

    # Special case: "1st and 2nd Flutes / Piccolo"
    if ("flute" in low or "flts" in low) and "picc" in low:
        return {
            "detected_header": "1st & 2nd Flutes / Piccolo",
            "part_name": "Flutes 1-2 & Piccolo",
            "abbr": "Fl. 1-2/Picc.",
            "family": "Woodwinds",
            "key_label": "C",
            "clef": "Treble",
            "transpose_chromatic": 0,
            "transpose_diatonic": 0,
            "score_order": 15,
            "is_combined": True,
            "split_staves": [
                {"stave_id": "piccolo", "name": "Piccolo", "abbr": "Picc.", "clef": "Treble", "transpose_chromatic": 12, "transpose_diatonic": 7, "key_label": "C", "score_order": 10},
                {"stave_id": "flute_1", "name": "Flute 1", "abbr": "Fl. 1", "clef": "Treble", "transpose_chromatic": 0, "transpose_diatonic": 0, "key_label": "C", "score_order": 20},
                {"stave_id": "flute_2", "name": "Flute 2", "abbr": "Fl. 2", "clef": "Treble", "transpose_chromatic": 0, "transpose_diatonic": 0, "key_label": "C", "score_order": 21},
            ],
        }

    # Match against catalog
    matched_spec: Optional[InstrumentSpec] = None
    matched_line = joined
    for line in cleaned_lines:
        for pattern, spec in INSTRUMENT_CATALOG:
            if re.search(pattern, line.lower()):
                matched_spec = spec
                matched_line = line
                break
        if matched_spec:
            break

    if not matched_spec:
        for pattern, spec in INSTRUMENT_CATALOG:
            if re.search(pattern, low):
                matched_spec = spec
                break

    if not matched_spec:
        matched_spec = InstrumentSpec("unknown", joined[:28] or "Unidentified Part", "Unk.", "Other", 999, "Treble")

    # Detect part numbers or combined parts ("1st and 2nd", "1-2", "1, 2", "1", "2", "3", "3rd")
    nums: List[int] = []
    if re.search(r"\b(1st\s*(and|&)\s*2nd|and\s*2nd|1\s*[-–,&]\s*2)\b", matched_line, re.IGNORECASE):
        nums = [1, 2]
    elif "mallet" not in matched_spec.id and "perc_" not in matched_spec.id and "violin_" not in matched_spec.id:
        m_num = re.findall(r"\b([1234])(?:st|nd|rd|th)?\b", matched_line, re.IGNORECASE)
        if m_num:
            nums = list(dict.fromkeys(int(n) for n in m_num[:2]))

    # Plural instrument header like "Bassoons" -> split into Bassoon 1 & Bassoon 2 if in an orchestral/band score with 2 bassoons
    if not nums and re.search(r"\bbassoons\b", matched_line, re.IGNORECASE):
        nums = [1, 2]

    split_staves = []
    if len(nums) >= 2:
        for n in nums:
            split_staves.append({
                "stave_id": f"{matched_spec.id}_{n}",
                "name": f"{matched_spec.name} {n}",
                "abbr": f"{matched_spec.abbr} {n}",
                "clef": matched_spec.clef,
                "transpose_chromatic": matched_spec.transpose_chromatic,
                "transpose_diatonic": matched_spec.transpose_diatonic,
                "key_label": matched_spec.key_label,
                "score_order": matched_spec.score_order + n,
            })
        part_name = f"{matched_spec.name} {'-'.join(str(n) for n in nums)}"
        abbr = f"{matched_spec.abbr} {'-'.join(str(n) for n in nums)}"
        score_order = matched_spec.score_order + nums[0]
        is_combined = True
    elif len(nums) == 1:
        n = nums[0]
        part_name = f"{matched_spec.name} {n}"
        abbr = f"{matched_spec.abbr} {n}"
        score_order = matched_spec.score_order + n
        split_staves.append({
            "stave_id": f"{matched_spec.id}_{n}",
            "name": part_name,
            "abbr": abbr,
            "clef": matched_spec.clef,
            "transpose_chromatic": matched_spec.transpose_chromatic,
            "transpose_diatonic": matched_spec.transpose_diatonic,
            "key_label": matched_spec.key_label,
            "score_order": score_order,
        })
        is_combined = False
    else:
        part_name = matched_spec.name
        abbr = matched_spec.abbr
        score_order = matched_spec.score_order
        split_staves.append({
            "stave_id": matched_spec.id,
            "name": part_name,
            "abbr": abbr,
            "clef": matched_spec.clef,
            "transpose_chromatic": matched_spec.transpose_chromatic,
            "transpose_diatonic": matched_spec.transpose_diatonic,
            "key_label": matched_spec.key_label,
            "score_order": score_order,
        })
        is_combined = False

    return {
        "detected_header": matched_line,
        "part_name": part_name,
        "abbr": abbr,
        "family": matched_spec.family,
        "key_label": matched_spec.key_label,
        "clef": matched_spec.clef,
        "transpose_chromatic": matched_spec.transpose_chromatic,
        "transpose_diatonic": matched_spec.transpose_diatonic,
        "score_order": score_order,
        "is_combined": is_combined,
        "split_staves": split_staves,
    }
