# Parts to XML

**Parts to XML** is a macOS desktop application for converting multi-page PDF ensemble/band part packets into a reconciled full-score MusicXML (`.musicxml`) file.

It combines headless Optical Music Recognition (OMR) via Audiveris, native macOS Vision OCR for instrument part classification, cross-part ensemble reconciliation, and an interactive web UI for reviewing low-confidence measures before exporting a complete full score.

## Features

- **Automatic Part Classification**: Uses macOS Vision / Quartz OCR to detect instrument headers, transpositions, and duplicate pages across large PDF part packets.
- **Headless OMR Pipeline**: Runs Audiveris in headless background mode (`-Djava.awt.headless=true`) without stealing window focus.
- **Cross-Part Ensemble Reconciliation**: Aligns global measure structure across parts, flags low-confidence measures with exact PDF measure crops, and propagates concert-pitch corrections across transposing instruments.
- **Interactive Review UI**: Streamed via Server-Sent Events (SSE) in a FastAPI web interface with live measure tweaking, undo support, and roster editing.
- **Full-Score MusicXML Export**: Exports a properly ordered and transposed `.musicxml` full score ready for MuseScore, Dorico, Sibelius, or Finale.
- **Native macOS Launcher**: Includes a `Parts to XML.app` bundle that starts the local FastAPI server and opens the interface in app mode.

## Project Structure

```text
Parts to XML/
├── backend/
│   ├── server.py             # FastAPI + SSE streaming backend
│   ├── pdf_classifier.py     # macOS Vision OCR page & part classifier
│   ├── instruments.py        # Ensemble instrument catalog & header parser
│   ├── audiveris_adapter.py  # Headless Audiveris OMR adapter
│   ├── omr_engine.py         # Measure crop extraction & OMR orchestration
│   ├── reconciler.py         # Cross-part alignment & pitch reconciliation
│   └── xml_exporter.py       # Full-score MusicXML generator
├── frontend/
│   └── index.html            # Interactive desktop web UI
├── Parts to XML.app/         # macOS app bundle launcher
├── requirements.txt
└── LICENSE
```

## Requirements

- **macOS 12+** (uses Apple Vision & Quartz frameworks via PyObjC)
- **Python 3.10+**
- **Audiveris 5.11.0** (`Audiveris.app` placed in `.cache/Audiveris.app`)

## Setup & Usage

1. Create a virtual environment and install dependencies:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Place `Audiveris.app` (version 5.11.0) inside `.cache/Audiveris.app`.

3. Launch the app by double-clicking **`Parts to XML.app`**, or run the server directly:

   ```bash
   .venv/bin/uvicorn backend.server:app --host 127.0.0.1 --port 8765
   ```

   Then open `http://127.0.0.1:8765` in your browser.

## License

This project is licensed under the [MIT License](LICENSE).
