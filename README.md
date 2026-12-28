# Parts to XML

**Parts to XML** is a cross-platform desktop application (macOS, Windows, and Linux) for converting multi-page PDF ensemble/band part packets into a reconciled full-score MusicXML (`.musicxml`) file.

It combines headless Optical Music Recognition (OMR) via Audiveris, offline OCR for instrument part classification (macOS Vision on macOS, RapidOCR on Windows & Linux), cross-part ensemble reconciliation, and an interactive web UI for reviewing low-confidence measures before exporting a complete full score.

## Features

- **Cross-Platform Support**: Runs on macOS, Windows, and Linux.
- **Automatic Part Classification**: Detects instrument headers, transpositions, and duplicate pages across large PDF part packets using macOS Vision on macOS or `rapidocr-onnxruntime` (with `pytesseract` and embedded PDF text fallbacks) on Windows and Linux.
- **Headless OMR Pipeline**: Runs Audiveris in headless background mode (`-Djava.awt.headless=true`) without stealing window focus.
- **Cross-Part Ensemble Reconciliation**: Aligns global measure structure across parts, flags low-confidence measures with exact PDF measure crops, and propagates concert-pitch corrections across transposing instruments.
- **Interactive Review UI**: Streamed via Server-Sent Events (SSE) in a FastAPI web interface with live measure tweaking, undo support, and roster editing.
- **Full-Score MusicXML Export**: Exports a properly ordered and transposed `.musicxml` full score ready for MuseScore, Dorico, Sibelius, or Finale.
- **Desktop Launchers**: Includes a cross-platform `launch.py` script (opens in Chrome/Edge/Brave app mode) plus a native `Parts to XML.app` bundle for macOS.

## Project Structure

```text
Parts to XML/
├── backend/
│   ├── server.py             # FastAPI + SSE streaming backend
│   ├── pdf_classifier.py     # Cross-platform OCR page & part classifier
│   ├── instruments.py        # Ensemble instrument catalog & header parser
│   ├── audiveris_adapter.py  # Cross-platform headless Audiveris OMR adapter
│   ├── omr_engine.py         # Measure crop extraction & OMR orchestration
│   ├── reconciler.py         # Cross-part alignment & pitch reconciliation
│   └── xml_exporter.py       # Full-score MusicXML generator
├── frontend/
│   └── index.html            # Interactive desktop web UI
├── launch.py                 # Cross-platform desktop launcher (macOS/Windows/Linux)
├── Parts to XML.app/         # Native macOS app bundle launcher
├── requirements.txt
└── LICENSE
```

## Requirements

- **Python 3.10+**
- **Audiveris 5.x** (e.g., 5.11.0) installed locally:
  - **macOS**: `/Applications/Audiveris.app` or `.cache/Audiveris.app`
  - **Windows**: `C:\Program Files\Audiveris\Audiveris.exe` (or `.cache\Audiveris\Audiveris.exe`)
  - **Linux**: `/opt/audiveris/bin/Audiveris`, `audiveris` on `PATH`, or `.cache/Audiveris/bin/Audiveris`
  - You can also set the `AUDIVERIS_PATH` environment variable to point directly to your Audiveris installation or executable on any OS.

## Setup & Usage

### macOS & Linux

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python launch.py
```

On macOS, you can also double-click **`Parts to XML.app`**.

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python launch.py
```

Or start the server directly on any OS:

```bash
uvicorn backend.server:app --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser.

## License

This project is licensed under the [MIT License](LICENSE).
