# OCR Studio

A Streamlit app that extracts machine-readable text from images using **Tesseract OCR**, with confidence scoring, image preprocessing, and visual word-level analysis. It also handles plain `.txt` files directly — no OCR needed.

Made for the DecodeLabs learning initiative.

---

## Features

- **Upload any image** and get the extracted text instantly
- **Upload a `.txt` file** and view its contents directly (with word/character counts)
- **Preprocessing** step to clean up the image for better OCR results
- **Page Segmentation Mode (PSM) selector** — tune Tesseract for different layouts
- **Confidence scoring** for every detected word
- **Confidence threshold** — choose which words to accept/reject
- **Confidence Map** — green boxes for accepted words, red for rejected
- **Word-level breakdown** of every word with its confidence
- **Metrics panel** — average confidence, words detected, words accepted
- **Download results** as `.txt` or `.json`

---

## Requirements

- Python 3.10+
- **Tesseract OCR** installed on your system

### Install Python Packages

```bash
pip install -r Requirements.txt
```

### Install Tesseract OCR

Tesseract is an external engine, not a Python package:

- **Windows**: Download and install from [here](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux**: `sudo apt-get install tesseract-ocr`
- **macOS**: `brew install tesseract`

---

## Quick Start

Run the app:

```bash
streamlit run App.py
```

Your browser will open the **OCR Studio** interface. You can also run it in a Streamlit Cloud / deployment environment that has Tesseract installed.

---

## How to Use

1. **Upload an image** using the file uploader (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`).
2. Adjust the settings in the sidebar if needed:
   - **Page segmentation mode** — pick how Tesseract should read the layout
   - **Confidence threshold (%)** — default `80`; words below this are flagged
   - Toggle the **preprocessed image** and **confidence boxes** views
3. View the results:
   - Original vs. preprocessed image
   - Confidence map (green = accepted, red = rejected)
   - Extracted text
   - Average confidence, words detected, words accepted
   - Word-level breakdown
4. **Download** the extracted text (`.txt`) or full details (`.json`).

For a **`.txt` file**:
1. Upload a `.txt` file.
2. The app detects it as plain text and shows its contents without running OCR.
3. Word count and character count are displayed, and you can download a copy as `.txt`.

---

## Example Output

For a clean, typed document, most words are accepted and average confidence is high. For a dense or noisy image (e.g. an infographic with many small graphics), more words will fall below the default 80% threshold and be flagged as rejected.

```
Average confidence    Words detected    Words accepted
       49.3%               58                 11
```

**Word-level breakdown:**

```
Creativity — 96.0% (accepted)
Taskade — 84.0% (accepted)
Notion — 55.0% (rejected)
```

> Dense images with lots of graphics cause many words to be detected but rejected at the 80% confidence threshold. Clean, typed text will score far higher.

---

## Supported Files

- `.png`
- `.jpg`, `.jpeg`
- `.bmp`
- `.tiff`
- `.txt` (viewed directly, no OCR)

---

## Project Structure

```
App.py              <- Streamlit UI (frontend)
ocr_core.py         <- OCR engine (preprocessing, extraction, visualization)
Requirements.txt    <- Python dependencies
README.md           <- This file
```

---

## How It Works

**Pipeline:**
1. The uploaded file is checked by extension.
2. If it's a `.txt` file, its contents are decoded and shown directly (no OCR).
3. If it's an image, it is converted to an OpenCV format.
4. `preprocess()` cleans the image (grayscale, denoise, deskew, adaptive threshold) to boost OCR accuracy.
5. `extract_text()` runs Tesseract with the selected PSM mode and returns the text along with a confidence score per word.
6. Words below the confidence threshold are marked as rejected.
7. `draw_confidence_boxes()` draws a green box around accepted words and a red box around rejected ones.
8. Results are displayed in the UI and available for download as `.txt` or `.json`.

---

## Tips

- Use clear, well-lit, high-contrast images for best OCR results.
- Try different **page segmentation modes** for documents, single lines, or sparse text.
- Lower the **confidence threshold** if too many words are being rejected.
- Screenshots and scans of typed text work best.

---

## Troubleshooting

**"Tesseract not found" error**
- Make sure Tesseract OCR is installed and added to your system PATH.
- Restart your terminal / Streamlit session after installing.

**No text extracted**
- Try a different page segmentation mode.
- Improve image quality (contrast, lighting, sharpness).

**App won't start**
- Make sure all packages are installed: `pip install -r Requirements.txt`
- Make sure `ocr_core.py` is in the same folder as `App.py`.

---

## Built With

- Python 3.10+
- Streamlit (UI)
- OpenCV (image processing)
- Pillow (image handling)
- Tesseract OCR + pytesseract (text extraction)

---

Made with ❤️ by DecodeLabs

**Happy OCR-ing!**
