"""Document text & OCR extraction engine supporting JPG, PNG, and digital/scanned PDFs."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


@dataclass
class ExtractionOutcome:
    raw_text: str
    pages_processed: int
    extraction_method: str
    ocr_engine: str | None
    warnings: list[str] = field(default_factory=list)
    page_texts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "pages_processed": self.pages_processed,
            "extraction_method": self.extraction_method,
            "ocr_engine": self.ocr_engine,
            "warnings": self.warnings,
        }


def _preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation, convert to RGB, and upscale small scans for sharper OCR."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img


def _run_rapidocr(image: Image.Image) -> tuple[str, str | None]:
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
    except ImportError:
        return "", None

    import numpy as np

    engine = RapidOCR()
    arr = np.array(image)
    result, _ = engine(arr)
    if not result:
        return "", "rapidocr_onnxruntime"
    lines = [item[1] for item in result if len(item) >= 2 and item[1]]
    return "\n".join(lines), "rapidocr_onnxruntime"


def _run_tesseract(image: Image.Image) -> tuple[str, str | None]:
    try:
        import pytesseract  # type: ignore
    except ImportError:
        return "", None
    if shutil.which("tesseract") is None:
        return "", None
    text = pytesseract.image_to_string(image)
    return text or "", "pytesseract"


def _run_windows_ocr(image: Image.Image) -> tuple[str, str | None]:
    """Use Windows built-in WinRT OCR via PowerShell when running on Windows without RapidOCR/Tesseract."""
    if os.name != "nt":
        return "", None

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        image.save(tmp_path, format="PNG")

        ps_script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]; "
            "$null = [Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]; "
            "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
            "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
            "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
            "function Await($WinRtTask, $ResultType) { "
            "$netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask)); "
            "$netTask.Wait(-1) | Out-Null; $netTask.Result }; "
            f"$fs = [System.IO.File]::OpenRead('{str(tmp_path)}'); "
            "try { "
            "$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs); "
            "$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
            "$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
            "$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
            "if ($null -eq $ocr) { exit 2 }; "
            "$res = Await ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult]); "
            "$res.Lines | ForEach-Object { $_.Text } "
            "} finally { $fs.Dispose() }"
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if completed.returncode == 0:
            return completed.stdout.strip(), "windows_media_ocr"
    except Exception:
        return "", None
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return "", None


def ocr_image(image: Image.Image) -> tuple[str, str | None, list[str]]:
    """Run OCR on a PIL Image using the best available backend."""
    processed = _preprocess_image_for_ocr(image)
    warnings: list[str] = []

    for backend_fn in (_run_rapidocr, _run_tesseract, _run_windows_ocr):
        text, engine_name = backend_fn(processed)
        if engine_name is not None:
            if not text.strip():
                warnings.append(f"OCR engine '{engine_name}' ran but detected sparse or empty text.")
            return text, engine_name, warnings

    warnings.append(
        "No image OCR backend (RapidOCR, Tesseract, or Windows OCR) succeeded on this host. "
        "You can review and enter values manually below."
    )
    return "", None, warnings


def extract_text_from_document(file_bytes: bytes, filename: str) -> ExtractionOutcome:
    """Extract text from JPG, PNG, or multi-page/scanned PDF documents."""
    ext = Path(filename).suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
        image = Image.open(io.BytesIO(file_bytes))
        text, engine_name, warnings = ocr_image(image)
        return ExtractionOutcome(
            raw_text=text,
            pages_processed=1,
            extraction_method="image_ocr",
            ocr_engine=engine_name,
            warnings=warnings,
            page_texts=[text],
        )

    if ext == ".pdf":
        return _extract_from_pdf(file_bytes)

    raise ValueError(f"Unsupported report format '{ext}'. Supported formats: JPG, PNG, PDF.")


def _extract_from_pdf(file_bytes: bytes) -> ExtractionOutcome:
    """Extract digital text from PDF, falling back to OCR for scanned or image-only pages."""
    warnings: list[str] = []
    page_texts: list[str] = []
    ocr_engine_used: str | None = None
    used_ocr = False

    # Try PyMuPDF first for high-fidelity layout text + seamless page rendering
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        num_pages = len(doc)
        for page_idx in range(num_pages):
            page = doc[page_idx]
            text = (page.get_text("text") or "").strip()
            if len(text) >= 25:
                page_texts.append(text)
            else:
                pix = page.get_pixmap(dpi=220)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_txt, eng, ocr_warns = ocr_image(img)
                if eng:
                    ocr_engine_used = eng
                used_ocr = True
                warnings.extend(ocr_warns)
                page_texts.append(ocr_txt.strip() or text)
        doc.close()
        method = "pdf_hybrid_ocr" if used_ocr else "pdf_digital_text"
        return ExtractionOutcome(
            raw_text="\n\n--- PAGE BREAK ---\n\n".join(page_texts),
            pages_processed=num_pages,
            extraction_method=method,
            ocr_engine=ocr_engine_used,
            warnings=list(dict.fromkeys(warnings)),
            page_texts=page_texts,
        )
    except ImportError:
        pass

    # Fallback: pypdf digital text + embedded image extraction
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    num_pages = len(reader.pages)
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if len(text) >= 25:
            page_texts.append(text)
            continue

        # Attempt OCR on embedded page images for scanned PDFs
        page_ocr_parts: list[str] = []
        try:
            for img_file in page.images:
                img = Image.open(io.BytesIO(img_file.data))
                ocr_txt, eng, ocr_warns = ocr_image(img)
                if eng:
                    ocr_engine_used = eng
                used_ocr = True
                warnings.extend(ocr_warns)
                if ocr_txt.strip():
                    page_ocr_parts.append(ocr_txt.strip())
        except Exception:
            pass

        if page_ocr_parts:
            page_texts.append("\n".join(page_ocr_parts))
        else:
            if not text:
                warnings.append(
                    "A PDF page contained little selectable text and no extractable embedded raster images."
                )
            page_texts.append(text)

    method = "pdf_hybrid_ocr" if used_ocr else "pdf_digital_text"
    return ExtractionOutcome(
        raw_text="\n\n--- PAGE BREAK ---\n\n".join(page_texts),
        pages_processed=num_pages,
        extraction_method=method,
        ocr_engine=ocr_engine_used,
        warnings=list(dict.fromkeys(warnings)),
        page_texts=page_texts,
    )
