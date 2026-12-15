"""Generate realistic sample PNG and PDF soil test reports in data/samples/ for quick testing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _build_minimal_pdf(lines: list[str], output_path: Path) -> None:
    """Write a clean digital single-page PDF containing selectable text lines."""
    text_cmds = ["BT", "/F1 12 Tf", "50 750 Td", "18 TL"]
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        text_cmds.append(f"({escaped}) Tj T*")
    text_cmds.append("ET")
    stream_bytes = "\n".join(text_cmds).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = []
    for obj in objects:
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(obj)

    xref_pos = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")

    output_path.write_bytes(b"".join(pdf_parts + xref_lines + [trailer]))


def _build_sample_png(lines: list[str], output_path: Path) -> None:
    img = Image.new("RGB", (920, 560), color=(250, 248, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 900, 540], outline=(24, 57, 43), width=3)
    draw.rectangle([20, 20, 900, 82], fill=(24, 57, 43))

    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_body = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    draw.text((40, 38), lines[0], fill=(255, 255, 255), font=font_title)
    y = 110
    for line in lines[1:]:
        draw.text((45, y), line, fill=(30, 41, 59), font=font_body)
        y += 34

    img.save(output_path, format="PNG")


def generate_all_samples() -> list[Path]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = SAMPLES_DIR / "deccan_black_cotton_report.pdf"
    _build_minimal_pdf(
        [
            "REGIONAL SOIL HEALTH & NUTRIENT LABORATORY REPORT",
            "Sample ID: SHC-2026-MH-408",
            "Location: Nagpur, Maharashtra",
            "Soil Type: Black Cotton Soil",
            "Soil Texture: Clayey",
            "Cropping Season: Kharif",
            "Available Nitrogen (N): 122 kg/ha",
            "Available Phosphorus (P): 48 kg/ha",
            "Available Potassium (K): 64 kg/ha",
            "Soil pH (1:2.5): 7.45",
            "Electrical Conductivity (EC): 0.58 dS/m",
            "Organic Carbon (OC): 0.54 %",
            "Soil Moisture: 38 % VWC",
            "Mean Temperature: 29.0 C",
            "Annual Rainfall: 760 mm",
        ],
        pdf_path,
    )

    png_path = SAMPLES_DIR / "konkan_laterite_scan.png"
    _build_sample_png(
        [
            "WESTERN GHATS AGRONOMY LAB CARD",
            "Location: Ratnagiri, Maharashtra (Konkan)",
            "Soil Type: Laterite Soil",
            "Cropping Season: Perennial",
            "Available Nitrogen (N): 104 kg/ha",
            "Available Phosphorus (P): 31 kg/ha",
            "Available Potassium (K): 44 kg/ha",
            "Soil pH: 5.5",
            "Electrical Conductivity (EC): 0.24 dS/m",
            "Organic Carbon (OC): 1.28 %",
            "Soil Moisture: 62 % VWC",
            "Annual Rainfall: 2150 mm",
        ],
        png_path,
    )

    return [pdf_path, png_path]


if __name__ == "__main__":
    created = generate_all_samples()
    for p in created:
        print(f"Generated sample report: {p}")
