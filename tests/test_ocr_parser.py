"""Tests for soil report text parsing, unit conversions, and image/PDF extraction."""

import io

from PIL import Image, ImageDraw

from ocr_parser.parser import extract_and_parse_report, parse_soil_report_text


def test_parse_soil_report_text_with_conversions_and_context():
    sample_text = """
    REGIONAL SOIL TESTING LABORATORY — NAGPUR
    Location: Nagpur, Maharashtra
    Soil Type: Black Cotton Soil
    Soil Texture: Clayey
    Cropping Season: Kharif
    Available Nitrogen (N): 50 ppm
    Available Phosphorus (P2O5): 110 kg/ha
    Available Potassium (K): 72 kg/ha
    Soil pH (1:2.5): 7.45
    Electrical Conductivity (EC): 520 µS/cm
    Organic Carbon (OC): 0.56 %
    Soil Moisture: 34 % VWC
    Mean Temperature: 28.5 °C
    Annual Rainfall: 78 cm
    """
    parsed = parse_soil_report_text(sample_text)
    fields = parsed["fields"]

    assert fields["N"]["value"] == 112.0  # 50 ppm * 2.24
    assert fields["N"]["converted"] is True
    assert fields["P"]["value"] == 47.96  # 110 P2O5 * 0.436
    assert fields["K"]["value"] == 72.0
    assert fields["pH"]["value"] == 7.45
    assert fields["EC"]["value"] == 0.52  # 520 µS/cm -> dS/m
    assert fields["OC"]["value"] == 0.56
    assert fields["moisture"]["value"] == 34.0
    assert fields["moisture"]["unit"] == "% VWC"
    assert fields["rainfall"]["value"] == 780.0  # 78 cm -> mm
    assert fields["soil_type"]["value"] == "Black Soil / Black Cotton Soil"
    assert fields["location"]["region"] == "Deccan Plateau"
    assert fields["season"]["value"] == "Kharif (Monsoon)"


def test_parse_moisture_tension_kpa_preserved():
    text = """
    Nitrogen (N): 88 kg/ha
    Phosphorus (P): 44 kg/ha
    Potassium (K): 52 kg/ha
    pH: 6.4
    Soil Water Tension: 45 kPa
    """
    parsed = parse_soil_report_text(text)
    assert parsed["fields"]["moisture"]["value"] == 45.0
    assert parsed["fields"]["moisture"]["unit"] == "kPa (Tension)"


def test_image_upload_pipeline_runs_gracefully():
    img = Image.new("RGB", (800, 400), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "SOIL LAB REPORT", fill="black")
    draw.text((30, 90), "Nitrogen (N): 95 kg/ha", fill="black")
    draw.text((30, 130), "Phosphorus (P): 48 kg/ha", fill="black")
    draw.text((30, 170), "Potassium (K): 55 kg/ha", fill="black")
    draw.text((30, 210), "Soil pH: 6.7", fill="black")
    draw.text((30, 250), "Soil Type: Red Soil", fill="black")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = extract_and_parse_report(buf.getvalue(), "test_lab_card.png")
    assert res["filename"] == "test_lab_card.png"
    assert res["extraction"]["pages_processed"] == 1
    assert "parsed" in res


def test_sample_pdf_and_png_reports():
    from pathlib import Path

    samples_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    pdf_path = samples_dir / "deccan_black_cotton_report.pdf"
    if pdf_path.exists():
        res_pdf = extract_and_parse_report(pdf_path.read_bytes(), pdf_path.name)
        s = res_pdf["parsed"]["suggested_payload"]
        assert s["N"] == 122.0
        assert s["P"] == 48.0
        assert s["K"] == 64.0
        assert s["pH"] == 7.45
        assert s["moisture"] == 38.0
        assert s["moisture_unit"] == "% VWC"
        assert s["soil_type"] == "Black Soil / Black Cotton Soil"
        assert s["region"] == "Deccan Plateau"

    png_path = samples_dir / "konkan_laterite_scan.png"
    if png_path.exists():
        res_png = extract_and_parse_report(png_path.read_bytes(), png_path.name)
        s_png = res_png["parsed"]["suggested_payload"]
        assert s_png["N"] == 104.0
        assert s_png["P"] == 31.0
        assert s_png["K"] == 44.0
        assert s_png["pH"] == 5.5
        assert s_png["moisture"] == 62.0
        assert s_png["moisture_unit"] == "% VWC"
        assert s_png["soil_type"] == "Laterite Soil"
        assert s_png["region"] == "Western Ghats & Konkan"

