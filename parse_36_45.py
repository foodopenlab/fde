"""policy.pdf 36~45쪽을 Docling(CPU, OCR/VLM 없음, 기본 파이프라인)으로 파싱 → md/p036.md ~ md/p045.md

실행: ./venv/bin/python parse_36_45.py
"""
import time
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

BASE = Path(__file__).parent
PDF_PATH = BASE / "data" / "policy.pdf"
OUT_DIR = BASE / "md"
FIRST, LAST = 36, 45


def main():
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    t0 = time.perf_counter()
    doc = conv.convert(str(PDF_PATH), page_range=(FIRST, LAST)).document
    print(f"변환 {time.perf_counter() - t0:.1f}s")

    OUT_DIR.mkdir(exist_ok=True)
    for p in range(FIRST, LAST + 1):
        md = doc.export_to_markdown(page_no=p)  # page_no는 원본 PDF 쪽 번호
        (OUT_DIR / f"p{p:03d}.md").write_text(md, encoding="utf-8")
        print(f"  p{p:03d}.md  {len(md)}자")


if __name__ == "__main__":
    main()
