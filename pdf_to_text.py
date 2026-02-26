import os
from dotenv import load_dotenv
import base64
from dataclasses import dataclass
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz  # PyMuPDFのやつらしい
from openai import OpenAI

@dataclass
class OcrConfig:
    model: str = "gpt-5-mini"  # 画像入力対応モデル
    dpi: int = 300               # 200-400目安
    max_pages: Optional[int] = None
    language_hint: str = "Japanese"
    output_format: str = "plain"

def pdf_to_page_png_b64(pdf_path: str, dpi: int, max_pages: Optional[int] = None) -> List[str]:
    doc = fitz.open(pdf_path)
    b64_images: List[str] = []
    zoom = dpi / 72.0  # PDFは72dpi基準
    mat = fitz.Matrix(zoom, zoom)

    n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    for i in range(n):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False) # RGBで出力でたぶんOK
        png_bytes = pix.tobytes("png")
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        b64_images.append(b64)

    doc.close()
    return b64_images

def ocr_image_b64(client: OpenAI, model: str, b64_png: str, language_hint: str, output_format: str) -> str:
    format_instr = (
        "Return plain text only."
        if output_format == "plain"
        else "Return Markdown preserving headings, lists, and tables if present."
    )

    prompt = f"""
You are an OCR engine.
- Language: {language_hint}
- Extract ALL readable text from the image.
- Preserve reading order as naturally as possible.
- If the page has columns, read left column top-to-bottom, then right column top-to-bottom.
- Keep line breaks for headings/paragraphs.
- Do not add commentary.
- {format_instr}
""".strip()

    resp = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{b64_png}",
                    },
                ],
            }
        ],
    )

    try:
        text = resp.output_text
    except Exception:
        chunks = []
        for item in resp.output:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in ("output_text", "text"):
                    chunks.append(getattr(c, "text", ""))
        text = "\n".join(chunks).strip()

    return (text or "").strip()


def ocr_pdf(
    pdf_path: str,
    out_txt_path: str,
    cfg: OcrConfig,
) -> None:
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = OpenAI()

    page_imgs = pdf_to_page_png_b64(pdf_path, dpi=cfg.dpi, max_pages=cfg.max_pages)

    all_pages_text: List[str] = [None] * len(page_imgs)
    def ocr_task(idx_b64):
        idx, b64 = idx_b64
        print(f"OCR processing page {idx}...")
        text = ocr_image_b64(
            client=client,
            model=cfg.model,
            b64_png=b64,
            language_hint=cfg.language_hint,
            output_format=cfg.output_format,
        )
        print(f"Finished page {idx}")
        return idx, text

    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = [executor.submit(ocr_task, (idx, b64)) for idx, b64 in enumerate(page_imgs, start=1)]
        for future in as_completed(futures):
            idx, page_text = future.result()
            all_pages_text[idx-1] = f"== Page {idx} ==\n{page_text}\n"

    final_text = "\n".join(all_pages_text).rstrip() + "\n"
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(final_text)

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Image-based PDF -> OCR text via OpenAI Vision")
    p.add_argument("pdf", help="input PDF path")
    p.add_argument("-o", "--out", default="output.txt", help="output text file path")
    p.add_argument("--dpi", type=int, default=400)
    p.add_argument("--model", default="gpt-5-mini")
    p.add_argument("--max-pages", type=int, default=None)
    p.add_argument("--lang", default="Japanese")
    p.add_argument("--format", choices=["plain", "markdown"], default="plain")
    args = p.parse_args()

    cfg = OcrConfig(
        model=args.model,
        dpi=args.dpi,
        max_pages=args.max_pages,
        language_hint=args.lang,
        output_format=args.format,
    )
    print(f"Processing PDF: {args.pdf} with config: {cfg}")
    ocr_pdf(args.pdf, args.out, cfg)
    print(f"Wrote: {args.out}")
