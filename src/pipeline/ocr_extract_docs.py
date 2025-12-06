"""
OCR pipeline for documentation PDFs (screenshots).

PDF (screenshots) -> images -> OCR -> cleaned text -> chunks -> CSV

Usage:
    python run_ocr_extract_docs.py --config configs/ocr_extract_docs.yaml
"""

import os
import io
import sys
import time
import logging
import argparse
from dataclasses import dataclass
from typing import Iterator, List, Dict, Optional, Tuple

import yaml
import fitz  # PyMuPDF
from PIL import Image
from paddleocr import PaddleOCR
import pandas as pd
from tqdm import tqdm


# -------------------------------------------------------------------
# Config dataclasses
# -------------------------------------------------------------------

@dataclass
class PathsConfig:
  raw_pdf_dir: str
  output_chunks_csv: str
  output_records_metadata_csv: str
  log_file: str


@dataclass
class OCRConfig:
  lang: str
  use_gpu: bool
  page_dpi: int
  max_pages_per_doc: Optional[int]


@dataclass
class ChunkingConfig:
  target_char_len: int
  overlap: int
  min_char_len: int


@dataclass
class FiltersConfig:
  min_ocr_text_len: int


@dataclass
class DocsConfig:
  paths: PathsConfig
  ocr: OCRConfig
  chunking: ChunkingConfig
  filters: FiltersConfig


# -------------------------------------------------------------------
# Config loading
# -------------------------------------------------------------------

def load_config(path: str) -> DocsConfig:
  with open(path, "r", encoding="utf-8") as f:
    raw = yaml.safe_load(f)

  paths = PathsConfig(
    raw_pdf_dir=raw["paths"]["raw_pdf_dir"],
    output_chunks_csv=raw["paths"]["output_chunks_csv"],
    output_records_metadata_csv=raw["paths"]["output_records_metadata_csv"],
    log_file=raw["paths"]["log_file"],
  )

  ocr = OCRConfig(
    lang=raw["ocr"].get("lang", "en"),
    use_gpu=bool(raw["ocr"].get("use_gpu", False)),
    page_dpi=int(raw["ocr"].get("page_dpi", 300)),
    max_pages_per_doc=raw["ocr"].get("max_pages_per_doc"),
  )

  chunking = ChunkingConfig(
    target_char_len=int(raw["chunking"]["target_char_len"]),
    overlap=int(raw["chunking"]["overlap"]),
    min_char_len=int(raw["chunking"]["min_char_len"]),
  )

  filters = FiltersConfig(
    min_ocr_text_len=int(raw["filters"]["min_ocr_text_len"]),
  )

  return DocsConfig(paths=paths, ocr=ocr, chunking=chunking, filters=filters)


# -------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------

def setup_logging(log_file: str) -> None:
  os.makedirs(os.path.dirname(log_file), exist_ok=True)
  logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
      logging.FileHandler(log_file, encoding="utf-8"),
      logging.StreamHandler(sys.stdout),
    ],
  )


log = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Utility: iterate PDFs
# -------------------------------------------------------------------

def iter_pdf_files(raw_pdf_dir: str) -> Iterator[str]:
  for root, _dirs, files in os.walk(raw_pdf_dir):
    for fn in files:
      if fn.lower().endswith(".pdf"):
        yield os.path.join(root, fn)


# -------------------------------------------------------------------
# PDF page -> PIL Image
# -------------------------------------------------------------------

def page_to_pil_image(page: fitz.Page, dpi: int) -> Image.Image:
  """
  Render a PyMuPDF page to a PIL Image at given DPI.
  """
  zoom = dpi / 72  # 72 dpi is default in PDF
  mat = fitz.Matrix(zoom, zoom)
  pix = page.get_pixmap(matrix=mat, alpha=False)  # no alpha
  img_bytes = pix.tobytes("png")
  img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
  return img


# -------------------------------------------------------------------
# OCR wrapper
# -------------------------------------------------------------------

def create_ocr_engine(cfg: OCRConfig) -> PaddleOCR:
  """
  Create a PaddleOCR engine.

  lang examples:
    - "es"
    - "en"
    - "en,es"  (multi-language)
  """
  log.info(
    f"Initializing PaddleOCR (lang={cfg.lang}, use_gpu={cfg.use_gpu})..."
  )

  ocr = PaddleOCR(
    lang=cfg.lang,
    use_gpu=cfg.use_gpu,
    use_angle_cls=False,
    show_log=False,
  )
  return ocr


def run_ocr_on_image(ocr: PaddleOCR, img: Image.Image) -> str:
  """
  Run OCR on a single image and return concatenated text.
  """
  # PaddleOCR expects ndarray-like input; PIL works via np.array
  import numpy as np

  img_np = np.array(img)
  result = ocr.ocr(img_np)

  lines: List[str] = []
  if not result:
    return ""

  # result is a list (for each image) of [ [ (box, (text, score)), ... ], ... ]
  for line in result:
    # Each line is a list of detections for the current image
    for det in line:
      text = det[1][0]
      lines.append(text)

  return "\n".join(lines)


# -------------------------------------------------------------------
# Text cleaning & chunking
# -------------------------------------------------------------------

def clean_text(text: str) -> str:
  """
  Light cleaning: strip, normalize spaces, remove obvious UI noise if needed.
  """
  if not text:
    return ""

  # Normalize newlines
  text = text.replace("\r\n", "\n").replace("\r", "\n")

  # Remove duplicated blank lines
  lines = [ln.strip() for ln in text.split("\n")]
  # Optionally filter lines with no alphanumeric chars
  cleaned_lines = [ln for ln in lines if any(c.isalnum() for c in ln)]

  text = "\n".join(cleaned_lines)

  # Collapse excessive whitespace (but keep newlines)
  import re

  # Replace multiple spaces with single
  text = re.sub(r"[ \t]+", " ", text)

  text = text.strip()
  return text


def chunk_text(
  text: str,
  cfg: ChunkingConfig,
  doc_id: str,
  page_index: int,
) -> List[Dict]:
  """
  Chunk text into overlapping character-level segments.
  """
  if not text:
    return []

  chunks: List[Dict] = []
  t = text
  n = len(t)
  target = cfg.target_char_len
  overlap = cfg.overlap
  min_len = cfg.min_char_len

  if n <= target:
    if n >= min_len:
      chunks.append(
        {
          "doc_id": doc_id,
          "page_index": page_index,
          "chunk_index": 0,
          "char_start": 0,
          "char_end": n,
          "chunk_text": t,
        }
      )
    return chunks

  # Sliding window
  start = 0
  chunk_idx = 0
  while start < n:
    end = min(start + target, n)
    chunk = t[start:end].strip()
    if len(chunk) >= min_len:
      chunks.append(
        {
          "doc_id": doc_id,
          "page_index": page_index,
          "chunk_index": chunk_idx,
          "char_start": start,
          "char_end": end,
          "chunk_text": chunk,
        }
      )
      chunk_idx += 1

    if end == n:
      break

    start = end - overlap  # move forward with overlap
    if start < 0:
      start = 0

  return chunks


# -------------------------------------------------------------------
# Main processing
# -------------------------------------------------------------------

def process_single_pdf(
  pdf_path: str,
  cfg: DocsConfig,
  ocr_engine: PaddleOCR,
) -> Tuple[List[Dict], List[Dict]]:
  """
  Process a single PDF:
    - render each page as image
    - OCR
    - clean text
    - chunk
  Returns:
    (chunks_rows, records_rows)
  """
  chunks_rows: List[Dict] = []
  records_rows: List[Dict] = []

  doc_id = os.path.relpath(pdf_path, cfg.paths.raw_pdf_dir)
  doc = fitz.open(pdf_path)

  num_pages = doc.page_count
  if cfg.ocr.max_pages_per_doc is not None:
    num_pages = min(num_pages, cfg.ocr.max_pages_per_doc)

  for page_idx in range(num_pages):
    page = doc.load_page(page_idx)
    img = page_to_pil_image(page, cfg.ocr.page_dpi)
    raw_text = run_ocr_on_image(ocr_engine, img)
    raw_len = len(raw_text)

    if raw_len < cfg.filters.min_ocr_text_len:
      log.debug(
        f"Skipping page {page_idx} of {doc_id}: too little OCR text ({raw_len} chars)"
      )
      continue

    cleaned = clean_text(raw_text)
    cleaned_len = len(cleaned)

    records_rows.append(
      {
        "doc_id": doc_id,
        "pdf_path": pdf_path,
        "page_index": page_idx,
        "raw_text_len": raw_len,
        "cleaned_text_len": cleaned_len,
      }
    )

    page_chunks = chunk_text(
      text=cleaned,
      cfg=cfg.chunking,
      doc_id=doc_id,
      page_index=page_idx,
    )
    chunks_rows.extend(page_chunks)

  doc.close()
  return chunks_rows, records_rows


def run_pipeline(cfg: DocsConfig) -> None:
  """
  End-to-end pipeline over all PDFs in raw_pdf_dir.
  """
  # Make sure output directories exist
  os.makedirs(os.path.dirname(cfg.paths.output_chunks_csv), exist_ok=True)
  os.makedirs(
    os.path.dirname(cfg.paths.output_records_metadata_csv),
    exist_ok=True,
  )

  pdf_files = list(iter_pdf_files(cfg.paths.raw_pdf_dir))
  log.info(f"Found {len(pdf_files)} PDFs under {cfg.paths.raw_pdf_dir}")

  if not pdf_files:
    log.warning("No PDFs found. Exiting.")
    return

  ocr_engine = create_ocr_engine(cfg.ocr)

  all_chunks: List[Dict] = []
  all_records: List[Dict] = []

  start_time = time.time()

  for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
    try:
      pdf_chunks, pdf_records = process_single_pdf(pdf_path, cfg, ocr_engine)
      all_chunks.extend(pdf_chunks)
      all_records.extend(pdf_records)
    except Exception as e:
      log.exception(f"Error processing {pdf_path}: {e}")

  # Save CSVs
  if all_chunks:
    chunks_df = pd.DataFrame(all_chunks)
    chunks_df.sort_values(
      by=["doc_id", "page_index", "chunk_index"],
      inplace=True,
    )
    chunks_df.to_csv(cfg.paths.output_chunks_csv, index=False, encoding="utf-8")
    log.info(
      f"Saved {len(chunks_df)} chunks to {cfg.paths.output_chunks_csv}"
    )
  else:
    log.warning("No chunks generated.")

  if all_records:
    records_df = pd.DataFrame(all_records)
    records_df.sort_values(
      by=["doc_id", "page_index"],
      inplace=True,
    )
    records_df.to_csv(
      cfg.paths.output_records_metadata_csv,
      index=False,
      encoding="utf-8",
    )
    log.info(
      f"Saved {len(records_df)} records to {cfg.paths.output_records_metadata_csv}"
    )
  else:
    log.warning("No page records generated.")

  elapsed = time.time() - start_time
  log.info(f"OCR pipeline completed in {elapsed:.1f} seconds.")
