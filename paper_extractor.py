"""
exam_extractor/extract_questions.py
=====================================
Modular pipeline to extract exam questions from UTPedia PDFs.

Architecture:
  PDFRenderer  →  BaseExtractor (swappable)  →  QuestionParser  →  OutputWriter

Swap the model by changing EXTRACTOR_BACKEND in config.py (or via CLI --backend).
The output questions.json schema never changes regardless of which backend is used.

Install:
  pip install pdf2image pillow tqdm transformers accelerate torch
  # For Qwen2-VL backend also:  pip install qwen-vl-utils
  # System dep for pdf2image:   apt install poppler-utils  (Linux)
  #                              brew install poppler       (Mac)

Usage:
  python extract_questions.py
  python extract_questions.py --backend qwen2vl --papers-dir downloaded_papers
  python extract_questions.py --backend ollama  --ollama-model qwen2-vl
  python extract_questions.py --limit 5 --out questions.json
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Optional heavy imports (loaded lazily per backend) ───────────────────────
try:
    from PIL import Image
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    papers_dir: str        = "downloaded_papers"
    output_file: str       = "questions.json"
    backend: str           = "qwen2vl"   # qwen2vl | ollama | openai_compat
    max_pages: int         = 40          # safety cap per PDF
    dpi: int               = 360         # render resolution (higher = better OCR)
    limit: int             = 0           # 0 = process all
    log_level: str         = "INFO"

    # ── Qwen2-VL specific ──────────────────────────────────────────────────
    qwen_model_id: str     = "Qwen/Qwen2-VL-7B-Instruct"

    # ── Ollama specific ────────────────────────────────────────────────────
    ollama_base_url: str   = "http://localhost:11434"
    ollama_model: str      = "qwen2-vl"

    # ── OpenAI-compatible (e.g. LM Studio, vLLM) ──────────────────────────
    openai_base_url: str   = "http://localhost:1234/v1"
    openai_api_key: str    = "lm-studio"   # dummy key for local servers
    openai_model: str      = "local-model"


# ─────────────────────────────────────────────────────────────────────────────
# 2.  CANONICAL OUTPUT SCHEMA  (never changes – backends must conform to this)
# ─────────────────────────────────────────────────────────────────────────────

"""
questions.json top-level structure
{
  "schema_version": "1.0",
  "papers": [
    {
      "course":    "AAB1013 - Physical Chemistry for Materials",
      "eprint_id": "28379",
      "source_pdf": "downloaded_papers/.../paper.pdf",
      "course_info": {
        "course_code": "AAB1013",
        "course_name": "Physical Chemistry for Materials",
        "semester": "September 2022",
        "date": "12 December 2022",
        "duration": "3 Hours"
      },
      "questions": [
        {
          "number": "1",
          "marks": 26,
          "text": "",
          "sub_questions": [
            {
              "id": "1.a",
              "text": "...",
              "marks": 10,
              "image_bounds": null,
              "sub_questions": [
                {
                  "id": "1.a.i",
                  "text": "...",
                  "marks": 4,
                  "image_bounds": null,
                  "sub_questions": []
                }
              ]
            }
          ]
        }
      ],
      "extraction_meta": {
        "backend": "qwen2vl",
        "model_id": "Qwen/Qwen2-VL-7B-Instruct",
        "pages_processed": 4
      }
    }
  ]
}
"""

SCHEMA_VERSION = "1.0"

EXTRACTION_PROMPT = """\
You are an expert exam paper parser.

Your task: extract ALL questions and sub-questions from this exam paper image.

Return ONLY a valid JSON object — no markdown fences, no explanation.

JSON schema to follow EXACTLY:
{
  "course_info": {
    "course_code": "<string>",
    "course_name": "<string>",
    "semester": "<string>",
    "date": "<string>",
    "duration": "<string>"
  },
  "questions": [
    {
      "number": "<string, e.g. '1'>",
      "marks": <integer or null>,
      "text": "<top-level question stem or empty string>",
      "sub_questions": [
        {
          "id": "<string, e.g. '1.a' or '1.a.i'>",
          "text": "<full question text, use LaTeX for math/chemistry>",
          "marks": <integer or null>,
          "image_bounds": <null or {"page": int, "x": int, "y": int, "w": int, "h": int}>,
          "sub_questions": []
        }
      ]
    }
  ]
}

Rules:
- Preserve the exact nesting depth: 1 → 1.a → 1.a.i
- Write all math and chemical formulas in LaTeX (e.g. $N_2 + 3H_2 \\rightarrow 2NH_3$)
- For any diagram/figure referenced, populate image_bounds with approximate pixel coords
- If a field is unknown, use null
- Output ONLY the JSON object
"""


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PDF RENDERER  (shared by all backends)
# ─────────────────────────────────────────────────────────────────────────────

class PDFRenderer:
    """Converts PDF pages to PIL Images."""

    def __init__(self, dpi: int = 200, max_pages: int = 20):
        if not PDF2IMAGE_AVAILABLE:
            raise ImportError(
                "pdf2image and Pillow are required.\n"
                "Run: pip install pdf2image pillow\n"
                "And: apt install poppler-utils  (Linux) or brew install poppler (Mac)"
            )
        self.dpi = dpi
        self.max_pages = max_pages

    def render(self, pdf_path: Path) -> list[Image.Image]:
        pages = convert_from_path(
            str(pdf_path),
            dpi=self.dpi,
            first_page=1,
            last_page=self.max_pages,
        )
        return pages

    @staticmethod
    def to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
        import io
        buf = io.BytesIO()
        image.save(buf, format=fmt)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  EXTRACTOR BASE CLASS  (all backends implement this interface)
# ─────────────────────────────────────────────────────────────────────────────

class BaseExtractor(ABC):
    """Abstract extractor – swap models by subclassing this."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        ...

    @property
    @abstractmethod
    def model_id(self) -> str:
        ...

    @abstractmethod
    def extract(self, pages: list[Image.Image]) -> dict:
        """
        Given rendered PDF pages, return a dict conforming to the canonical schema
        (course_info + questions list).
        """
        ...

    def _parse_json_response(self, raw: str) -> dict:
        """Strip markdown fences and parse JSON; raise ValueError on failure."""
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Model returned invalid JSON: {e}\n---\n{cleaned[:500]}") from e


# ─────────────────────────────────────────────────────────────────────────────
# 5.  BACKEND IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

class Qwen2VLExtractor(BaseExtractor):
    """
    Local Qwen2-VL via HuggingFace transformers.
    Downloads ~15 GB on first run.
    Requirements: pip install transformers accelerate torch qwen-vl-utils
    """

    def __init__(self, model_id: str = "Qwen/Qwen2-VL-7B-Instruct"):
        self._model_id = model_id
        self._model = None
        self._processor = None

    @property
    def backend_name(self) -> str:
        return "qwen2vl"

    @property
    def model_id(self) -> str:
        return self._model_id

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            from qwen_vl_utils import process_vision_info  # noqa: F401
        except ImportError as e:
            raise ImportError(
                f"Missing dependency: {e}\n"
                "Run: pip install transformers accelerate torch qwen-vl-utils"
            ) from e

        import torch
        logging.info(f"Loading {self._model_id} ...")
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self._model_id, torch_dtype="auto", device_map="auto"
        )
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        logging.info("Model loaded.")

    def extract(self, pages: list[Image.Image]) -> dict:
        from qwen_vl_utils import process_vision_info
        self._load()

        content: list[dict] = []
        for i, page in enumerate(pages):
            content.append({"type": "image", "image": page})

        content.append({"type": "text", "text": EXTRACTION_PROMPT})

        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, padding=True, return_tensors="pt"
        ).to(self._model.device)

        with __import__("torch").no_grad():
            generated = self._model.generate(**inputs, max_new_tokens=4096)
        raw = self._processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]

        return self._parse_json_response(raw)


class OllamaExtractor(BaseExtractor):
    """
    Calls a locally running Ollama server (e.g. `ollama run qwen2-vl`).
    Requirements: pip install requests   (Ollama must be running separately)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2-vl",
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model

    @property
    def backend_name(self) -> str:
        return "ollama"

    @property
    def model_id(self) -> str:
        return self._model

    def extract(self, pages: list[Image.Image]) -> dict:
        import requests  # stdlib-ish, always available in this project

        images_b64 = [PDFRenderer.to_base64(p) for p in pages]

        payload = {
            "model": self._model,
            "prompt": EXTRACTION_PROMPT,
            "images": images_b64,
            "stream": False,
            "options": {"num_predict": 4096},
        }

        resp = requests.post(
            f"{self._base_url}/api/generate",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "")
        return self._parse_json_response(raw)


class OpenAICompatExtractor(BaseExtractor):
    """
    Works with any OpenAI-compatible local server:
      - LM Studio  (http://localhost:1234/v1)
      - vLLM       (http://localhost:8000/v1)
      - llama.cpp server
    Requirements: pip install openai
    """

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "lm-studio",
        model: str = "local-model",
    ):
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._client = None

    @property
    def backend_name(self) -> str:
        return "openai_compat"

    @property
    def model_id(self) -> str:
        return self._model

    def _load(self):
        if self._client is not None:
            return
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("Run: pip install openai") from e
        self._client = OpenAI(base_url=self._base_url, api_key=self._api_key)

    def extract(self, pages: list[Image.Image]) -> dict:
        self._load()

        content: list[dict] = []
        for page in pages:
            b64 = PDFRenderer.to_base64(page)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": EXTRACTION_PROMPT})

        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            max_tokens=4096,
        )
        raw = resp.choices[0].message.content
        return self._parse_json_response(raw)


# ── Registry: maps backend name → factory function ───────────────────────────

def build_extractor(cfg: Config) -> BaseExtractor:
    """
    Central factory.  To add a new model, add a class above and register it here.
    """
    registry: dict[str, Any] = {
        "qwen2vl": lambda: Qwen2VLExtractor(model_id=cfg.qwen_model_id),
        "ollama":  lambda: OllamaExtractor(
            base_url=cfg.ollama_base_url, model=cfg.ollama_model
        ),
        "openai_compat": lambda: OpenAICompatExtractor(
            base_url=cfg.openai_base_url,
            api_key=cfg.openai_api_key,
            model=cfg.openai_model,
        ),
    }
    if cfg.backend not in registry:
        raise ValueError(
            f"Unknown backend '{cfg.backend}'. "
            f"Available: {list(registry.keys())}"
        )
    return registry[cfg.backend]()


# ─────────────────────────────────────────────────────────────────────────────
# 6.  SCHEMA VALIDATOR  (lightweight – no extra deps)
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_sub_questions(obj: dict) -> dict:
    """Recursively ensure sub_questions is always a list."""
    obj.setdefault("sub_questions", [])
    obj.setdefault("marks", None)
    obj.setdefault("image_bounds", None)
    for sq in obj["sub_questions"]:
        _ensure_sub_questions(sq)
    return obj


def validate_and_normalise(raw: dict) -> dict:
    """
    Enforce canonical schema.  Missing keys get sensible defaults so downstream
    consumers always see the same structure regardless of model quirks.
    """
    out = {
        "course_info": raw.get("course_info") or {
            "course_code": None,
            "course_name": None,
            "semester": None,
            "date": None,
            "duration": None,
        },
        "questions": [],
    }
    for q in raw.get("questions", []):
        q.setdefault("number", None)
        q.setdefault("marks", None)
        q.setdefault("text", "")
        q.setdefault("sub_questions", [])
        for sq in q["sub_questions"]:
            _ensure_sub_questions(sq)
        out["questions"].append(q)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PAPER DISCOVERY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PaperRecord:
    pdf_path: Path
    course_folder: str
    eprint_id: str


def discover_papers(papers_dir: Path) -> list[PaperRecord]:
    records: list[PaperRecord] = []
    for course_dir in sorted(papers_dir.iterdir()):
        if not course_dir.is_dir():
            continue
        for eprint_dir in sorted(course_dir.glob("eprint_*")):
            pdf = eprint_dir / "paper.pdf"
            if not pdf.exists():
                logging.debug(f"Skipping metadata-only folder: {eprint_dir}")
                continue
            records.append(PaperRecord(
                pdf_path=pdf,
                course_folder=course_dir.name,
                eprint_id=eprint_dir.name.replace("eprint_", ""),
            ))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# 8.  OUTPUT WRITER
# ─────────────────────────────────────────────────────────────────────────────

class OutputWriter:
    def __init__(self, path: Path):
        self.path = path
        self._data: dict = {"schema_version": SCHEMA_VERSION, "papers": []}
        # Resume from existing file
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
                if existing.get("schema_version") == SCHEMA_VERSION:
                    self._data = existing
                    logging.info(
                        f"Resuming: {len(self._data['papers'])} papers already in output."
                    )
            except Exception:
                pass

    @property
    def processed_ids(self) -> set[str]:
        return {p["eprint_id"] for p in self._data["papers"]}

    def append(self, record: PaperRecord, content: dict, meta: dict):
        entry = {
            "course":       record.course_folder,
            "eprint_id":    record.eprint_id,
            "source_pdf":   str(record.pdf_path),
            "course_info":  content["course_info"],
            "questions":    content["questions"],
            "extraction_meta": meta,
        }
        self._data["papers"].append(entry)
        self._flush()

    def _flush(self):
        self.path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


# ─────────────────────────────────────────────────────────────────────────────
# 9.  PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(cfg: Config):
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    papers_dir = Path(cfg.papers_dir)
    if not papers_dir.exists():
        logging.error(f"Papers directory not found: {papers_dir}")
        sys.exit(1)

    renderer  = PDFRenderer(dpi=cfg.dpi, max_pages=cfg.max_pages)
    extractor = build_extractor(cfg)
    writer    = OutputWriter(Path(cfg.output_file))

    papers = discover_papers(papers_dir)
    if cfg.limit:
        papers = papers[: cfg.limit]

    already_done   = writer.processed_ids
    pending        = [p for p in papers if p.eprint_id not in already_done]
    skipped_count  = len(papers) - len(pending)

    logging.info(
        f"Found {len(papers)} PDFs  |  "
        f"{skipped_count} already extracted  |  "
        f"{len(pending)} to process  |  "
        f"backend={cfg.backend}"
    )

    iterator = (
        tqdm(pending, desc="Extracting", unit="pdf")
        if TQDM_AVAILABLE else pending
    )

    ok_count = fail_count = 0

    for record in iterator:
        try:
            logging.info(f"→  {record.course_folder} / eprint_{record.eprint_id}")

            # Step 1: render PDF to images
            pages = renderer.render(record.pdf_path)
            logging.debug(f"   Rendered {len(pages)} page(s)")

            # Step 2: run extraction model
            raw_result = extractor.extract(pages)

            # Step 3: normalise to canonical schema
            normalised = validate_and_normalise(raw_result)

            # Step 4: persist immediately (crash-safe)
            writer.append(
                record,
                normalised,
                meta={
                    "backend":          extractor.backend_name,
                    "model_id":         extractor.model_id,
                    "pages_processed":  len(pages),
                },
            )
            ok_count += 1
            logging.info(
                f"   ✓  {len(normalised['questions'])} question(s) extracted"
            )

        except Exception as exc:
            fail_count += 1
            logging.error(
                f"   ✗  Failed on {record.pdf_path}: {exc}\n"
                + traceback.format_exc()
            )

    logging.info(
        f"\nDone — succeeded: {ok_count}  failed: {fail_count}  "
        f"output: {Path(cfg.output_file).resolve()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 10.  CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> Config:
    p = argparse.ArgumentParser(
        description="Extract exam questions from UTPedia PDFs into questions.json"
    )
    p.add_argument("--papers-dir",   default="downloaded_papers")
    p.add_argument("--out",          default="questions.json",    dest="output_file")
    p.add_argument("--backend",      default="qwen2vl",
                   choices=["qwen2vl", "ollama", "openai_compat"],
                   help="Which model backend to use")
    p.add_argument("--limit",        type=int, default=0,
                   help="Process at most N PDFs (0 = all)")
    p.add_argument("--dpi",          type=int, default=200)
    p.add_argument("--max-pages",    type=int, default=20,        dest="max_pages")
    p.add_argument("--log-level",    default="INFO",              dest="log_level")

    # Qwen2-VL
    p.add_argument("--qwen-model",   default="Qwen/Qwen2-VL-7B-Instruct",
                   dest="qwen_model_id")

    # Ollama
    p.add_argument("--ollama-url",   default="http://localhost:11434",
                   dest="ollama_base_url")
    p.add_argument("--ollama-model", default="qwen2-vl",
                   dest="ollama_model")

    # OpenAI-compat
    p.add_argument("--oai-url",      default="http://localhost:1234/v1",
                   dest="openai_base_url")
    p.add_argument("--oai-key",      default="lm-studio",
                   dest="openai_api_key")
    p.add_argument("--oai-model",    default="local-model",
                   dest="openai_model")

    args = p.parse_args()
    return Config(**vars(args))


if __name__ == "__main__":
    cfg = parse_args()
    run_pipeline(cfg)