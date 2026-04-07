import json
import base64
import requests
import fitz  # PyMuPDF
from pathlib import Path

# --- Configuration ---
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma4:e4b"
INPUT_DIR = Path("data")

# --- Prompts ---

# 1. Page-by-Page Extraction Prompt
EXTRACTION_PROMPT = """
You are an expert, universal exam paper parser. 
You are currently looking at PAGE {page_number} of the exam paper.
Convert the visual content of THIS PAGE into a structured JSON format.

CRITICAL DIRECTIVES:
1. EXTRACT EVERYTHING: Extract every single question, sub-question, and appendix visible on THIS PAGE.
2. SPANNING QUESTIONS: If a question is cut off to the next page, extract exactly what you see. The editor will merge it later.
3. FLOW INTEGRITY: If a sub-question (e.g., 2.b) is interrupted by an equation image or table, extract the text before and after as part of that same ID.
4. LARGE REFERENCE TABLES: Do NOT transcribe individual data rows of massive tables (e.g., thermodynamic properties). Instead, capture the title and provide the bounding box in "page_appendices".
5. LATEX & ESCAPING: Output strictly valid JSON. Double-escape all LaTeX (e.g., \\\\frac{{A}}{{B}}, \\\\sum). Escape double quotes (\\") and newlines (\\n).
6. PAGE TRACKING: You MUST include "page": {page_number} for every question and appendix you find.
7. QUESTION NUMBERING: Numbers -> Alphabets -> Roman Numerals. Make sure to extract the numbering correctly.

REQUIRED JSON SCHEMA FOR THIS PAGE:
{{
  "course_info": {{
    "course_code": "Extract if visible, else null",
    "course_name": "Extract if visible, else null",
    "semester": "Extract if visible, else null",
    "date": "Extract if visible, else null",
    "duration": "Extract if visible, else null"
  }},
  "page_questions": [
    {{
      "number": "1", 
      "page": {page_number},
      "marks": 25,
      "text": "Question text here...",
      "image_references": ["Figure 1"],
      "sub_questions": [
        {{
          "id": "1.a",
          "marks": 5,
          "text": "Sub-question text...",
          "image_bounds": null
        }},
        {{
          "id": "1.a.i",
          "marks": 5,
          "text": "Sub-question text...",
          "image_bounds": null
        }}
      ]
    }}
  ],
  "page_appendices": [
    {{
      "title": "Appendix I: List of Formula",
      "page": {page_number},
      "sections": [],
      "image_bounds": null
    }}
  ]
}}

RULES FOR IMAGES/TABLES/FIGURES (CRITICAL):
1. If a figure, diagram, or table is VISIBLE ON THIS PAGE, you MUST provide an "image_bounds" object.
2. For "image_bounds":
   - "page": MUST be {page_number}
   - "type": "figure" or "table"
   - "description": Brief visual description.
   - "x", "y", "w", "h": Estimate the bounding box as approximate relative coordinates (0.0 to 1.0) where (0,0) is top-left. (e.g., "x": 0.1, "y": 0.5, "w": 0.8, "h": 0.3).
3. If no image/table is present for a specific question, set "image_bounds" strictly to null.
"""

# 2. LLM Consolidation Prompt
CONSOLIDATION_PROMPT = """
You are an expert exam paper editor. 
Below is a raw, fragmented JSON array containing data extracted page-by-page from an exam.
Because it was extracted page-by-page, some questions are split in half across different pages, and some appendices are fragmented.

YOUR TASK:
1. Merge fragmented questions: If a question starts on one page and ends on the next, concatenate the text and sub-questions perfectly into a single question object.
2. Deduplicate: Ensure there is only one object for "Question 1", one for "Question 2", etc.
3. Page Tracking: You MUST preserve the starting "page" number for every question and appendix based on the raw fragmented data.
4. Preserve Bounding Boxes: You MUST keep all "image_bounds" exactly as they were provided in the raw data. Do not lose the x, y, w, h positions or the page numbers.
5. Output STRICTLY valid JSON matching the schema below. Double-escape all LaTeX (\\\\sum, \\\\frac).
6. QUESTION NUMBERING: Numbers -> Alphabets -> Roman Numerals. Make sure to do the numbering correctly.
7. APPENDIX: Text that are only equations, figure, or table without question is likely appendix, please treat it as so.

FINAL REQUIRED OUTPUT SCHEMA:
{
  "course_info": {
    "course_code": "Merged code",
    "course_name": "Merged name",
    "semester": "Merged semester",
    "date": "Merged date",
    "duration": "Merged duration"
  },
  "questions": [
    {
      "number": "1", 
      "page": 2,
      "marks": 25,
      "text": "Full concatenated question text...",
      "image_references": ["Figure 1"],
      "sub_questions": [
        {
          "id": "1.a",
          "marks": 5,
          "text": "Sub-question text...",
          "image_bounds": {
             "page": 2,
             "x": 0.1, "y": 0.2, "w": 0.8, "h": 0.4,
             "type": "figure",
             "description": "..."
          }
        },
        {
          "id": "1.a.i",
          "marks": 5,
          "text": "Sub-question text...",
          "image_bounds": {
             "page": 2,
             "x": 0.1, "y": 0.2, "w": 0.8, "h": 0.4,
             "type": "figure",
             "description": "..."
          }
        }
      ]
    }
  ],
  "appendices": [
    {
      "title": "Merged Appendix Title",
      "page": 15,
      "sections": [],
      "image_bounds": null
    }
  ]
}

RAW FRAGMENTED DATA TO CONSOLIDATE:
{raw_data}
"""

def pdf_to_base64_images(pdf_path: Path) -> list[str]:
    """Renders all PDF pages into base64 images."""
    print(f"📄 Rendering {pdf_path.name} to images...")
    base64_images = []
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            base64_images.append(base64.b64encode(pix.tobytes("png")).decode('utf-8'))
        doc.close()
    except Exception as e:
        print(f"❌ PyMuPDF Error: {e}")
    return base64_images

def call_ollama(prompt: str, images: list[str] = None, num_ctx: int = 8192, temp: float = 0.1) -> dict:
    """Helper function to call Ollama, handling both Vision (Pass 1) and Text (Pass 2) steps with auto-retry."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json", 
        "options": {
            "temperature": temp,
            "top_p": 0.95,
            "num_ctx": num_ctx,
            "num_predict": 16384 # Allow massive outputs
        }
    }
    
    if images:
        payload["images"] = images

    max_retries = 3
    for attempt in range(max_retries):
        try:
            # 15 minute timeout for massive consolidation tasks
            response = requests.post(OLLAMA_URL, json=payload, timeout=900)
            response.raise_for_status()
            result_text = response.json().get("response", "").strip()
            return json.loads(result_text, strict=False)
        except requests.exceptions.RequestException as e:
            print(f"   ❌ API Error: {e}")
            break 
        except json.JSONDecodeError:
            print(f"   ⚠️ JSON Syntax Error (Attempt {attempt + 1}/{max_retries}). Retrying...")
            if attempt == max_retries - 1:
                return {}
    return {}

def main():
    if not INPUT_DIR.exists():
        print(f"📂 Directory '{INPUT_DIR}' not found. Please create it and add PDFs.")
        return

    pdf_files = list(INPUT_DIR.rglob("*.pdf"))
    if not pdf_files:
        print(f"⚠️ No PDFs found in {INPUT_DIR}")
        return

    for pdf_path in pdf_files:
        print(f"\n{'='*50}")
        print(f"Processing: {pdf_path.relative_to(INPUT_DIR.parent)}")
        
        output_file = pdf_path.parent / "questions.json"
        if output_file.exists():
            print(f"⏭️  Already processed. Skipping.")
            continue
        
        images = pdf_to_base64_images(pdf_path)
        if not images:
            continue
            
        # ==========================================
        # PASS 1: Extract 1 page at a time (Vision)
        # ==========================================
        raw_fragments = []
        for i, base64_image in enumerate(images):
            page_num = i + 1
            print(f"   👁️ Extracting visual data from Page {page_num}/{len(images)}...")
            
            prompt = EXTRACTION_PROMPT.format(page_number=page_num)
            parsed_json = call_ollama(prompt=prompt, images=[base64_image], num_ctx=4096, temp=0.1)
            
            if parsed_json:
                raw_fragments.append(parsed_json)

        # ==========================================
        # PASS 2: Consolidate with the Model (Text)
        # ==========================================
        if raw_fragments:
            print(f"   🧠 Sending {len(raw_fragments)} pages of raw data to Gemma for final consolidation...")
            
            # Dump the list of dicts into a formatted JSON string to feed to the LLM
            raw_data_string = json.dumps(raw_fragments, indent=2)
            
            # Use .replace() to avoid string formatting issues with the JSON schema
            consolidation_prompt = CONSOLIDATION_PROMPT.replace("{raw_data}", raw_data_string)
            
            # Call Ollama text-only (no images), using a massive 64K context window to hold all the fragments
            final_data = call_ollama(prompt=consolidation_prompt, images=None, num_ctx=65536, temp=0.0)
            
            if final_data:
                paper_data = {
                    "schema_version": "2.1",
                    "papers": [{
                        "source_pdf": str(pdf_path),
                        "course_info": final_data.get("course_info", {}),
                        "questions": final_data.get("questions", []),
                        "appendices": final_data.get("appendices", [])
                    }]
                }
                
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(paper_data, f, indent=2, ensure_ascii=False)
                print(f"✅ SUCCESS! Saved perfectly consolidated JSON to {output_file.name}")
            else:
                print("❌ Consolidation failed to produce valid JSON.")

if __name__ == "__main__":
    main()