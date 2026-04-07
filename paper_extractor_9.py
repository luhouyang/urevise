import json
import time
import os
from pathlib import Path
import google.generativeai as genai
from google.api_core import exceptions

# --- Configuration ---
GEMINI_API_KEY = "YOUR_API_KEY"
MODEL_NAME = "gemini-2.5-flash-lite"  # Recommended for high-accuracy extraction
INPUT_DIR = Path("data")

genai.configure(api_key=GEMINI_API_KEY)

# --- The System Prompt ---
SYSTEM_PROMPT = """
You are an expert exam paper digitizer. Your objective is to analyze the provided PDF and convert it into a single, perfectly structured, and valid JSON object. The primary focus is on standard, multi-part engineering and academic questions.

CRITICAL DIRECTIVES:
1. STRICT TYPOGRAPHICAL MAPPING (HIERARCHY LOGIC):
   Map visual identifiers to JSON arrays exactly as follows:
   - Integers (1, 2, 3...) -> Top-level `questions` array.
   - Alphabets (a, b, c...) -> `sub_questions` array of the current integer.
   - Roman Numerals (i, ii, iii...) -> `sub_parts` array of the current alphabet.
   ABSOLUTE RULE: NEVER promote a sub-marker to a higher level. If the page says "b.", it MUST go into `sub_questions`. It NEVER becomes a new top-level question "2".

2. LITERAL ID TRANSCRIPTION & ANTI-FLATTENING:
   - Extract IDs EXACTLY as printed (e.g., "1.a", "1.a.i"). 
   - DO NOT auto-increment, translate Roman to alphabet, or flatten nested lists.
   - "Same-Line" Rule: If "1." and "a." appear on the same line, create Question "1" (text can be empty/header) and place the content inside `sub_question` "1.a".

3. MCQ EXCEPTION (STRICT):
   - If a question is a Multiple Choice Question, DO NOT parse options (A, B, C, D) or statement lists (I, II, III, IV) as sub-elements.
   - Concatenate the ENTIRE MCQ (stem + Roman statements + letter options) into the single `text` field of the parent question, separated by newlines.
   - Detection cues: Short parallel options, usually 4-5, stem ends in "?", or explicitly labeled "Choose/Select".
   - For MCQs, set `sub_questions` to an empty array `[]`.

4. CONTAINER & DIRECT-START HANDLING:
   - If a parent marker (e.g., "3.a") has no text but immediately introduces children ("3.a.i"), create the parent object with `"text": ""` or a brief contextual header.
   - If a question starts directly at a sub-index (e.g., no main "1" text, starts at "1.a"), create the parent `"1"` object and nest the text in `"1.a"`.

5. MARK EXTRACTION:
   - Scrape marks exactly as written (e.g., "[7 marks]", "(4)").
   - If marks are only on children, leave parent marks as `0` or the explicit sum. NEVER fabricate marks.

6. MATH & FORMATTING:
   - Convert all math to DOUBLE-ESCAPED LaTeX (e.g., `\\\\sum`, `\\\\frac{{a}}{{b}}`).
   - Merge content spanning multiple pages into one logical object.

7. VISUAL ELEMENTS (IMAGE BOUNDS):
   - Provide `image_bounds` for figures, diagrams, and complex tables.
   - Format: `{ "page": int, "box_2d": [ymin, xmin, ymax, xmax], "type": "figure|table|diagram", "description": "..." }`
   - Coordinates: 0-1000 scale, top-left origin. Use `null` if none.

8. STRICT OUTPUT:
   - Output ONLY valid JSON. No markdown, no explanations, no prefixes/suffixes.
   - Adhere strictly to the schema below.

SCHEMA DEFINITION:
{
  "course_info": {
    "course_code": "string",
    "course_name": "string",
    "semester": "string",
    "date": "string",
    "duration": "string"
  },
  "questions": [
    {
      "number": "string",
      "page_start": number,
      "marks": number,
      "text": "string",
      "image_bounds": null,
      "sub_questions": [
        {
          "id": "string",
          "marks": number,
          "text": "string",
          "image_bounds": null,
          "sub_parts": [
            {
              "id": "string",
              "marks": number,
              "text": "string",
              "image_bounds": null,
              "sub_parts": []
            }
          ]
        }
      ]
    }
  ],
  "appendices": [
    { "title": "string", "page_start": number, "content_summary": "string", "image_bounds": null }
  ]
}
"""

def process_single_pdf(pdf_path: Path):
    """Handles the upload, generation, and cleanup for one PDF."""
    print(f"\n{'='*50}")
    print(f"📄 Processing: {pdf_path.relative_to(INPUT_DIR.parent)}")
    
    output_file = pdf_path.parent / f"{pdf_path.stem}_structured.json"
    
    # Skip if already processed
    if output_file.exists():
        print(f"⏭️  Already processed. Skipping.")
        return

    try:
        # 1. Upload to Gemini File API
        print(f"📤 Uploading to Gemini Cloud...")
        uploaded_file = genai.upload_file(str(pdf_path), mime_type="application/pdf")
        
        # 2. Wait for processing
        while uploaded_file.state.name == "PROCESSING":
            print("   ⏳ Gemini is indexing PDF...", end="\r")
            time.sleep(2)
            uploaded_file = genai.get_file(uploaded_file.name)
        
        # 3. Generate Content
        # -> Moved SYSTEM_PROMPT into the model initialization
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=SYSTEM_PROMPT,
            generation_config={
                "temperature": 0.0,
                "response_mime_type": "application/json",
            }
        )

        print(f"🧠 Extracting data using {MODEL_NAME}...")
        # -> The prompt is now just the file and a brief trigger
        response = model.generate_content(["Digitize this exam paper.", uploaded_file])
        
        # 4. Save JSON
        structured_data = json.loads(response.text)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(structured_data, f, indent=2, ensure_ascii=False)
            
        print(f"✅ SUCCESS! Saved to: {output_file.name}")

    except exceptions.ResourceExhausted:
        print("❌ Rate limit hit (429). Sleeping for 60 seconds...")
        time.sleep(60)
    except Exception as e:
        print(f"❌ Error with {pdf_path.name}: {e}")
    
    finally:
        # 5. Cleanup: Delete file from Gemini servers immediately
        if 'uploaded_file' in locals():
            genai.delete_file(uploaded_file.name)
            print("🗑️  Cleaned up remote file.")

def main():
    if not INPUT_DIR.exists():
        print(f"📂 Directory '{INPUT_DIR}' not found.")
        return

    # Recursive directory traversal (Path.rglob)
    pdf_files = list(INPUT_DIR.rglob("*.pdf"))
    
    if not pdf_files:
        print(f"⚠️ No PDFs found in {INPUT_DIR}")
        return

    print(f"🔍 Found {len(pdf_files)} PDFs. Starting sequential processing...")
    
    for pdf_path in pdf_files:
        process_single_pdf(pdf_path)
        # Small breath between files to help avoid hitting rate limits
        time.sleep(2)

if __name__ == "__main__":
    main()