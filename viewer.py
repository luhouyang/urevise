import streamlit as st
import json
import fitz  # PyMuPDF
from PIL import Image
from pathlib import Path

# --- Configuration ---
st.set_page_config(page_title="Exam QA Viewer", layout="wide")
DATA_DIR = Path("data")

# --- Helper Functions ---
def display_pdf_page(pdf_path: Path, page_num: int):
    """Renders a specific PDF page as a high-res image using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        # Ensure the page number is within valid bounds (1-indexed to 0-indexed)
        safe_page_idx = max(0, min(page_num - 1, len(doc) - 1))
        
        # Render the page (DPI 150 is a good balance for web viewing)
        page = doc[safe_page_idx]
        pix = page.get_pixmap(dpi=150)
        
        # Convert to a PIL Image so Streamlit can display it natively
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        st.image(img, caption=f"Page {safe_page_idx + 1} of {len(doc)}", use_container_width=True)
        doc.close()
    except Exception as e:
        st.error(f"Failed to render PDF page: {e}")

# --- Main App ---
def main():
    st.title("📄 Exam Extraction QA Viewer")

    if not DATA_DIR.exists():
        st.error(f"Could not find the '{DATA_DIR}' directory.")
        return

    json_files = list(DATA_DIR.rglob("questions.json"))
    if not json_files:
        st.warning("No 'questions.json' files found. Run your extraction script first!")
        return

    # ==========================================
    # 1. Sidebar: Paper Selection
    # ==========================================
    st.sidebar.header("1. Select Exam Paper")
    options = {f"{path.parent.parent.name} / {path.parent.name}": path for path in json_files}
    
    selected_paper = st.sidebar.selectbox("Paper:", options=list(options.keys()))
    selected_json_path = options[selected_paper]
    selected_pdf_path = selected_json_path.parent / "paper.pdf"

    try:
        with open(selected_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        paper_data = data.get("papers", [{}])[0]
    except Exception as e:
        st.error(f"Failed to load JSON: {e}")
        return

    # ==========================================
    # 2. Sidebar: Content Navigation
    # ==========================================
    st.sidebar.markdown("---")
    st.sidebar.header("2. Navigate Content")
    
    questions = paper_data.get("questions", [])
    appendices = paper_data.get("appendices", [])
    
    nav_items = {}
    
    # Safely get the page number, defaulting to 1 if it's missing
    for q in questions:
        q_num = q.get('number', '?')
        nav_items[f"Question {q_num}"] = {"data": q, "page": q.get("page", 1)}
        
    for app in appendices:
        title = app.get('title', 'Unnamed')
        if len(title) > 30: title = title[:27] + "..."
        nav_items[f"Appendix: {title}"] = {"data": app, "page": app.get("page", 1)}

    if nav_items:
        selected_item_key = st.sidebar.radio("Jump to:", list(nav_items.keys()))
        current_page = nav_items[selected_item_key]["page"]
        selected_data = nav_items[selected_item_key]["data"]
    else:
        st.sidebar.info("No questions or appendices found in this JSON.")
        current_page = 1
        selected_data = paper_data

    # ==========================================
    # 3. Main Layout: Side-by-Side View
    # ==========================================
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Source Document")
        if selected_pdf_path.exists():
            display_pdf_page(selected_pdf_path, current_page)
        else:
            st.error("Source PDF not found in this directory.")

    with col2:
        if nav_items:
            st.subheader(f"Extracted Data: {selected_item_key}")
            st.json(selected_data, expanded=True)
        
        st.markdown("---")
        with st.expander("View Full Document JSON"):
            st.json(data)
            
            with open(selected_json_path, "r", encoding="utf-8") as f:
                st.download_button(
                    label="📥 Download Full JSON",
                    data=f,
                    file_name=f"{selected_json_path.parent.name}_questions.json",
                    mime="application/json"
                )

if __name__ == "__main__":
    main()