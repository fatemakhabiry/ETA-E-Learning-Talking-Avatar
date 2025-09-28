import re
import pdfplumber
from docx import Document
from pptx import Presentation
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

def extract_pdf(path: str) -> str:
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text

def extract_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

def extract_pptx(path: str) -> str:
    prs = Presentation(path)
    text = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                text += shape.text + "\n"
    return text

def clean_text(text: str) -> str:
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'Page \d+ of \d+', '', text)
    return text

# Load model once
MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def summarize_text(text, max_len=200, min_len=60):
    # Prepend the task prefix for mT5
    inputs = tokenizer("summarize: " + text, 
                      return_tensors="pt", 
                      max_length=512, 
                      truncation=True,
                      padding=True)
    
    with torch.no_grad():
        summary_ids = model.generate(
            inputs.input_ids,
            max_length=max_len,
            min_length=min_len,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
    
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

if __name__ == "__main__":
    file_path = "Document.pdf"  

    if file_path.endswith(".pdf"):
        raw_text = extract_pdf(file_path)
    elif file_path.endswith(".docx"):
        raw_text = extract_docx(file_path)
    elif file_path.endswith(".pptx"):
        raw_text = extract_pptx(file_path)
    else:
        raise ValueError("Unsupported file type")

    cleaned = clean_text(raw_text)
    
    if len(cleaned.split()) < 10:
        print("Text is too short for summarization.")
        summary = cleaned
    else:
        summary = summarize_text(cleaned)

    print("Summary:", summary)

    with open("summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)