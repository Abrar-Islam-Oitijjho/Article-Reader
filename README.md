# 📄 End-to-End PDF Extraction with ColPali + OCR

[![GitHub stars](https://img.shields.io/github/stars/YourUsername/YourRepo?style=social)](https://github.com/YourUsername/YourRepo/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/YourUsername/YourRepo?style=social)](https://github.com/YourUsername/YourRepo/network/members)
[![GitHub issues](https://img.shields.io/github/issues/YourUsername/YourRepo)](https://github.com/YourUsername/YourRepo/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/YourUsername/YourRepo)](https://github.com/YourUsername/YourRepo/commits/main)

A modern, lightweight pipeline for extracting structured text from scientific PDFs. Combines **ColPali** for region relevance scoring with **EasyOCR** or **Tesseract** for text recognition. Supports figure/caption detection, table extraction, and document-level semantic search.

---

## ⚡ Why This Project?
- Traditional OCR relies on handcrafted layout rules  
- **ColPali** highlights informative text regions automatically  
- Modular, extensible, and accurate PDF extraction workflow

---

## 🛠️ Workflow

1. Convert PDF pages to images  
2. Generate relevance heatmaps using ColPali  
3. Detect high-activation regions (multi-region support)  
4. Crop regions and apply OCR  
5. Classify regions: title, header, body, figure, table, footnote  
6. Export results to JSON  
7. (Optional) Build FAISS index for semantic search

**Architecture Diagram**

PDF ─→ Images ─→ ColPali → Regions ─→ OCR ─→ JSON Output


---

## 🎯 Key Features

- 🖼️ **Region Detection:** Multi-region detection with ColPali embeddings and connected-component analysis  
- 📝 **OCR:** EasyOCR or Tesseract (configurable)  
- 📊 **Table Extraction:** Cell-level OCR → CSV export  
- 🖼️ **Figure/Caption Detection:** Label figure regions and captions  
- 🏷️ **Region Classification:** Title, header, body, figure, table, footnote  
- 🌈 **Heatmap Visualization:** Overlay relevance per page  
- 🔍 **Semantic Search:** Embeddings + FAISS index over extracted regions  
- 📏 **JSON Export:** Preserves bounding boxes and metadata  
- 📊 **OCR Evaluation:** WER/CER if ground-truth is available  
- 🛠️ **Extensible Architecture:** Add new OCR engines or processing modules easily

---

## 🚀 Quick Start

1. Install requirements:
```bash
pip install -r requirements.txt

## Output

{
  "page_1": [
    {
      "region_id": 0,
      "bbox": [x1, y1, x2, y2],
      "text": "Extracted text..."
    }
  ]
}
