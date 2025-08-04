# OCR Tool using TrOCR and Tesseract

This is a simple OCR (Optical Character Recognition) tool built with Python using Microsoft's TrOCR model for handwritten text and Tesseract as a fallback.

## ✨ Features

- Detects and extracts handwritten or printed text from images
- Uses TrOCR (Transformer-based OCR by Microsoft) for high accuracy
- Falls back to Tesseract OCR when TrOCR doesn't detect anything
- Preprocesses images with OpenCV to enhance text recognition
- CLI-friendly script for easy local usage

## 📸 Sample Input

You can pass any `.jpg`, `.png`, or similar image file containing text. Handwritten or typed both are supported.

## 🛠️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
