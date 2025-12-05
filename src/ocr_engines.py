import easyocr
import pytesseract
import cv2
from PIL import Image
import numpy as np

class EasyOCREngine:
    def __init__(self, langs=['en']):
        self.reader = easyocr.Reader(langs, gpu=False)

    def extract_text(self, image):
        # image: numpy array (BGR)
        res = self.reader.readtext(image, detail=0)
        return "\n".join(res)

class TesseractOCREngine:
    def __init__(self, lang='eng'):
        self.lang = lang

    def extract_text(self, image):
        # image: numpy array (BGR)
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        text = pytesseract.image_to_string(pil, lang=self.lang)
        return text
