import torch
from colpali_engine.models import ColPali
from colpali_engine.processing import ColPaliProcessor
from PIL import Image
import numpy as np
import cv2
import os

class ColPaliRegionExtractor:
    def __init__(self, model_name="vidore/colpali", device=None):
        self.model = ColPali.from_pretrained(model_name)
        self.processor = ColPaliProcessor.from_pretrained(model_name)
        self.device = device

    def get_relevance_map(self, image_path, query="text region"):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=query, images=image, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**inputs)
        # assume model returns relevance_map tensor [1, H, W]
        scores = out.relevance_map[0].cpu().numpy()
        return scores

    def extract_regions(self, scores, threshold=0.5, min_area=5000):
        # binarize
        mask = (scores > threshold).astype('uint8')*255
        # morphological close to join small gaps
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # connected components
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            x,y,w,h = cv2.boundingRect(c)
            area = w*h
            if area >= min_area:
                boxes.append((x,y,x+w,y+h, area))
        # sort top-to-bottom, left-to-right
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        return boxes

    def save_heatmap_overlay(self, image_path, scores, out_path, alpha=0.6):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        # resize scores to image size
        sm = cv2.resize(scores, (w, h))
        heat = cv2.applyColorMap((sm*255).astype('uint8'), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(heat, alpha, img, 1-alpha, 0)
        cv2.imwrite(out_path, overlay)
