import cv2
import numpy as np
import os
import csv

def detect_table_regions(image, min_area=20000):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # adaptive threshold
    th = cv2.adaptiveThreshold(~gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,15,-2)
    # detect horizontal and vertical lines
    horizontal = th.copy()
    vertical = th.copy()
    cols = horizontal.shape[1]
    horizontal_size = max(1, cols // 30)
    horizontal_structure = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size,1))
    horizontal = cv2.erode(horizontal, horizontal_structure)
    horizontal = cv2.dilate(horizontal, horizontal_structure)

    rows = vertical.shape[0]
    vertical_size = max(1, rows // 30)
    vertical_structure = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    vertical = cv2.erode(vertical, vertical_structure)
    vertical = cv2.dilate(vertical, vertical_structure)

    mask = horizontal + vertical
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if w*h >= min_area:
            boxes.append((x,y,x+w,y+h))
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    return boxes

def extract_table_cells(image, table_bbox):
    x1,y1,x2,y2 = table_bbox
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(~gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,15,-2)
    # detect lines again to get grid intersections
    horizontal = th.copy()
    vertical = th.copy()
    cols = horizontal.shape[1]
    horizontal_size = max(1, cols // 30)
    horizontal_structure = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size,1))
    horizontal = cv2.erode(horizontal, horizontal_structure)
    horizontal = cv2.dilate(horizontal, horizontal_structure)

    rows = vertical.shape[0]
    vertical_size = max(1, rows // 30)
    vertical_structure = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    vertical = cv2.erode(vertical, vertical_structure)
    vertical = cv2.dilate(vertical, vertical_structure)

    grid = horizontal + vertical
    # find contours of cells
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cell_boxes = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if w*h > 1000:  # skip tiny
            cell_boxes.append((x,y,x+w,y+h))
    # normalize to table coordinates
    cell_boxes = sorted(cell_boxes, key=lambda b: (b[1], b[0]))
    # convert to absolute coordinates
    abs_cells = [(x1+bx, y1+by, x1+bx2, y1+by2) for (bx,by,bx2,by2) in cell_boxes]
    return abs_cells

def save_table_csv(cells_text, output_csv_path):
    # cells_text: list of rows (lists)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        for row in cells_text:
            writer.writerow(row)
