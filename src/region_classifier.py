def classify_region(bbox, page_shape, ocr_text):
    # bbox: (x1,y1,x2,y2, area) or (x1,y1,x2,y2)
    if len(bbox) == 5:
        x1,y1,x2,y2,area = bbox
    else:
        x1,y1,x2,y2 = bbox
        area = (x2-x1)*(y2-y1)
    pw, ph = page_shape
    h = y2 - y1
    w = x2 - x1
    y_center = (y1+y2)/2

    text_len = len(ocr_text) if ocr_text else 0
    avg_line_len = (text_len / max(1, ocr_text.count('\n')+1))

    # Heuristics
    if y_center < ph*0.12 and h < ph*0.2 and text_len < 200:
        return "title"
    if y_center < ph*0.2 and area > 0.5*pw*ph*0.1:
        return "header"
    if area < 0.02*pw*ph and text_len < 40:
        return "footnote"
    # likely figure if text length small and wide short height
    if text_len < 80 and h < ph*0.25 and w > pw*0.3:
        return "figure"
    # table heuristic: wide and contains many lines (caller should check)
    if w > pw*0.5 and h > ph*0.15 and text_len < 500:
        return "table"
    return "body"
