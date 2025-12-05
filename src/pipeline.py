import argparse, os, json
import cv2
from pdf_to_images import pdf_to_images
from colpali_region_extractor import ColPaliRegionExtractor
from ocr_engines import EasyOCREngine, TesseractOCREngine
from table_extractor import detect_table_regions, extract_table_cells, save_table_csv
from region_classifier import classify_region
import yaml
from tqdm import tqdm

def load_config(cfg_path):
    with open(cfg_path, 'r') as f:
        return yaml.safe_load(f)

def choose_ocr(engine_name):
    if engine_name.startswith('tess'):
        return TesseractOCREngine()
    return EasyOCREngine()

def run_pipeline(pdf_path, output_path, config):
    images = pdf_to_images(pdf_path, output_dir='pdf_images')
    extractor = ColPaliRegionExtractor()
    ocr = choose_ocr(config.get('ocr_engine','easyocr'))
    os.makedirs('outputs/heatmaps', exist_ok=True)
    os.makedirs('outputs/tables', exist_ok=True)
    all_output = {}

    for idx, img_path in enumerate(tqdm(images, desc='pages'), 1):
        scores_text = extractor.get_relevance_map(img_path, query='text region')
        scores_fig = extractor.get_relevance_map(img_path, query='figure')
        scores_cap = extractor.get_relevance_map(img_path, query='caption')

        # save heatmap overlay
        if config.get('save_heatmaps', True):
            extractor.save_heatmap_overlay(img_path, scores_text, f'outputs/heatmaps/page_{idx}_text.png', alpha=config.get('heatmap_blend_alpha',0.6))
            extractor.save_heatmap_overlay(img_path, scores_fig, f'outputs/heatmaps/page_{idx}_fig.png', alpha=config.get('heatmap_blend_alpha',0.6))
            extractor.save_heatmap_overlay(img_path, scores_cap, f'outputs/heatmaps/page_{idx}_cap.png', alpha=config.get('heatmap_blend_alpha',0.6))

        regions = extractor.extract_regions(scores_text, threshold=config.get('colpali_threshold',0.45), min_area=config.get('min_region_area',5000))
        page_img = cv2.imread(img_path)
        ph, pw = page_img.shape[:2]
        page_output = []

        # optional table detection
        table_boxes = []
        if config.get('perform_table_detection', True):
            table_boxes = detect_table_regions(page_img, min_area=config.get('table_min_area',20000))

        for rid, box in enumerate(regions):
            x1,y1,x2,y2,*rest = box
            crop = page_img[y1:y2, x1:x2]
            text = ocr.extract_text(crop)
            region_type = classify_region(box, (pw, ph), text)
            region_dict = {'region_id': rid, 'bbox':[int(x1),int(y1),int(x2),int(y2)], 'text': text, 'type': region_type}
            page_output.append(region_dict)

        # process tables as separate regions
        for tid, tb in enumerate(table_boxes):
            x1,y1,x2,y2 = tb
            cells = extract_table_cells(page_img, tb)
            # OCR each cell
            cells_text = []
            row = []
            # naive grouping by Y coordinate to form rows (simple heuristic)
            cells_sorted = sorted(cells, key=lambda c: (c[1], c[0]))
            current_y = None
            for cb in cells_sorted:
                cx1,cy1,cx2,cy2 = cb
                crop = page_img[cy1:cy2, cx1:cx2]
                txt = ocr.extract_text(crop)
                if current_y is None:
                    current_y = cy1
                    row = [txt]
                elif abs(cy1 - current_y) < 10:
                    row.append(txt)
                else:
                    cells_text.append(row)
                    row = [txt]
                    current_y = cy1
            if row:
                cells_text.append(row)
            # save CSV
            out_csv = f'outputs/tables/page_{idx}_table_{tid}.csv'
            save_table_csv(cells_text, out_csv)
            page_output.append({'region_id': f'table_{tid}', 'bbox':[int(x1),int(y1),int(x2),int(y2)], 'text':'', 'type':'table', 'table_csv': out_csv})

        all_output[f'page_{idx}'] = page_output

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_output, f, indent=2, ensure_ascii=False)
    print('Saved output to', output_path)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pdf_path', type=str, required=True)
    p.add_argument('--output', type=str, default='output.json')
    p.add_argument('--config', type=str, default='config/config.yaml')
    args = p.parse_args()
    cfg = load_config(args.config)
    run_pipeline(args.pdf_path, args.output, cfg)
