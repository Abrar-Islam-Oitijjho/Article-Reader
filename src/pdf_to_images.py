from pdf2image import convert_from_path
import os

def pdf_to_images(pdf_path, output_dir="pdf_images", dpi=200):
    os.makedirs(output_dir, exist_ok=True)
    pages = convert_from_path(pdf_path, dpi=dpi)
    image_paths = []
    for i, page in enumerate(pages):
        path = f"{output_dir}/page_{i+1}.png"
        page.save(path, "PNG")
        image_paths.append(path)
    return image_paths
