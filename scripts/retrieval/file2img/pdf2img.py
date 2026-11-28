# Modified for PageLens: explicit portable input/output paths and import-safe examples.

def pdf_to_images(pdf_path, output_folder):
    from pdf2image import convert_from_path
    from pathlib import Path
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    # Convert PDF to list of PIL Image objects
    images = convert_from_path(pdf_path, dpi=300)

    # Save each image as a separate file
    for i, image in enumerate(images):
        image_path = f"{output_folder}/page_{i + 1}.png"
        image.save(image_path, 'PNG')

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='PageLens document conversion')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pdf_to_images(str(args.input.resolve()), str(args.output.resolve()))
