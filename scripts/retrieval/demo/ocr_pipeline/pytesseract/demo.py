# Modified for PageLens: explicit image argument and lazy optional import.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from PIL import Image

# ----------------------- Hardcoded Constants -----------------------

# Input image path


# ----------------------- Main Function -----------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description='PageLens Tesseract OCR demonstration')
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    import pytesseract

    # Read the image
    image = Image.open(args.image)

    # Perform OCR
    print("-------> Performing OCR prediction")
    text = pytesseract.image_to_string(image)
    print("-------> OCR prediction completed")

    # Output OCR result
    print("-------> OCR result:")
    print(text)


if __name__ == "__main__":
    main()
