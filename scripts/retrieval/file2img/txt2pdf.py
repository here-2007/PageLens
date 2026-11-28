# Modified for PageLens: explicit portable input/output paths and import-safe examples.

def txt_to_pdf(input_file, output_file):
    from fpdf import FPDF
    # Create a PDF object
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Set font for the PDF document
    pdf.set_font("Arial", size=12)

    # Read the text file line by line
    with open(input_file, 'r', encoding='utf-8') as file:
        for line in file:
            # Add a line to the PDF
            pdf.cell(200, 10, txt=line, ln=True)

    # Save the output PDF
    pdf.output(output_file)

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='PageLens document conversion')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    txt_to_pdf(str(args.input.resolve()), str(args.output.resolve()))
