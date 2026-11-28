# Modified for PageLens: explicit portable input/output paths and import-safe examples.

def word_to_pdf(input_file, output_file):
    import win32com.client
    # Create a Word application instance
    word = win32com.client.Dispatch("Word.Application")
    # Set Word to be invisible
    word.Visible = False

    # Open the Word document
    doc = word.Documents.Open(input_file)

    # Save the document as PDF format
    doc.SaveAs(output_file, FileFormat=17)  # FileFormat=17 represents PDF
    doc.Close()
    word.Quit()

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='PageLens document conversion')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    word_to_pdf(str(args.input.resolve()), str(args.output.resolve()))
