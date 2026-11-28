# Modified for PageLens: explicit portable input/output paths and import-safe examples.

def excel_to_pdf(input_file, output_file):
    import win32com.client
    # Create an Excel application instance
    excel = win32com.client.Dispatch("Excel.Application")
    # Set Excel to be invisible
    excel.Visible = False

    # Open the Excel workbook
    workbook = excel.Workbooks.Open(input_file)

    # Export the workbook as PDF format
    workbook.ExportAsFixedFormat(0, output_file)  # 0 represents PDF format
    workbook.Close()
    excel.Quit()

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='PageLens document conversion')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    excel_to_pdf(str(args.input.resolve()), str(args.output.resolve()))
