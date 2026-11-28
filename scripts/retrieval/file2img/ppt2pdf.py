# Modified for PageLens: explicit portable input/output paths and import-safe examples.

def ppt_to_pdf(input_file, output_file):
    import win32com.client
    # Create a PowerPoint application instance
    powerpoint = win32com.client.Dispatch("PowerPoint.Application")
    # Set PowerPoint to be visible
    powerpoint.Visible = 1

    # Open the PowerPoint presentation
    presentation = powerpoint.Presentations.Open(input_file, WithWindow=False)

    # Save the presentation as PDF format
    presentation.SaveAs(output_file, 32)  # 32 represents PDF format
    presentation.Close()
    powerpoint.Quit()

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='PageLens document conversion')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ppt_to_pdf(str(args.input.resolve()), str(args.output.resolve()))
