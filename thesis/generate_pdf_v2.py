#!/usr/bin/env python3
"""
Thesis PDF Generator v2
Converts thesis_complete.md to PDF via pandoc (HTML) + xhtml2pdf.
"""

import os
import re
import subprocess
import sys
import tempfile

THESIS_DIR = r"C:\Users\dell\Desktop\ppfe_experiments_bundle\thesis"
MD_FILE = os.path.join(THESIS_DIR, "thesis_complete.md")
PANDOC = os.path.join(r"C:\Users\dell\Desktop\ppfe_experiments_bundle\pandoc-3.1.11", "pandoc.exe")
OUTPUT_PDF = os.path.join(THESIS_DIR, "thesis.pdf")

CSS = """
body {
    font-family: Times New Roman;
    font-size: 12pt;
    line-height: 1.5;
    color: #000;
    text-align: justify;
}

p {
    text-align: justify;
    margin-bottom: 0.5cm;
    text-indent: 0.5cm;
}

h1 + p, h2 + p, h3 + p, h4 + p, h5 + p, h6 + p {
    text-indent: 0;
}

h1 {
    font-size: 18pt;
    font-weight: bold;
    text-align: center;
    margin-top: 2cm;
    margin-bottom: 1cm;
    page-break-before: always;
}

h2 {
    font-size: 14pt;
    font-weight: bold;
    margin-top: 1.5cm;
    margin-bottom: 0.5cm;
}

h3 {
    font-size: 12pt;
    font-weight: bold;
    margin-top: 1cm;
    margin-bottom: 0.5cm;
}

h4, h5, h6 {
    font-size: 12pt;
    font-weight: bold;
    margin-top: 0.8cm;
    margin-bottom: 0.4cm;
}

ul, ol {
    margin: 0.5cm 0 0.5cm 1.5cm;
    padding: 0;
}

li {
    margin-bottom: 0.2cm;
}

li p {
    text-indent: 0;
}

table {
    border-collapse: collapse;
    width: 100%;
    margin: 1cm 0;
    font-size: 10pt;
}

th, td {
    border: 1px solid #666;
    padding: 5pt 8pt;
    text-align: left;
    vertical-align: top;
}

th {
    font-weight: bold;
    background-color: #e0e0e0;
    text-align: center;
}

tr:nth-child(even) {
    background-color: #f5f5f5;
}

caption {
    font-size: 10pt;
    font-style: italic;
    text-align: center;
    margin-bottom: 0.3cm;
}

figure {
    margin: 1cm 0;
    text-align: center;
}

figure img {
    max-width: 100%;
    height: auto;
}

figcaption {
    font-size: 10pt;
    font-style: italic;
    text-align: center;
    margin-top: 0.3cm;
    margin-bottom: 0.5cm;
}

img {
    max-width: 100%;
    height: auto;
}

code {
    font-family: Courier New;
    font-size: 10pt;
    background-color: #f0f0f0;
    padding: 1pt 3pt;
}

pre {
    background-color: #f5f5f5;
    border: 1px solid #ccc;
    padding: 10pt 12pt;
    font-size: 9pt;
    line-height: 1.3;
    margin: 0.8cm 0;
}

pre code {
    background-color: transparent;
    padding: 0;
    font-size: 9pt;
}

blockquote {
    border-left: 3pt solid #999;
    margin: 0.8cm 0 0.8cm 1cm;
    padding: 0.3cm 0 0.3cm 0.8cm;
    color: #444;
    font-style: italic;
}

blockquote p {
    text-indent: 0;
    margin-bottom: 0.3cm;
}

blockquote p:last-child {
    margin-bottom: 0;
}

hr {
    border: none;
    border-top: 1px solid #ccc;
    margin: 1cm 0;
}

a {
    color: #000;
    text-decoration: underline;
}

strong, b {
    font-weight: bold;
}

em, i {
    font-style: italic;
}

sup {
    font-size: 8pt;
    vertical-align: super;
}

sub {
    font-size: 8pt;
    vertical-align: sub;
}

dl {
    margin: 0.5cm 0;
}

dt {
    font-weight: bold;
    margin-top: 0.3cm;
}

dd {
    margin-left: 1.5cm;
    margin-bottom: 0.3cm;
}
"""


def run_pandoc(md_path, html_path):
    # Run pandoc from the thesis directory so relative image paths resolve
    # Don't use --embed-resources as xhtml2pdf doesn't support base64 images
    cmd = [
        PANDOC,
        md_path,
        "-o", html_path,
        "--standalone",
        "--toc",
        "--toc-depth=3",
        "--mathjax",
        "--resource-path=" + THESIS_DIR,
        "--wrap=auto",
        "--metadata", "title=Explainable Deepfake-Text Detection for Arabic",
    ]
    print(f"Running pandoc...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=THESIS_DIR)
    if result.returncode != 0:
        print(f"Pandoc stderr:\n{result.stderr}")
        raise RuntimeError(f"Pandoc failed with exit code {result.returncode}")
    if result.stderr:
        print(f"Pandoc warnings: {result.stderr.strip()}")
    print(f"HTML generated: {html_path}")


def rewrite_html(html_path, css):
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Strip pandoc's own styles and MathJax script
    html = re.sub(r'<style>.*?</style>', '', html, flags=re.DOTALL)
    html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
    html = re.sub(r'<!--\[if.*?endif\]-->', '', html, flags=re.DOTALL)
    html = re.sub(r'<meta[^>]*viewport[^>]*>', '', html)

    # Copy images to the HTML directory and use relative paths
    figures_dir = os.path.join(os.path.dirname(THESIS_DIR), "figures", "thesis")
    html_dir = os.path.dirname(html_path)
    
    def replace_img_path(match):
        filename = match.group(1)
        src_file = os.path.join(figures_dir, filename)
        dst_file = os.path.join(html_dir, filename)
        # Copy image to HTML directory
        if os.path.exists(src_file) and not os.path.exists(dst_file):
            import shutil
            shutil.copy2(src_file, dst_file)
        # Use just the filename (relative path)
        return f'src="{filename}"'
    html = re.sub(r'src="\.\./figures/thesis/([^"]+)"', replace_img_path, html)

    # Build a clean document with our CSS
    title_match = re.search(r'<title>(.*?)</title>', html)
    title_text = title_match.group(1) if title_match else "Thesis"

    new_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{title_text}</title>
<style>
{css}
</style>
</head>
<body>
{html.split('<body>', 1)[-1].rsplit('</body>', 1)[0] if '<body>' in html else html}
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(new_html)

    print("HTML rewritten with custom CSS and absolute image paths.")


def generate_pdf(html_path, pdf_path):
    from xhtml2pdf import pisa

    # Change to the directory containing the HTML file so relative paths work
    original_dir = os.getcwd()
    html_dir = os.path.dirname(html_path)
    os.chdir(html_dir)
    print(f"Changed working directory to: {html_dir}")

    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    print("Converting HTML to PDF with xhtml2pdf...")
    with open(pdf_path, "wb") as out_file:
        status = pisa.CreatePDF(html_content, dest=out_file)

    if status.err:
        print(f"xhtml2pdf reported {status.err} errors.")
        raise RuntimeError("PDF generation failed.")
    print("PDF generation complete.")
    
    # Change back to original directory
    os.chdir(original_dir)


def get_page_count(pdf_path):
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(pdf_path)
        return len(reader.pages)
    except ImportError:
        pass
    try:
        import PyPDF2
        with open(pdf_path, "rb") as f:
            return PyPDF2.PdfReader(f).getNumPages()
    except Exception:
        pass
    return None


def main():
    if not os.path.isfile(MD_FILE):
        print(f"ERROR: Markdown file not found: {MD_FILE}")
        sys.exit(1)
    if not os.path.isfile(PANDOC):
        print(f"ERROR: Pandoc not found: {PANDOC}")
        sys.exit(1)

    print(f"Source: {MD_FILE}")
    print(f"Output: {OUTPUT_PDF}")
    print()

    tmp_dir = tempfile.mkdtemp(prefix="thesis_pdf_")
    tmp_html = os.path.join(tmp_dir, "thesis.html")

    try:
        run_pandoc(MD_FILE, tmp_html)
        rewrite_html(tmp_html, CSS)
        generate_pdf(tmp_html, OUTPUT_PDF)

        if os.path.isfile(OUTPUT_PDF):
            size_bytes = os.path.getsize(OUTPUT_PDF)
            size_mb = size_bytes / (1024 * 1024)
            pages = get_page_count(OUTPUT_PDF)
            print()
            print(f"PDF saved: {OUTPUT_PDF}")
            print(f"File size: {size_mb:.2f} MB ({size_bytes:,} bytes)")
            if pages is not None:
                print(f"Page count: {pages}")
        else:
            print("ERROR: PDF file was not created.")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Keep HTML for debugging
        print(f"HTML kept at: {tmp_html}")

    print("\nDone.")


if __name__ == "__main__":
    main()
