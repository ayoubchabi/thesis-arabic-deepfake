import markdown
from weasyprint import HTML, CSS
import os

# Read the markdown file
md_file = r"C:\Users\dell\Desktop\ppfe_experiments_bundle\thesis\thesis_complete.md"
with open(md_file, 'r', encoding='utf-8') as f:
    md_content = f.read()

# Convert markdown to HTML
html_body = markdown.markdown(md_content, extensions=['tables', 'toc', 'fenced_code'])

# Create full HTML with academic styling
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Explainable Deepfake-Text Detection for Arabic</title>
</head>
<body>
{html_body}
</body>
</html>"""

# Academic thesis CSS
css = CSS(string="""
@page {{
    size: A4;
    margin: 2.54cm;
    @top-center {{
        content: "Explainable Deepfake-Text Detection for Arabic";
        font-size: 9pt;
        color: #666;
    }}
    @bottom-center {{
        content: counter(page);
        font-size: 9pt;
        color: #666;
    }}
}}

@page :first {{
    @top-center {{ content: none; }}
    @bottom-center {{ content: none; }}
}}

body {{
    font-family: 'Times New Roman', Times, serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #000;
}}

h1 {{
    font-size: 18pt;
    page-break-before: always;
    margin-top: 2cm;
    margin-bottom: 1cm;
    text-align: center;
}}

h1:first-child {{
    page-break-before: avoid;
}}

h2 {{
    font-size: 14pt;
    margin-top: 1.5cm;
    margin-bottom: 0.5cm;
}}

h3 {{
    font-size: 12pt;
    margin-top: 1cm;
    margin-bottom: 0.5cm;
}}

p {{
    text-align: justify;
    margin-bottom: 0.5cm;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    margin: 1cm 0;
    font-size: 10pt;
}}

th, td {{
    border: 1px solid #000;
    padding: 4pt 8pt;
    text-align: left;
}}

th {{
    background-color: #f0f0f0;
    font-weight: bold;
}}

tr:nth-child(even) {{
    background-color: #f9f9f9;
}}

code {{
    font-family: 'Courier New', monospace;
    font-size: 10pt;
    background-color: #f5f5f5;
    padding: 2pt 4pt;
}}

pre {{
    background-color: #f5f5f5;
    padding: 12pt;
    border: 1px solid #ddd;
    overflow-x: auto;
    font-size: 9pt;
}}

blockquote {{
    border-left: 3pt solid #ccc;
    margin-left: 1cm;
    padding-left: 0.5cm;
    color: #555;
}}

/* Cover page styling */
h1:first-of-type {{
    font-size: 24pt;
    margin-top: 6cm;
    page-break-after: always;
}}
""")

# Generate PDF
output_pdf = r"C:\Users\dell\Desktop\ppfe_experiments_bundle\thesis\thesis.pdf"
HTML(string=html_content).write_pdf(output_pdf, stylesheets=[css])

print(f"PDF generated: {output_pdf}")
print(f"File size: {os.path.getsize(output_pdf) / 1024 / 1024:.2f} MB")
