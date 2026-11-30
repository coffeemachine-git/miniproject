import os
import fitz
import win32com.client

docx_path = os.path.abspath('ESP32_Wearable_Continuous_Chest_ECG_Synopsis_Paper.docx')
pdf_path = os.path.abspath('ESP32_Wearable_Continuous_Chest_ECG_Synopsis_Paper.pdf')

print("Opening in Word COM...")
word = win32com.client.Dispatch('Word.Application')
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(docx_path)
    # Update fields (page numbers)
    for f in doc.Fields:
        f.Update()
    doc.Save()
    doc.SaveAs(pdf_path, FileFormat=17) # 17 = wdFormatPDF
    page_count = doc.ComputeStatistics(2)
    print(f"Word reports {page_count} pages.")
    doc.Close(False)
finally:
    word.Quit()

print("Word export finished. Analyzing PDF with PyMuPDF...")
pdf = fitz.open(pdf_path)
print(f"Total pages in PDF: {len(pdf)}")

sections_to_find = [
    ("Abstract", "ABSTRACT"),
    ("1", "1. Introduction and Background"),
    ("2", "2. Device Form Factor and Working Principle"),
    ("3", "3. Hardware Architecture and Embedded Deployment"),
    ("4", "4. System Architecture and Working Principle"),
    ("5", "5. Signal Preprocessing, Segmentation, and Quality Assessment"),
    ("6", "6. TinyML Autoencoder Model Architecture and Quantization"),
    ("7", "7. Alternative Ultra-Low-Power Classifiers"),
    ("8", "8. Respiration Tracking via Respiratory Sinus Arrhythmia"),
    ("9", "9. Alarm Triage and Cardiac Pathology"),
    ("10", "10. Experimental Results and On-Device Hardware"),
    ("11", "11. Failure Mode Analysis and Practical Engineering"),
    ("12", "12. Project Planning: Timeline and Work Breakdown"),
    ("13", "13. Estimated Budget: Bill of Materials (BOM)"),
    ("14", "14. Conclusion and Future Scope"),
    ("15", "15. References")
]

section_pages = {}

for page_idx, page in enumerate(pdf):
    txt = page.get_text()
    lines = [l.strip() for l in txt.split('\n') if l.strip()]
    footer_lines = [l for l in lines if 'Dept of ECE' in l or 'Page No' in l]
    
    # Check sections
    for sec_key, sec_title in sections_to_find:
        if sec_key not in section_pages:
            # Check if this section heading is on this page
            if sec_title.lower() in txt.lower():
                section_pages[sec_key] = (page_idx + 1, footer_lines)

print("\n=== DETECTED SECTION PAGE MAPPING ===")
for sec_key, (pdf_pg, ftr) in section_pages.items():
    print(f"Section {sec_key:8s}: PDF Page {pdf_pg:2d} | Footer: {ftr}")

