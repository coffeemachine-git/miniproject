import os
import re
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import xml.sax.saxutils as saxutils
import win32com.client
import fitz

from formatting_helpers import (
    set_cell_background,
    set_cell_margins,
    set_table_borders,
    set_row_cant_split,
    set_repeat_header,
    set_paragraph_bottom_border,
    set_paragraph_top_border,
    add_page_number_field
)

def build_perfect_synopsis():
    input_file = "ESP32_Wearable_Continuous_Chest_ECG_Synopsis_Paper_backup.docx"
    output_docx = "ESP32_Wearable_Continuous_Chest_ECG_Synopsis_Paper.docx"
    output_pdf = "ESP32_Wearable_Continuous_Chest_ECG_Synopsis_Paper.pdf"

    doc = Document(input_file)
    print(f"Loaded {input_file}, paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}")

    # -------------------------------------------------------------
    # 1. STANDARDIZE ALL SECTIONS PAGE SETUP (A4, 1-inch margins)
    # -------------------------------------------------------------
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        sec.header_distance = Inches(0.5)
        sec.footer_distance = Inches(0.5)

    # -------------------------------------------------------------
    # 2. FORMAT COVER PAGE (P0 to P21)
    # -------------------------------------------------------------
    # Clean up empty paragraphs P1-P5
    for p_idx in [1, 2, 3, 4, 5]:
        p = doc.paragraphs[p_idx]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)

    # P6: "Synopsis Report on"
    p6 = doc.paragraphs[6]
    p6.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p6.paragraph_format.space_before = Pt(8)
    p6.paragraph_format.space_after = Pt(4)
    for r in p6.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    # P7: Insert actual project title
    p7 = doc.paragraphs[7]
    p7.text = "LOW-POWER ESP32-BASED WEARABLE FOR CONTINUOUS ECG MONITORING WITH ON-DEVICE TINYML FOR MULTI-CLASS ARRHYTHMIA DETECTION AND SINUS ARRHYTHMIA ANALYSIS"
    p7.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p7.paragraph_format.space_before = Pt(6)
    p7.paragraph_format.space_after = Pt(8)
    p7.paragraph_format.line_spacing = 1.15
    for r in p7.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0, 32, 96) # BMSCE Navy

    # P8: "Submitted in partial fulfilment..."
    p8 = doc.paragraphs[8]
    p8.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p8.paragraph_format.space_before = Pt(4)
    p8.paragraph_format.space_after = Pt(2)
    for r in p8.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    # P9: "MINI PROJECT [23EC5PWMPR]"
    p9 = doc.paragraphs[9]
    p9.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p9.paragraph_format.space_before = Pt(2)
    p9.paragraph_format.space_after = Pt(8)
    for r in p9.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.bold = True

    # P10: empty line
    p10 = doc.paragraphs[10]
    p10.paragraph_format.space_before = Pt(0)
    p10.paragraph_format.space_after = Pt(2)

    # P11: "Submitted by"
    p11 = doc.paragraphs[11]
    p11.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p11.paragraph_format.space_before = Pt(4)
    p11.paragraph_format.space_after = Pt(4)
    for r in p11.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.bold = True

    # Student details (P12-P15)
    for p_idx in [12, 13, 14, 15]:
        p = doc.paragraphs[p_idx]
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)

    # P16: "Under the guidance of"
    p16 = doc.paragraphs[16]
    p16.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p16.paragraph_format.space_before = Pt(8)
    p16.paragraph_format.space_after = Pt(2)
    for r in p16.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    # P17: Dr. Jyoti Ravikkumar
    p17 = doc.paragraphs[17]
    p17.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p17.paragraph_format.space_before = Pt(2)
    p17.paragraph_format.space_after = Pt(6)
    for r in p17.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.bold = True

    # P18: DEPARTMENT OF ELECTRONICS...
    p18 = doc.paragraphs[18]
    p18.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p18.paragraph_format.space_before = Pt(4)
    p18.paragraph_format.space_after = Pt(2)
    for r in p18.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.bold = True

    # P19: BMS College of Engineering
    p19 = doc.paragraphs[19]
    p19.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p19.paragraph_format.space_before = Pt(2)
    p19.paragraph_format.space_after = Pt(2)
    for r in p19.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    # P20: Bull Temple Road...
    p20 = doc.paragraphs[20]
    p20.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p20.paragraph_format.space_before = Pt(1)
    p20.paragraph_format.space_after = Pt(4)
    for r in p20.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)

    # P21: Academic Year: 2026-27
    p21 = doc.paragraphs[21]
    p21.text = "Academic Year: 2026-27"
    p21.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p21.paragraph_format.space_before = Pt(2)
    p21.paragraph_format.space_after = Pt(4)
    for r in p21.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.bold = True

    # -------------------------------------------------------------
    # 3. REMOVE FAKE HEADER/FOOTER & BLANK BODY PARAGRAPHS (P22 to P87)
    # -------------------------------------------------------------
    for idx in range(87, 21, -1):
        p_to_del = doc.paragraphs[idx]
        p_to_del._element.getparent().remove(p_to_del._element)

    print(f"Removed fake paragraphs P22-P87. Paragraphs remaining: {len(doc.paragraphs)}")

    # -------------------------------------------------------------
    # 4. INSERT TABLE OF CONTENTS (PAGE 2) AND SECTION BREAKS
    # -------------------------------------------------------------
    p_toc_head = parse_xml(f'''
        <w:p {nsdecls("w")}>
            <w:pPr>
                <w:jc w:val="center"/>
                <w:spacing w:before="120" w:after="160"/>
            </w:pPr>
            <w:r>
                <w:rPr>
                    <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>
                    <w:b/>
                    <w:sz w:val="28"/>
                    <w:color w:val="0B192C"/>
                </w:rPr>
                <w:t>TABLE OF CONTENTS</w:t>
            </w:r>
        </w:p>
    ''')
    p21._element.addnext(p_toc_head)

    # Calibrated TOC data based on document layout
    toc_data = [
        ("Section No.", "Topic / Section Description", "Report Page"),
        ("Abstract", "Abstract & Project Overview", "Page 1"),
        ("1", "Introduction and Background", "Page 1"),
        ("2", "Device Form Factor & Working Principle: 24/7 2-Lead Chest Patch", "Page 2"),
        ("3", "Hardware Architecture and Embedded Deployment Environment", "Page 3"),
        ("4", "System Architecture and Working Principle", "Page 4"),
        ("5", "Signal Preprocessing, Segmentation, and Quality Assessment (SQA)", "Page 5"),
        ("6", "TinyML Autoencoder Model Architecture and Quantization (INT8)", "Page 7"),
        ("7", "Alternative Ultra-Low-Power Classifiers: Logic Gate & LUT Networks", "Page 9"),
        ("8", "Respiration Tracking via Respiratory Sinus Arrhythmia (RSA)", "Page 10"),
        ("9", "Alarm Triage and Cardiac Pathology Mapping", "Page 12"),
        ("10", "Experimental Results and On-Device Hardware Evaluation", "Page 12"),
        ("11", "Failure Mode Analysis and Practical Engineering Solutions", "Page 14"),
        ("12", "Project Planning: Timeline and Work Breakdown", "Page 19"),
        ("13", "Estimated Budget: Bill of Materials (BOM)", "Page 20"),
        ("14", "Conclusion and Future Scope", "Page 20"),
        ("15", "References", "Page 21")
    ]

    tbl_xml = f'''
        <w:tbl {nsdecls("w")}>
            <w:tblPr>
                <w:tblW w:w="9360" w:type="dxa"/>
                <w:jc w:val="center"/>
                <w:tblBorders>
                    <w:top w:val="single" w:sz="6" w:space="0" w:color="1F4E79"/>
                    <w:bottom w:val="single" w:sz="6" w:space="0" w:color="1F4E79"/>
                    <w:left w:val="none"/>
                    <w:right w:val="none"/>
                    <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>
                    <w:insideV w:val="none"/>
                </w:tblBorders>
            </w:tblPr>
            <w:tblGrid>
                <w:gridCol w:w="1584"/>
                <w:gridCol w:w="6192"/>
                <w:gridCol w:w="1584"/>
            </w:tblGrid>
    '''

    for r_idx, (c0, c1, c2) in enumerate(toc_data):
        c0 = saxutils.escape(c0)
        c1 = saxutils.escape(c1)
        c2 = saxutils.escape(c2)
        is_hdr = (r_idx == 0)
        bg = ' w:fill="1F4E79"' if is_hdr else (' w:fill="F8F9FA"' if r_idx % 2 == 1 else ' w:fill="FFFFFF"')
        text_color = "FFFFFF" if is_hdr else "222222"
        bold_tag = "<w:b/>" if is_hdr or r_idx == 1 else ""
        font_sz = "20" if is_hdr else "19" # 10pt / 9.5pt
        row_pad = "110" if is_hdr else "80" # dxa top/bottom

        tbl_xml += f'''
            <w:tr>
                <w:trPr>
                    <w:cantSplit/>
                    {"<w:tblHeader/>" if is_hdr else ""}
                </w:trPr>
                <w:tc>
                    <w:tcPr>
                        <w:tcW w:w="1584" w:type="dxa"/>
                        <w:shd{bg}/>
                        <w:tcMar><w:top w:w="{row_pad}" w:type="dxa"/><w:bottom w:w="{row_pad}" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>
                        <w:vAlign w:val="center"/>
                    </w:tcPr>
                    <w:p>
                        <w:pPr><w:jc w:val="{"center" if is_hdr else "left"}"/><w:spacing w:before="0" w:after="0"/></w:pPr>
                        <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{bold_tag}<w:sz w:val="{font_sz}"/><w:color w:val="{text_color}"/></w:rPr><w:t>{c0}</w:t></w:r>
                    </w:p>
                </w:tc>
                <w:tc>
                    <w:tcPr>
                        <w:tcW w:w="6192" w:type="dxa"/>
                        <w:shd{bg}/>
                        <w:tcMar><w:top w:w="{row_pad}" w:type="dxa"/><w:bottom w:w="{row_pad}" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>
                        <w:vAlign w:val="center"/>
                    </w:tcPr>
                    <w:p>
                        <w:pPr><w:jc w:val="left"/><w:spacing w:before="0" w:after="0"/></w:pPr>
                        <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{bold_tag}<w:sz w:val="{font_sz}"/><w:color w:val="{text_color}"/></w:rPr><w:t>{c1}</w:t></w:r>
                    </w:p>
                </w:tc>
                <w:tc>
                    <w:tcPr>
                        <w:tcW w:w="1584" w:type="dxa"/>
                        <w:shd{bg}/>
                        <w:tcMar><w:top w:w="{row_pad}" w:type="dxa"/><w:bottom w:w="{row_pad}" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>
                        <w:vAlign w:val="center"/>
                    </w:tcPr>
                    <w:p>
                        <w:pPr><w:jc w:val="{"center" if is_hdr else "right"}"/><w:spacing w:before="0" w:after="0"/></w:pPr>
                        <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{bold_tag}<w:sz w:val="{font_sz}"/><w:color w:val="{text_color}"/></w:rPr><w:t>{c2}</w:t></w:r>
                    </w:p>
                </w:tc>
            </w:tr>
        '''

    tbl_xml += '</w:tbl>'
    tbl_elem = parse_xml(tbl_xml)
    p_toc_head.addnext(tbl_elem)

    # Insert paragraph with sectPr for Section 1 (TOC page break to Report Body)
    p_toc_end = parse_xml(f'''
        <w:p {nsdecls("w")}>
            <w:pPr>
                <w:spacing w:before="0" w:after="0"/>
                <w:sectPr>
                    <w:pgSz w:w="11906" w:h="16838"/>
                    <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720"/>
                </w:sectPr>
            </w:pPr>
        </w:p>
    ''')
    tbl_elem.addnext(p_toc_end)

    # Save and reload document to refresh sections and tables
    doc.save("intermediate_step2.docx")
    doc = Document("intermediate_step2.docx")
    print(f"Refreshed document: {len(doc.sections)} sections, {len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables")

    # -------------------------------------------------------------
    # 5. CONFIGURE SECTION 2 (REPORT BODY) HEADERS & FOOTERS
    # -------------------------------------------------------------
    sec_body = doc.sections[2]
    sec_body.header.is_linked_to_previous = False
    sec_body.footer.is_linked_to_previous = False

    # Set page numbering to start at 1
    pg_num_type = parse_xml(f'<w:pgNumType {nsdecls("w")} w:start="1"/>')
    for old_pg in sec_body._sectPr.xpath('./w:pgNumType'):
        sec_body._sectPr.remove(old_pg)
    sec_body._sectPr.insert(0, pg_num_type)

    # Running Header
    hp = sec_body.header.paragraphs[0]
    hp.text = "" # Clear
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_before = Pt(0)
    hp.paragraph_format.space_after = Pt(2)
    hrun = hp.add_run("Low-Power ESP32-Based Wearable Continuous ECG Monitoring with TinyML")
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(8.5)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(80, 80, 80)
    set_paragraph_bottom_border(hp, color_hex="4472C3", sz="6")

    # Running Footer
    fp = sec_body.footer.paragraphs[0]
    fp.text = "" # Clear
    fp.paragraph_format.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
    fp.paragraph_format.space_before = Pt(4)
    fp.paragraph_format.space_after = Pt(0)
    frun1 = fp.add_run("Dept of ECE, BMSCE\tPage No. ")
    frun1.font.name = "Times New Roman"
    frun1.font.size = Pt(9)
    frun1.font.color.rgb = RGBColor(60, 60, 60)
    add_page_number_field(fp)
    set_paragraph_top_border(fp, color_hex="4472C3", sz="6")

    # Configure Section 1 (Table of Contents) Header and Footer
    sec_toc = doc.sections[1]
    sec_toc.header.is_linked_to_previous = False
    sec_toc.footer.is_linked_to_previous = False
    hp_toc = sec_toc.header.paragraphs[0]
    hp_toc.text = ""
    hp_toc.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp_toc.paragraph_format.space_before = Pt(0)
    hp_toc.paragraph_format.space_after = Pt(2)
    hrun_toc = hp_toc.add_run("Low-Power ESP32-Based Wearable Continuous ECG Monitoring with TinyML")
    hrun_toc.font.name = "Times New Roman"
    hrun_toc.font.size = Pt(8.5)
    hrun_toc.font.italic = True
    hrun_toc.font.color.rgb = RGBColor(80, 80, 80)
    set_paragraph_bottom_border(hp_toc, color_hex="4472C3", sz="6")

    fp_toc = sec_toc.footer.paragraphs[0]
    fp_toc.text = ""
    fp_toc.paragraph_format.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
    fp_toc.paragraph_format.space_before = Pt(4)
    fp_toc.paragraph_format.space_after = Pt(0)
    frun_toc_ftr = fp_toc.add_run("Dept of ECE, BMSCE\t         Page No")
    frun_toc_ftr.font.name = "Times New Roman"
    frun_toc_ftr.font.size = Pt(9)
    frun_toc_ftr.font.color.rgb = RGBColor(60, 60, 60)
    set_paragraph_top_border(fp_toc, color_hex="4472C3", sz="6")

    # -------------------------------------------------------------
    # 6. FORMAT REPORT TITLE & SUBTITLE
    # -------------------------------------------------------------
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith("Low-Power ESP32-Based Wearable for Continuous ECG Monitoring with On-Device TinyML"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                r.font.name = "Arial"
                r.font.size = Pt(15)
                r.font.bold = True
                r.font.color.rgb = RGBColor(11, 25, 44)
        elif txt == "Standalone, Low-Power, Privacy-Preserving 2-Lead Precordial Healthcare System":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                r.font.name = "Arial"
                r.font.size = Pt(11)
                r.font.italic = True
                r.font.color.rgb = RGBColor(80, 80, 80)

    # -------------------------------------------------------------
    # 7. FORMAT TABLE 0 (ABSTRACT BOX)
    # -------------------------------------------------------------
    abs_tbl = doc.tables[1]
    set_cell_background(abs_tbl.rows[0].cells[0], "F4F6F9")
    set_cell_margins(abs_tbl.rows[0].cells[0], top=120, bottom=120, left=180, right=180)
    
    tcPr = abs_tbl.rows[0].cells[0]._tc.get_or_add_tcPr()
    for b in tcPr.xpath('./w:tcBorders'):
        tcPr.remove(b)
    tcBorders = parse_xml(f'''
        <w:tcBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>
            <w:bottom w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>
            <w:left w:val="single" w:sz="18" w:space="0" w:color="1F4E79"/>
            <w:right w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>
        </w:tcBorders>
    ''')
    tcPr.append(tcBorders)

    abs_cell = abs_tbl.rows[0].cells[0]
    full_abs_text = abs_cell.text
    p_first = abs_cell.paragraphs[0]
    for extra_p in abs_cell.paragraphs[1:]:
        abs_cell._tc.remove(extra_p._element)

    raw_paras = [part.strip() for part in full_abs_text.split('\n') if part.strip()]
    
    p_first.text = ""
    p_first.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_first.paragraph_format.space_before = Pt(0)
    p_first.paragraph_format.space_after = Pt(4)
    r_head = p_first.add_run("ABSTRACT")
    r_head.font.name = "Arial"
    r_head.font.size = Pt(11)
    r_head.font.bold = True
    r_head.font.color.rgb = RGBColor(31, 78, 121)

    for body_part in raw_paras:
        if body_part.upper() == "ABSTRACT":
            continue
        p_new = abs_cell.add_paragraph()
        p_new.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_new.paragraph_format.space_before = Pt(2)
        p_new.paragraph_format.space_after = Pt(4)
        p_new.paragraph_format.line_spacing = 1.15
        r_body = p_new.add_run(body_part)
        r_body.font.name = "Times New Roman"
        r_body.font.size = Pt(10)
        r_body.font.color.rgb = RGBColor(34, 34, 34)

    # -------------------------------------------------------------
    # 8. REMOVE UNNECESSARY EMPTY PARAGRAPHS FROM BODY
    # -------------------------------------------------------------
    paras_to_remove = []
    for i, p in enumerate(doc.paragraphs):
        if i < 25:
            continue
        has_text = bool(p.text.strip())
        has_drawing = bool(p._element.xpath('.//w:drawing'))
        has_pict = bool(p._element.xpath('.//w:pict'))
        if not has_text and not has_drawing and not has_pict:
            paras_to_remove.append(p)

    print(f"Removing {len(paras_to_remove)} empty paragraphs from body...")
    for p in paras_to_remove:
        p._element.getparent().remove(p._element)

    # -------------------------------------------------------------
    # 9. FORMAT HEADINGS, BODY TEXT, BULLETS, FIGURES & CAPTIONS
    # -------------------------------------------------------------
    level1_regex = re.compile(r'^(1[0-5]|[1-9])\.\s+[A-Za-z]')
    level2_regex = re.compile(r'^(1[0-5]|[1-9])\.\d+\s+[A-Za-z]')

    body_started = False
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith("Low-Power ESP32-Based Wearable for Continuous ECG"):
            body_started = True

        if not body_started:
            continue

        drawings = p._element.xpath('.//w:drawing')
        
        # Check if Figure image paragraph
        if drawings and not txt:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = False
            continue

        # Check if Figure caption
        if txt.startswith("Figure "):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
            continue

        # Check if Level 2 heading (e.g. 2.1, 10.2)
        if level2_regex.match(txt):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = False
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                r.font.name = "Arial"
                r.font.size = Pt(11.5)
                r.font.bold = True
                r.font.color.rgb = RGBColor(31, 78, 121)
            continue

        # Check if Level 1 heading (e.g. 1. Introduction, 15. References)
        if level1_regex.match(txt):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = False
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                r.font.name = "Arial"
                r.font.size = Pt(13)
                r.font.bold = True
                r.font.color.rgb = RGBColor(11, 25, 44)
            continue

        # Check if Reference citation paragraph
        if re.match(r'^\[\d+\]', txt):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.05
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
            continue

        # Check if Bullet list item
        if p.style.name == "List Bullet" or txt.startswith("•") or txt.startswith("- "):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(11)
            continue

        # Standard Body Paragraphs
        if txt and not txt.startswith("TABLE OF CONTENTS") and not txt.startswith("BMS College") and not txt.startswith("DEPARTMENT"):
            if not p.runs:
                continue
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                if not r.font.bold and not r.font.italic:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(11)
                    r.font.color.rgb = RGBColor(34, 34, 34)

    # -------------------------------------------------------------
    # 10. FORMAT REMAINING TABLES (TABLE 2, 3, 4: BENCHMARKS, TIMELINE, BOM)
    # -------------------------------------------------------------
    for t_idx in range(2, len(doc.tables)):
        tbl = doc.tables[t_idx]
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, border_color="1F4E79", sz="4")
        
        for r_idx, row in enumerate(tbl.rows):
            set_row_cant_split(row)
            is_hdr = (r_idx == 0)
            if is_hdr:
                set_repeat_header(row)
            
            bg = "1F4E79" if is_hdr else ("F8F9FA" if r_idx % 2 == 1 else "FFFFFF")
            
            for c in row.cells:
                set_cell_background(c, bg)
                set_cell_margins(c, top=80 if is_hdr else 60, bottom=80 if is_hdr else 60, left=100, right=100)
                for p in c.paragraphs:
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.05
                    for r in p.runs:
                        r.font.name = "Times New Roman"
                        r.font.size = Pt(9.5) if not is_hdr else Pt(10)
                        if is_hdr:
                            r.font.bold = True
                            r.font.color.rgb = RGBColor(255, 255, 255)
                        else:
                            r.font.color.rgb = RGBColor(34, 34, 34)

    # Save output
    doc.save(output_docx)
    print(f"Successfully saved reformatted document to {output_docx}")

build_perfect_synopsis()
