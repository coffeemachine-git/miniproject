import os
import re
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import win32com.client
import fitz

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    # Remove existing shading if present
    for shd in tcPr.xpath('./w:shd'):
        tcPr.remove(shd)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    for mar in tcPr.xpath('./w:tcMar'):
        tcPr.remove(mar)
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_table_borders(table, border_color="D0D7DE", sz="4"):
    tblPr = table._tbl.tblPr
    for b in tblPr.xpath('./w:tblBorders'):
        tblPr.remove(b)
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{border_color}"/>
            <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{border_color}"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{border_color}"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)

def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if not trPr.xpath('./w:cantSplit'):
        trPr.append(OxmlElement('w:cantSplit'))

def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    if not trPr.xpath('./w:tblHeader'):
        trPr.append(OxmlElement('w:tblHeader'))

def set_paragraph_bottom_border(p, color_hex="4472C3", sz="6"):
    pPr = p._p.get_or_add_pPr()
    for b in pPr.xpath('./w:pBdr'):
        pPr.remove(b)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>')
    pPr.append(pBdr)

def set_paragraph_top_border(p, color_hex="4472C3", sz="6"):
    pPr = p._p.get_or_add_pPr()
    for b in pPr.xpath('./w:pBdr'):
        pPr.remove(b)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>')
    pPr.append(pBdr)

def add_page_number_field(p):
    fldSimple = parse_xml(f'''
        <w:fldSimple {nsdecls("w")} w:instr="PAGE">
            <w:r>
                <w:rPr>
                    <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>
                    <w:color w:val="3C3C3C"/>
                    <w:sz w:val="18"/>
                </w:rPr>
                <w:t>1</w:t>
            </w:r>
        </w:fldSimple>
    ''')
    p._p.append(fldSimple)

print("Helper functions defined successfully.")
