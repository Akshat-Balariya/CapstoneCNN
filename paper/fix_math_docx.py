"""Post-process ViT_Mamba_IEEE_paper.docx: set multi-letter words in equations upright (like \\mathrm).

    node build_docx.js && python fix_math_docx.py
"""
import re
import shutil
import zipfile
from pathlib import Path

DOC = Path(__file__).parent / "ViT_Mamba_IEEE_paper.docx"
KEEP_ITALIC = {"XBC"}


def upright(m):
    rpr, attrs, word = m.group(1), m.group(2), m.group(3)
    if word in KEEP_ITALIC:
        return m.group(0)
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>{rpr}<m:t{attrs}>{word}</m:t></m:r>'


tmp = DOC.with_suffix(".tmp")
with zipfile.ZipFile(DOC) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "word/document.xml":
            xml = data.decode("utf8")
            xml, n = re.subn(r'<m:r>((?:<w:rPr>.*?</w:rPr>)?)<m:t([^>]*)>([A-Za-z]{2,})</m:t></m:r>',
                             upright, xml)
            print("upright runs:", n)
            xml, n = re.subn(r'<m:r>((?:<w:rPr>.*?</w:rPr>)?)<m:t([^>]*)>Δ̃</m:t></m:r>',
                             lambda m: ('<m:acc><m:accPr><m:chr m:val="̃"/></m:accPr><m:e>'
                                        f'<m:r>{m.group(1)}<m:t{m.group(2)}>Δ</m:t></m:r></m:e></m:acc>'), xml)
            print("tilde accents:", n)
            data = xml.encode("utf8")
        zout.writestr(item, data)
shutil.move(tmp, DOC)
