"""Word (OOXML) helpers, adapted from the Assignment 03 report builder.
Content is produced as raw w:p / w:tbl XML strings and spliced into the Assignment 1 template."""
import os
import re
from xml.sax.saxutils import escape
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TEXT_W = 9026            # text width in twips (A4, 1" margins)
EMU_PER_PX_AT = 914400   # EMU per inch

# --------------------------------------------------------------------------- helpers
_figs = []               # (rid, filename)
_eqno = [0]
_figno = [0]
_tabno = [0]

TOKEN = re.compile(r"(\*\*.+?\*\*|_\{.+?\}|\^\{.+?\})")


def runs(text, sz=24, bold=False, italic=False, font=None, color=None):
    """Turn text with **bold**, _{sub} and ^{sup} markup into w:r elements."""
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        b, va, t = bold, None, part
        if part.startswith("**"):
            b, t = True, part[2:-2]
        elif part.startswith("_{"):
            va, t = "subscript", part[2:-1]
        elif part.startswith("^{"):
            va, t = "superscript", part[2:-1]
        rpr = ""
        if font:
            rpr += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
        if b:
            rpr += "<w:b/><w:bCs/>"
        if italic:
            rpr += "<w:i/><w:iCs/>"
        if color:
            rpr += f'<w:color w:val="{color}"/>'
        rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        if va:
            rpr += f'<w:vertAlign w:val="{va}"/>'
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>')
    return "".join(out)


def P(text, after=140, jc="both", sz=24, italic=False, keep=False):
    k = "<w:keepNext/>" if keep else ""
    return (f'<w:p><w:pPr>{k}<w:spacing w:after="{after}" w:line="360" w:lineRule="auto"/>'
            f'<w:jc w:val="{jc}"/></w:pPr>{runs(text, sz=sz, italic=italic)}</w:p>')


def H1(text):
    return ('<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:keepNext/><w:spacing w:line="360" w:lineRule="auto"/>'
            '<w:rPr><w:color w:val="000000" w:themeColor="text1"/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:pPr>'
            f'<w:r><w:rPr><w:color w:val="000000" w:themeColor="text1"/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr>'
            f'<w:t>{escape(text)}</w:t></w:r></w:p>')


def H2(text):
    return ('<w:p><w:pPr><w:pStyle w:val="Heading2"/><w:keepNext/><w:spacing w:line="360" w:lineRule="auto"/>'
            '<w:rPr><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:pPr>'
            f'<w:r><w:rPr><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr><w:t>{escape(text)}</w:t></w:r></w:p>')


def H3(text):
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="80" w:line="360" w:lineRule="auto"/></w:pPr>'
            f'{runs(text, sz=24, bold=True, color="1F3864")}</w:p>')


def BUL(text):
    return ('<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>'
            '<w:spacing w:after="100" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
            f'{runs(text)}</w:p>')


def EQ(text, number=True):
    """Display equation: centred, Cambria Math, numbered on the right."""
    tag = ""
    if number:
        _eqno[0] += 1
        tag = f'<w:r><w:tab/></w:r>{runs(f"({_eqno[0]})", sz=22)}'
    return ('<w:p><w:pPr><w:tabs><w:tab w:val="center" w:pos="4513"/><w:tab w:val="right" w:pos="9026"/></w:tabs>'
            '<w:spacing w:before="60" w:after="140" w:line="276" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:tab/></w:r>{runs(text, sz=24, font="Cambria Math")}{tag}</w:p>')


def CALC(text):
    """Worked-calculation line: indented, Cambria Math, not numbered."""
    return ('<w:p><w:pPr><w:spacing w:after="60" w:line="300" w:lineRule="auto"/><w:ind w:left="567"/></w:pPr>'
            f'{runs(text, sz=23, font="Cambria Math")}</w:p>')


def CAPTION(kind, text):
    if kind == "Figure":
        _figno[0] += 1
        n = _figno[0]
    else:
        _tabno[0] += 1
        n = _tabno[0]
    keep = "<w:keepNext/>" if kind == "Table" else ""
    return (f'<w:p><w:pPr>{keep}<w:spacing w:before="60" w:after="200"/><w:jc w:val="center"/></w:pPr>'
            f'{runs(f"**{kind} {n}:** ", sz=21)}{runs(text, sz=21, italic=True)}</w:p>')


def FIGURE(fname, caption, width_in=6.0):
    rid = f"rIdFig{len(_figs) + 1}"
    _figs.append((rid, fname))
    w, h = Image.open(os.path.join(FIG, fname)).size
    cx = int(width_in * EMU_PER_PX_AT)
    cy = int(cx * h / w)
    pid = 200 + len(_figs)
    drawing = (
        f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{pid}" name="Figure {pid}"/><wp:cNvGraphicFramePr/>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{fname}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
        '</wp:inline></w:drawing>')
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="0"/><w:jc w:val="center"/></w:pPr>'
            f'<w:r>{drawing}</w:r></w:p>' + CAPTION("Figure", caption))


def TABLE(headers, rows, widths, caption, mono_cols=(), center_cols=(), sz=21):
    """Bordered table with a blue header row. Caption goes above the table."""
    assert abs(sum(widths) - TEXT_W) < 5, (sum(widths), caption)
    border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="8EAADB"/>'
    tblpr = ('<w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>' % TEXT_W
             + "".join(border.format(s) for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
             + '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="40" w:type="dxa"/>'
             '<w:left w:w="90" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/><w:right w:w="90" w:type="dxa"/>'
             '</w:tblCellMar></w:tblPr>')
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"

    def cell(text, w, i, header=False, shade=None):
        fill = "4472C4" if header else shade
        shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else ""
        jc = "center" if (header or i in center_cols) else "left"
        font = "Cambria Math" if (i in mono_cols and not header) else None
        body = runs(text, sz=sz, bold=header, font=font, color="FFFFFF" if header else None)
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="264" w:lineRule="auto"/>'
                f'<w:jc w:val="{jc}"/></w:pPr>{body}</w:p></w:tc>')

    xml = [tblpr, grid]
    xml.append('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>'
               + "".join(cell(h, w, i, header=True) for i, (h, w) in enumerate(zip(headers, widths))) + "</w:tr>")
    for r, row in enumerate(rows):
        shade = "EEF3FA" if r % 2 == 1 else None
        xml.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>'
                   + "".join(cell(c, w, i, shade=shade) for i, (c, w) in enumerate(zip(row, widths))) + "</w:tr>")
    return CAPTION("Table", caption) + "<w:tbl>" + "".join(xml) + "</w:tbl>" + P("", after=60)


def RULE():
    return ('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="2F5496"/></w:pBdr>'
            '<w:spacing w:after="200" w:line="360" w:lineRule="auto"/></w:pPr></w:p>')


def PAGEBREAK():
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


