import re, sys, os, zipfile, shutil

sys.path.insert(0, os.path.dirname(__file__))
from refs import REFS
import c_front, c_ch1, c_ch2, c_ch3, c_ch4, c_ch5

SRC_DOCX = sys.argv[1]
OUT_DIR = sys.argv[2]

FONT = "Times New Roman"
CITE_RE = re.compile(r"\{c:([a-z0-9_,]+)\}")

BLOCKS = c_front.BLOCKS + c_ch1.BLOCKS + c_ch2.BLOCKS + c_ch3.BLOCKS + c_ch4.BLOCKS + c_ch5.BLOCKS


def texts_of(block):
    kind = block[0]
    if kind == "p":
        return [block[1]]
    if kind == "li":
        return [block[2]]
    if kind == "table":
        out = [block[1] or ""] + list(block[2])
        for row in block[3]:
            out.extend(row)
        return out
    return []


order = []
for b in BLOCKS:
    for t in texts_of(b):
        for m in CITE_RE.finditer(t):
            for k in m.group(1).split(","):
                if k not in REFS:
                    raise SystemExit(f"Unknown citation key: {k}")
                if k not in order:
                    order.append(k)
NUM = {k: i + 1 for i, k in enumerate(order)}
unused = [k for k in REFS if k not in NUM]


def fmt_nums(keys):
    nums = sorted({NUM[k] for k in keys})
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{nums[i]}–{nums[j]}")
        else:
            parts.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return "[" + ", ".join(parts) + "]"


def resolve(t):
    return CITE_RE.sub(lambda m: fmt_nums(m.group(1).split(",")), t)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def parse_runs(text):
    runs, pos = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*|\*(.+?)\*", text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False, False))
        if m.group(1) is not None:
            runs.append((m.group(1), True, False))
        else:
            runs.append((m.group(2), False, True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False, False))
    return runs


def rpr(bold=False, italic=False, size=24):
    s = f'<w:rFonts w:ascii="{FONT}" w:cs="{FONT}" w:eastAsia="{FONT}" w:hAnsi="{FONT}"/>'
    s += "<w:b/><w:bCs/>" if bold else '<w:b w:val="false"/><w:bCs w:val="false"/>'
    s += "<w:i/><w:iCs/>" if italic else '<w:i w:val="false"/><w:iCs w:val="false"/>'
    s += f'<w:color w:val="000000"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    return f"<w:rPr>{s}</w:rPr>"


def runs_xml(text, size=24, bold_all=False):
    out = []
    for t, b, i in parse_runs(resolve(text)):
        if t:
            body_t = esc(t).replace("\n", '</w:t><w:br/><w:t xml:space="preserve">')
            out.append(f'<w:r>{rpr(b or bold_all, i, size)}<w:t xml:space="preserve">{body_t}</w:t></w:r>')
    return "".join(out)


BODY_SPACING = '<w:spacing w:before="0" w:after="160" w:line="360" w:lineRule="auto"/>'


def para(text, jc="both", bold=False, size=24, spacing=BODY_SPACING, ind="", tabs=""):
    return f'<w:p><w:pPr>{tabs}{spacing}{ind}<w:jc w:val="{jc}"/></w:pPr>{runs_xml(text, size, bold)}</w:p>'


def heading(text, level, jc="left", page_break=False):
    style = {1: "Heading1", 2: "Heading2", 3: "Heading3"}[level]
    size = {1: 32, 2: 28, 3: 24}[level]
    before = {1: 0, 2: 360, 3: 240}[level]
    after = {1: 480, 2: 160, 3: 120}[level]
    pbb = "<w:pageBreakBefore/>" if page_break else ""
    ppr = (f'<w:pStyle w:val="{style}"/><w:keepNext/><w:keepLines/>{pbb}'
           f'<w:spacing w:before="{before}" w:after="{after}" w:line="276" w:lineRule="auto"/>'
           f'<w:jc w:val="{jc}"/><w:outlineLvl w:val="{level - 1}"/>')
    return f'<w:p><w:pPr>{ppr}</w:pPr><w:r>{rpr(True, False, size)}<w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>'


def li(label, text):
    ind = '<w:ind w:left="720" w:hanging="540"/>'
    sp = '<w:spacing w:before="0" w:after="120" w:line="360" w:lineRule="auto"/>'
    lab = f'<w:r>{rpr(False, False, 24)}<w:t xml:space="preserve">{esc(label)}</w:t></w:r><w:r>{rpr(False, False, 24)}<w:tab/></w:r>'
    return f'<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs>{sp}{ind}<w:jc w:val="both"/></w:pPr>{lab}{runs_xml(text, 24)}</w:p>'


def caption(text):
    ppr = ('<w:pStyle w:val="Caption"/><w:keepNext/>'
           '<w:spacing w:before="240" w:after="120" w:line="276" w:lineRule="auto"/><w:jc w:val="left"/>')
    return f'<w:p><w:pPr>{ppr}</w:pPr>{runs_xml(text, 22, True)}</w:p>'


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
FIGS = []          # (rid, source path, media name)


def png_size(path):
    import struct
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def figure(path, cap, width_in, note=None):
    src = os.path.join(FIG_DIR, path)
    w, h = png_size(src)
    n = len(FIGS) + 1
    rid, media = f"rIdFig{n}", f"figure{n}.png"
    FIGS.append((rid, src, media))
    cx = int(width_in * 914400); cy = int(cx * h / w)
    pid = 9100 + n
    pic = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
           f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{pid}" name="Figure {n}"/>'
           f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
           f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
           f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
           f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
           f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{media}"/><pic:cNvPicPr/></pic:nvPicPr>'
           f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
           f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
           f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    img = (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="60"/><w:jc w:val="center"/></w:pPr>'
           f'{pic}</w:p>')
    ppr = ('<w:pStyle w:val="FigureCaption"/>'
           '<w:spacing w:before="60" w:after="240" w:line="276" w:lineRule="auto"/><w:jc w:val="both"/>')
    out = img + f'<w:p><w:pPr>{ppr}</w:pPr>{runs_xml(cap, 22, False)}</w:p>'
    if note:
        out = out.replace('w:after="240" w:line="276"', 'w:after="40" w:line="276"', 1)
        out += (f'<w:p><w:pPr><w:spacing w:before="0" w:after="240" w:line="252" w:lineRule="auto"/>'
                f'<w:jc w:val="both"/></w:pPr>{runs_xml(note, 20, False)}</w:p>')
    return out


def table(cap, headers, rows, widths, size):
    total = sum(widths)
    out = []
    if cap:
        out.append(caption(cap))
    border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
    borders = "".join(border.format(s) for s in ["top", "left", "bottom", "right", "insideH", "insideV"])
    out.append(f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
               f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/>'
               f'<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
               f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>')
    out.append("<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>")

    def cell(text, w, header):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9D9D9"/>' if header else ""
        sp = '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
        jc = "center" if header else "left"
        p = f'<w:p><w:pPr>{sp}<w:jc w:val="{jc}"/></w:pPr>{runs_xml(text, size, header)}</w:p>'
        return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'

    out.append('<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' +
               "".join(cell(h, w, True) for h, w in zip(headers, widths)) + "</w:tr>")
    for row in rows:
        out.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' +
                   "".join(cell(c, w, False) for c, w in zip(row, widths)) + "</w:tr>")
    out.append("</w:tbl>")
    out.append('<w:p><w:pPr><w:spacing w:before="0" w:after="120"/></w:pPr></w:p>')
    return "".join(out)


def field(instr, placeholder):
    r = rpr(False, True, 22)
    return ('<w:p><w:pPr><w:spacing w:before="0" w:after="120"/></w:pPr>'
            f'<w:r>{r}<w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r>{r}<w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            f'<w:r>{r}<w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r>{r}<w:t xml:space="preserve">{esc(placeholder)}</w:t></w:r>'
            f'<w:r>{r}<w:fldChar w:fldCharType="end"/></w:r></w:p>')


PG = '<w:pgSz w:w="11906" w:h="16838" w:orient="portrait"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>'
FOOTER_REF = '<w:footerReference w:type="default" r:id="rIdFooter1"/>'


def sect_front():
    sp = (f'<w:sectPr>{FOOTER_REF}{PG}<w:pgNumType w:fmt="lowerRoman" w:start="1"/>'
          f'<w:titlePg/><w:docGrid w:linePitch="360"/></w:sectPr>')
    return f'<w:p><w:pPr>{sp}</w:pPr></w:p>'


FINAL_SECT = (f'<w:sectPr>{FOOTER_REF}{PG}<w:pgNumType w:fmt="decimal" w:start="1"/>'
              f'<w:docGrid w:linePitch="360"/></w:sectPr>')

UPDATE_MSG = "Right-click here and choose “Update Field” (or press F9) to build this list."

body = []
for b in BLOCKS:
    k = b[0]
    if k == "pb":
        body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
    elif k == "fh":
        body.append(heading(b[1], 1, jc="center"))
    elif k == "h1":
        body.append(heading(b[1], 1, jc="center", page_break=True))
    elif k == "h2":
        body.append(heading(b[1], 2))
    elif k == "h3":
        body.append(heading(b[1], 3))
    elif k == "p":
        body.append(para(b[1], jc=b[2], bold=b[3]))
    elif k == "li":
        body.append(li(b[1], b[2]))
    elif k == "table":
        body.append(table(*b[1:]))
    elif k == "toc":
        body.append(field('TOC \\o "1-3" \\h \\z \\u', UPDATE_MSG))
    elif k == "lot":
        body.append(field('TOC \\h \\z \\t "Caption,1"', UPDATE_MSG))
    elif k == "lof":
        body.append(field('TOC \\h \\z \\t "Figure Caption,1"', UPDATE_MSG))
    elif k == "fig":
        body.append(figure(*b[1:]))
    elif k == "secfront":
        body.append(sect_front())

body.append(heading("REFERENCES", 1, jc="center", page_break=True))
ref_ind = '<w:ind w:left="567" w:hanging="567"/>'
ref_sp = '<w:spacing w:before="0" w:after="100" w:line="276" w:lineRule="auto"/>'
for k in order:
    body.append(para(f"[{NUM[k]}]\t{REFS[k]}", jc="left", size=22, spacing=ref_sp,
                     ind=ref_ind, tabs='<w:tabs><w:tab w:val="left" w:pos="567"/></w:tabs>').replace(
                         "\t", '</w:t></w:r><w:r>' + rpr(False, False, 22) + '<w:tab/></w:r><w:r>' + rpr(False, False, 22) + '<w:t xml:space="preserve">', 1))

# --- assemble package ---
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
zipfile.ZipFile(SRC_DOCX).extractall(OUT_DIR)
doc_path = os.path.join(OUT_DIR, "word", "document.xml")
doc = open(doc_path, encoding="utf-8").read()
start = doc.index("<w:sectPr>")
end = doc.index("</w:sectPr>") + len("</w:sectPr>")
doc = doc[:start] + "".join(body) + FINAL_SECT + doc[end:]
open(doc_path, "w", encoding="utf-8").write(doc)

footer = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
          '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          f'<w:r>{rpr(False, False, 22)}<w:fldChar w:fldCharType="begin"/></w:r>'
          f'<w:r>{rpr(False, False, 22)}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          f'<w:r>{rpr(False, False, 22)}<w:fldChar w:fldCharType="separate"/></w:r>'
          f'<w:r>{rpr(False, False, 22)}<w:t>1</w:t></w:r>'
          f'<w:r>{rpr(False, False, 22)}<w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')
open(os.path.join(OUT_DIR, "word", "footer1.xml"), "w", encoding="utf-8").write(footer)

rels_path = os.path.join(OUT_DIR, "word", "_rels", "document.xml.rels")
rels = open(rels_path, encoding="utf-8").read()
rels = rels.replace("</Relationships>",
                    '<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>')
open(rels_path, "w", encoding="utf-8").write(rels)

ct_path = os.path.join(OUT_DIR, "[Content_Types].xml")
ct = open(ct_path, encoding="utf-8").read()
ct = ct.replace("</Types>",
                '<Override ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml" PartName="/word/footer1.xml"/></Types>')
open(ct_path, "w", encoding="utf-8").write(ct)

# figures: media files + relationships
os.makedirs(os.path.join(OUT_DIR, "word", "media"), exist_ok=True)
rels = open(rels_path, encoding="utf-8").read()
for rid, src, media in FIGS:
    shutil.copyfile(src, os.path.join(OUT_DIR, "word", "media", media))
    rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media}"/></Relationships>')
open(rels_path, "w", encoding="utf-8").write(rels)
assert 'Extension="png"' in open(ct_path, encoding="utf-8").read()

# styles: black, upright captions; add "Figure Caption" style (kept separate so the
# List of Tables and the List of Figures can be generated independently)
sty_path = os.path.join(OUT_DIR, "word", "styles.xml")
sty = open(sty_path, encoding="utf-8").read()
old_cap = re.search(r'<w:style w:type="paragraph" w:styleId="Caption">.*?</w:style>', sty, flags=re.S).group(0)
new_cap = ('<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/>'
           '<w:next w:val="Normal"/><w:uiPriority w:val="35"/><w:unhideWhenUsed/><w:qFormat/>'
           '<w:pPr><w:spacing w:after="200"/></w:pPr><w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>'
           '<w:style w:type="paragraph" w:customStyle="1" w:styleId="FigureCaption"><w:name w:val="Figure Caption"/>'
           '<w:basedOn w:val="Caption"/><w:next w:val="Normal"/><w:qFormat/></w:style>')
sty = sty.replace(old_cap, new_cap)
open(sty_path, "w", encoding="utf-8").write(sty)

st_path = os.path.join(OUT_DIR, "word", "settings.xml")
st = open(st_path, encoding="utf-8").read()
st = st.replace("<w:compat>", '<w:updateFields w:val="true"/><w:compat>', 1)
open(st_path, "w", encoding="utf-8").write(st)

print("Figures embedded:", len(FIGS))
print("References cited:", len(order))
print("Unused reference keys:", unused)
ch2_keys = []
for b in c_ch2.BLOCKS:
    for t in texts_of(b):
        for m in CITE_RE.finditer(t):
            for k in m.group(1).split(","):
                if k not in ch2_keys:
                    ch2_keys.append(k)
print("Distinct references cited in Chapter 2:", len(ch2_keys))
