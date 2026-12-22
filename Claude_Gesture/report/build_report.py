"""Builds the Capstone-II report as Word (.docx) and PDF from report/content.py.
PDF: HTML printed by Edge (page numbers via @page). DOCX: python-docx.   python report/build_report.py"""
import html, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(__file__))
import content as C
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
LOGO = os.path.join(FIG, "mru_logo.png")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
NAME = "Capstone_II_Report_Sign_Language_AI"
E = lambda s: html.escape(s)

# ---------------- HTML / PDF ----------------
CSS = """
@page { size: A4; margin: 2.3cm 2.4cm 2.2cm 2.6cm; @bottom-center { content: counter(page); font: 10pt 'Times New Roman'; color: #777; } }
@page cover { @bottom-center { content: none } }
body { font: 12pt/1.5 'Times New Roman', serif; color: #000; }
.cover { page: cover; text-align: center; }
.page { break-after: page; }
p { text-align: justify; margin: 0 0 10pt; }
h1 { font-size: 17pt; margin: 0 0 12pt; break-after: avoid; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; break-after: avoid; }
ul { margin: 0 0 10pt; padding-left: 22pt; } li { text-align: justify; margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 4pt; font-size: 10.5pt; line-height: 1.3; break-inside: avoid; }
th { background: #333; color: #fff; font-weight: bold; padding: 5pt; border: 1px solid #333; }
td { padding: 4pt 5pt; border: 1px solid #bbb; text-align: center; }
tr:nth-child(even) td { background: #f4f4f4; }
.cap { text-align: center; font-size: 10.5pt; margin: 4pt 0 14pt; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; } figure img { border: 1px solid #ddd; }
figcaption { font-size: 10.5pt; margin-top: 5pt; }
pre { font: 9.6pt/1.45 'Consolas', monospace; background: #f5f5f5; border-left: 3px solid #333; padding: 7pt 10pt; white-space: pre-wrap; break-inside: avoid; margin: 0 0 12pt; }
.toc div { display: flex; align-items: baseline; margin: 5pt 0; } .toc .sub { padding-left: 22pt; }
.toc span.fill { flex: 1; border-bottom: 1px dotted #000; margin: 0 4pt; } .toc b, .toc .t { white-space: nowrap; }
.sig { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10pt; margin-top: 50pt; }
td.on { background: #333 !important; }
"""


def blocks_html(blocks):
    out = []
    for b in blocks:
        k = b[0]
        if k == "h1": out.append(f"<h1>{E(b[1])}</h1>")
        elif k == "h2": out.append(f"<h2>{E(b[1])}</h2>")
        elif k == "p": out.append(f"<p>{E(b[1])}</p>")
        elif k == "bul": out.append("<ul>" + "".join(f"<li>{E(i)}</li>" for i in b[1]) + "</ul>")
        elif k == "code": out.append(f"<pre>{E(b[1])}</pre>")
        elif k == "break": out.append('<div style="break-after:page"></div>')
        elif k == "img":
            out.append(f'<figure><img src="fig/{b[1]}" style="width:{b[3]}%"><figcaption>{E(b[2])}</figcaption></figure>')
        elif k == "table":
            _, cap, head, rows, widths = b
            t = "<table><colgroup>" + "".join(f'<col style="width:{x}%">' for x in widths) + "</colgroup><tr>" + "".join(f"<th>{E(h)}</th>" for h in head) + "</tr>"
            for r in rows:
                bold = r[0] in ("Total", "Capstone-II (this work)")
                t += "<tr>" + "".join(f"<td>{'<b>' if bold else ''}{E(str(c))}{'</b>' if bold else ''}</td>" for c in r) + "</tr>"
            out.append('<div style="break-inside:avoid">' + t + f'</table><div class="cap">{E(cap)}</div></div>')
        elif k == "gantt":
            _, cap, phases = b
            t = '<table><colgroup><col style="width:36%">' + '<col style="width:8%">' * 8 + "</colgroup><tr><th>Phase</th>" + "".join(f"<th>W{i}</th>" for i in range(1, 9)) + "</tr>"
            for name, weeks in phases:
                t += f'<tr><td style="text-align:left">{E(name)}</td>' + "".join(f'<td class="{"on" if i in weeks else ""}"></td>' for i in range(1, 9)) + "</tr>"
            out.append(t + f'</table><div class="cap">{E(cap)}</div>')
    return "\n".join(out)


def toc_html(pages):
    rows = []
    for title, _, subs in C.TOC:
        rows.append(f'<div><b>{E(title)}</b><span class="fill"></span><b>{pages.get(title, "")}</b></div>')
        for i, s in enumerate(subs, 1):
            num = title.split(".")[0]
            rows.append(f'<div class="sub"><span class="t">{num}.{i} {E(s)}</span><span class="fill"></span><span>{pages.get(f"{num}.{i} {s}", "")}</span></div>')
    return '<div class="toc">' + "".join(rows) + "</div>"


def cover_html():
    c = C.COVER
    studs = "<br>".join(f"{n} &nbsp;({r})" for n, r in c["students"])
    logo = f'<img src="fig/mru_logo.png" style="width:52%;margin:26pt 0">' if os.path.exists(LOGO) else '<div style="height:90pt"></div>'
    return f"""<section class="cover page"><div style="height:40pt"></div>
<p style="text-align:center;font-size:15pt">{c['kind']}</p><p style="text-align:center">On</p>
<h1 style="font-size:28pt;line-height:1.25;margin:6pt 0 4pt">{E(C.TITLE)}</h1>
<p style="text-align:center;font-size:13pt;font-style:italic">{E(C.SUBTITLE)}</p>
<p style="text-align:center;font-style:italic;font-size:12pt">submitted in partial fulfilment of the requirements for the award of the degree of</p>
<p style="text-align:center;font-size:17pt;font-weight:bold;margin:0">{c['degree']}</p><p style="text-align:center;font-weight:bold">in</p>
<p style="text-align:center;font-size:17pt;font-weight:bold">{c['branch']}</p>{logo}
<div style="display:flex;justify-content:space-between;text-align:left;font-size:12pt;margin-top:10pt">
<div><b>Submitted by</b><br>{studs}</div><div><b>Under the supervision of</b><br>{c['supervisor'][0]}<br>({c['supervisor'][1]})</div></div>
<p style="text-align:center;font-size:16pt;font-weight:bold;margin-top:30pt;line-height:1.35">{E(c['dept']).replace(chr(10), '<br>')}<br>{c['date']}</p></section>"""


def front_html(pages):
    cert = "".join(f"<p>{E(p)}</p>" for p in C.CERT)
    decl = "".join(f"<p>{E(p)}</p>" for p in C.DECL)
    sig = "".join(f"<div>{n}<br>Roll No: {r}<br><br>Signature</div>" for n, r in C.COVER["students"])
    abst = "".join(f"<p>{E(p)}</p>" for p in C.ABSTRACT)
    return f"""<section class="page"><div style="height:30pt"></div><h2 style="text-align:center;text-decoration:underline">SUPERVISOR CERTIFICATE</h2>{cert}
<p style="margin-top:30pt">Date:<br>Place: Faridabad</p><p style="margin-top:30pt">(Signature of Supervisor)<br>Name of Supervisor: {C.COVER['supervisor'][0]}<br>
Designation: {C.COVER['supervisor'][1]}<br>Department: Computer Science and Technology</p></section>
<section class="page"><div style="height:30pt"></div><h2 style="text-align:center;text-decoration:underline">STUDENT DECLARATION</h2>{decl}
<p style="margin-top:24pt">Date: ____________________<br>Place: Faridabad</p><div class="sig">{sig}</div></section>
<section class="page"><h2 style="text-align:center;text-decoration:underline;font-size:15pt">ABSTRACT</h2>{abst}
<p><i>Keywords: {E(C.KEYWORDS)}</i></p></section>
<section class="page"><h2 style="text-align:center">Table of Contents</h2>{toc_html(pages)}</section>"""


def refs_html():
    return "<h1>6. References</h1>" + "".join(f'<p style="text-align:left;padding-left:30pt;text-indent:-30pt;margin-bottom:7pt">[{i}] &nbsp;{E(r)}</p>' for i, r in enumerate(C.REFS, 1))


def render_pdf(pages):
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{cover_html()}{front_html(pages)}{blocks_html(C.B)}{refs_html()}</body></html>"
    hp = os.path.join(HERE, NAME + ".html"); open(hp, "w", encoding="utf-8").write(doc)
    pdf = os.path.join(HERE, NAME + ".pdf")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file:///" + hp.replace("\\", "/")], capture_output=True, timeout=120)
    return pdf


def find_pages(pdf):
    """Second pass: look up the printed page number of every TOC heading."""
    import pypdf
    texts = [re.sub(r"\s+", " ", p.extract_text() or "") for p in pypdf.PdfReader(pdf).pages]
    pages = {}
    start = next(i for i, t in enumerate(texts) if "Table of Contents" in t) + 1  # body starts after the TOC page
    for title, _, subs in C.TOC:
        num = title.split(".")[0]
        for key, needle in [(title, title)] + [(f"{num}.{i} {s}", f"{num}.{i} {s.split('/')[0][:18]}") for i, s in enumerate(subs, 1)]:
            for i in range(start, len(texts)):
                if needle.lower() in texts[i].lower():
                    pages[key] = i + 1; start = i; break
    return pages


# ---------------- DOCX ----------------
def set_cell_bg(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hex_); tcPr.append(s)


def page_number_field(par):
    for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = par.add_run()
        if t:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), t); r._r.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)


def build_docx(pages):
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(8); st.paragraph_format.line_spacing = 1.5
    for name, size in (("Heading 1", 17), ("Heading 2", 13.5)):
        h = d.styles[name]; h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0); h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        h.paragraph_format.space_before = Pt(14 if name == "Heading 2" else 0); h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True
    sec = d.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21)
    sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(2.6), Cm(2.4), Cm(2.3), Cm(2.2)
    sec.different_first_page_header_footer = True
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; page_number_field(fp)

    def para(text="", size=None, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=None):
        p = d.add_paragraph(); p.alignment = align
        if text:
            r = p.add_run(text); r.bold, r.italic = bold, italic
            if size: r.font.size = Pt(size)
        if after is not None: p.paragraph_format.space_after = Pt(after)
        return p

    def brk(): d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    CEN = WD_ALIGN_PARAGRAPH.CENTER
    c = C.COVER
    para("", after=30); para(c["kind"], 15, align=CEN, after=2); para("On", align=CEN, after=2)
    para(C.TITLE, 26, True, align=CEN, after=2); para(C.SUBTITLE, 13, italic=True, align=CEN)
    para("submitted in partial fulfilment of the requirements for the award of the degree of", 12, italic=True, align=CEN, after=4)
    para(c["degree"], 16, True, align=CEN, after=0); para("in", bold=True, align=CEN, after=0); para(c["branch"], 16, True, align=CEN)
    if os.path.exists(LOGO): d.add_paragraph().add_run().add_picture(LOGO, width=Cm(8)); d.paragraphs[-1].alignment = CEN
    t = d.add_table(rows=1, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    l = t.cell(0, 0).paragraphs[0]; l.add_run("Submitted by\n").bold = True; l.add_run("\n".join(f"{n} ({r})" for n, r in c["students"]))
    rr = t.cell(0, 1).paragraphs[0]; rr.add_run("Under the supervision of\n").bold = True; rr.add_run(f"{c['supervisor'][0]}\n({c['supervisor'][1]})")
    para("", after=10); para(c["dept"].replace("\n", ", ") + "\n" + c["date"], 15, True, align=CEN); brk()

    para("SUPERVISOR CERTIFICATE", 13.5, True, align=CEN)
    for p_ in C.CERT: para(p_)
    para("Date:\nPlace: Faridabad"); para(f"(Signature of Supervisor)\nName of Supervisor: {c['supervisor'][0]}\nDesignation: {c['supervisor'][1]}\nDepartment: Computer Science and Technology"); brk()
    para("STUDENT DECLARATION", 13.5, True, align=CEN)
    for p_ in C.DECL: para(p_)
    para("Date: ____________________\nPlace: Faridabad")
    t = d.add_table(rows=1, cols=3)
    for i, (n, r) in enumerate(c["students"]): t.cell(0, i).text = f"{n}\nRoll No: {r}\n\nSignature"
    brk()
    para("ABSTRACT", 15, True, align=CEN)
    for p_ in C.ABSTRACT: para(p_)
    para("Keywords: " + C.KEYWORDS, italic=True); brk()
    para("Table of Contents", 14, True, align=CEN)
    for title, _, subs in C.TOC:
        num = title.split(".")[0]
        p = para(f"{title}\t{pages.get(title, '')}", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16), alignment=2, leader=1)  # right, dots
        for i, s in enumerate(subs, 1):
            p = para(f"{num}.{i} {s}\t{pages.get(f'{num}.{i} {s}', '')}", align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
            p.paragraph_format.left_indent = Cm(1); p.paragraph_format.tab_stops.add_tab_stop(Cm(16), alignment=2, leader=1)
    brk()

    for b in C.B + [("h1", "6. References")]:
        k = b[0]
        if k == "h1": d.add_heading(b[1], 1)
        elif k == "h2": d.add_heading(b[1], 2)
        elif k == "p": para(b[1])
        elif k == "bul":
            for i in b[1]: p = d.add_paragraph(i, style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif k == "code":
            p = d.add_paragraph(); p.paragraph_format.line_spacing = 1.1; p.paragraph_format.left_indent = Cm(0.5)
            r = p.add_run(b[1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif k == "break": brk()
        elif k == "img":
            d.add_paragraph().add_run().add_picture(os.path.join(FIG, b[1]), width=Cm(16 * b[3] / 100)); d.paragraphs[-1].alignment = CEN
            para(b[2], 10.5, align=CEN)
        elif k in ("table", "gantt"):
            if k == "table": _, cap, head, rows, widths = b
            else:
                _, cap, phases = b; head = ["Phase"] + [f"W{i}" for i in range(1, 9)]; widths = [36] + [8] * 8
                rows = [[n] + ["" for _ in range(8)] for n, _ in phases]
            t = d.add_table(rows=1 + len(rows), cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, h in enumerate(head):
                cell = t.cell(0, j); cell.text = h; set_cell_bg(cell, "333333")
                run = cell.paragraphs[0].runs[0]; run.bold = True; run.font.color.rgb = RGBColor(255, 255, 255); run.font.size = Pt(10)
            for i, r in enumerate(rows, 1):
                for j, v in enumerate(r):
                    cell = t.cell(i, j); cell.text = str(v)
                    if cell.paragraphs[0].runs: cell.paragraphs[0].runs[0].font.size = Pt(10)
                    if k == "gantt" and j and j in phases[i - 1][1]: set_cell_bg(cell, "333333")
            for j, wv in enumerate(widths):
                for row in t.rows: row.cells[j].width = Cm(16 * wv / 100)
            para(cap, 10.5, align=CEN)
    for i, r in enumerate(C.REFS, 1):
        p = para(f"[{i}]  {r}", align=WD_ALIGN_PARAGRAPH.LEFT, after=4); p.paragraph_format.left_indent = Cm(1); p.paragraph_format.first_line_indent = Cm(-1)
    out = os.path.join(HERE, NAME + ".docx"); d.save(out); return out


if __name__ == "__main__":
    pdf = render_pdf({})
    pages = find_pages(pdf)
    pdf = render_pdf(pages)
    print("pages found:", len(pages), "of", sum(1 + len(s) for _, _, s in C.TOC))
    print(pdf); print(build_docx(pages))
