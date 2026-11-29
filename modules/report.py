"""PDF analysis report built with ReportLab."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .eda import fig_to_png

PURPLE = colors.HexColor("#6C5CE7")
DARK = colors.HexColor("#1F2937")
LIGHT = colors.HexColor("#F4F2FF")
GREY = colors.HexColor("#6B7280")

_REPL = {"\u2013": "-", "\u2014": "-", "\u2192": "->", "\u2022": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"',
         "\u201d": '"', "\u2026": "...", "\u00d7": "x", "\u2265": ">=", "\u2264": "<=", "\u00b2": "2", "\u20b9": "Rs "}


def _t(x) -> str:
    """Make text safe for ReportLab's built-in Helvetica (latin-1) and XML-escape it."""
    s = str(x).replace("`", "")
    for k, v in _REPL.items():
        s = s.replace(k, v)
    s = s.encode("latin-1", "replace").decode("latin-1")
    return escape(s)


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=26, textColor=PURPLE, alignment=TA_LEFT, leading=30),
        "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=11, textColor=GREY, leading=15),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, textColor=PURPLE, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=DARK, spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13.5, textColor=DARK),
        "small": ParagraphStyle("sm", parent=ss["Normal"], fontSize=8, leading=10, textColor=GREY),
        "cell": ParagraphStyle("c", parent=ss["Normal"], fontSize=8, leading=10),
        "cellh": ParagraphStyle("ch", parent=ss["Normal"], fontSize=8, leading=10, textColor=colors.white,
                                fontName="Helvetica-Bold"),
    }


def _df_table(df: pd.DataFrame, st, col_widths=None, max_rows=25):
    df = df.head(max_rows)
    data = [[Paragraph(_t(c), st["cellh"]) for c in df.columns]]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                v = f"{v:,.4f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.1f}"
            cells.append(Paragraph(_t(str(v)[:60]), st["cell"]))
        data.append(cells)
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9D6F5")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _image(fig, max_w=16.5 * cm, max_h=11 * cm):
    png = fig_to_png(fig, dpi=130)
    iw, ih = ImageReader(io.BytesIO(png)).getSize()
    scale = min(max_w / iw, max_h / ih)
    return Image(io.BytesIO(png), width=iw * scale, height=ih * scale)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(2 * cm, 1.2 * cm, "NOVA AI - Data Intelligence Copilot")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf(dataset_name: str, prof: dict, clean_log: list, clean_stats: dict, figures: dict, ml, importance,
                 insights: dict, target=None) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=2 * cm, title="NOVA AI Analysis Report", author="NOVA AI")
    W = A4[0] - 4 * cm
    S = []

    # ---- cover
    S += [Spacer(1, 2.5 * cm), Paragraph("NOVA AI", st["title"]),
          Paragraph("Automated Data Analysis Report", st["sub"]), Spacer(1, 0.6 * cm)]
    cover = [["Dataset", _t(dataset_name)],
             ["Generated", datetime.now().strftime("%d %b %Y, %H:%M")],
             ["Rows x columns", f"{prof['rows']:,} x {prof['cols']}"],
             ["Target analysed", _t(target) if target else "None selected"]]
    if ml is not None:
        cover.append(["Task / best model", f"{ml.task.capitalize()} / {_t(ml.best_name)}"])
    ct = Table([[Paragraph(f"<b>{a}</b>", st["body"]), Paragraph(b, st["body"])] for a, b in cover],
               colWidths=[4 * cm, W - 4 * cm])
    ct.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.white),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    S += [ct, Spacer(1, 0.8 * cm), Paragraph("Executive summary", st["h1"]),
          Paragraph(_t(insights["summary"]), st["body"]), Spacer(1, 0.3 * cm)]
    key = [f for f in insights["findings"] if f["category"] in ("Drivers", "Trends", "Model", "Segments")][:5]
    for f in key:
        S.append(Paragraph(f"- <b>{_t(f['title'])}:</b> {_t(f['detail'])}", st["body"]))
        S.append(Spacer(1, 2))
    S.append(PageBreak())

    # ---- dataset overview
    S.append(Paragraph("1. Dataset overview", st["h1"]))
    ov = pd.DataFrame([["Rows", f"{prof['rows']:,}"], ["Columns", prof["cols"]],
                       ["Missing cells", f"{prof['missing_cells']:,} ({prof['missing_pct']:.2f}%)"],
                       ["Duplicate rows", f"{prof['duplicates']:,} ({prof['duplicate_pct']:.2f}%)"],
                       ["Memory", f"{prof['memory_mb']:.2f} MB"]], columns=["Metric", "Value"])
    S += [_df_table(ov, st, [5 * cm, W - 5 * cm]), Spacer(1, 8), Paragraph("Column summary", st["h2"])]
    cols = prof["columns"][["Column", "Detected type", "Missing %", "Unique", "Example"]]
    S.append(_df_table(cols, st, [4.2 * cm, 3.6 * cm, 2.2 * cm, 2 * cm, W - 12 * cm], max_rows=30))
    if len(prof["columns"]) > 30:
        S.append(Paragraph(f"... and {len(prof['columns']) - 30} more columns.", st["small"]))

    # ---- cleaning
    S.append(Paragraph("2. Data quality & cleaning", st["h1"]))
    if clean_stats:
        S.append(Paragraph(
            f"Rows {clean_stats['rows_before']:,} -> {clean_stats['rows_after']:,}; columns {clean_stats['cols_before']} -> "
            f"{clean_stats['cols_after']}; missing cells {clean_stats['missing_before']:,} -> {clean_stats['missing_after']:,}; "
            f"duplicates removed: {clean_stats['duplicates_removed']:,}.", st["body"]))
    for line in (clean_log or [])[:25]:
        S.append(Paragraph(f"- {_t(line)}", st["body"]))
    if prof["unusual"]:
        S.append(Paragraph("Data-quality flags in the original file", st["h2"]))
        S.append(_df_table(pd.DataFrame(prof["unusual"])[["Column", "Issue", "Detail"]], st,
                           [3.5 * cm, 4 * cm, W - 7.5 * cm], max_rows=20))

    # ---- EDA
    eda_names = [n for n in figures if not n.startswith(("Model", "Feature", "Confusion", "Actual", "SHAP"))]
    if eda_names:
        S.append(PageBreak())
        S.append(Paragraph("3. Exploratory data analysis", st["h1"]))
        for n in eda_names:
            S.append(KeepTogether([Paragraph(_t(n), st["h2"]), _image(figures[n]), Spacer(1, 6)]))

    # ---- findings
    S.append(PageBreak())
    S.append(Paragraph("4. Key business findings", st["h1"]))
    cur = None
    for f in insights["findings"]:
        if f["category"] != cur:
            cur = f["category"]
            S.append(Paragraph(_t(cur), st["h2"]))
        S.append(Paragraph(f"- <b>{_t(f['title'])}:</b> {_t(f['detail'])}", st["body"]))
        S.append(Spacer(1, 2))
    assoc = insights.get("associations")
    if assoc is not None and not assoc.empty:
        S.append(Paragraph(f"Association of each feature with '{_t(target)}'", st["h2"]))
        S.append(_df_table(assoc[["Feature", "Type", "Measure", "Score", "Strength", "Direction"]], st,
                           [3.6 * cm, 2 * cm, 4.2 * cm, 1.8 * cm, 2.4 * cm, W - 14 * cm], max_rows=12))

    # ---- models
    if ml is not None:
        S.append(PageBreak())
        S.append(Paragraph("5. Machine-learning results", st["h1"]))
        S.append(Paragraph(
            f"Task: <b>{ml.task}</b>. Target: <b>{_t(ml.target)}</b>. {ml.n_train:,} training rows, {ml.n_test:,} test rows "
            f"({len(ml.feature_cols)} features). Best model by {_t(ml.metric_name)}: <b>{_t(ml.best_name)}</b>.", st["body"]))
        S.append(Spacer(1, 6))
        lb = ml.leaderboard
        S.append(_df_table(lb, st, None, max_rows=10))
        for n in [n for n in figures if n.startswith(("Model", "Feature", "Confusion", "Actual", "SHAP"))]:
            S.append(Spacer(1, 8))
            S.append(KeepTogether([Paragraph(_t(n), st["h2"]), _image(figures[n], max_h=9.5 * cm)]))
        if importance is not None and not importance.empty:
            S.append(Paragraph("Top features (permutation importance)", st["h2"]))
            S.append(_df_table(importance[["Feature", "Importance", "Share %"]], st, [8 * cm, 4 * cm, 4 * cm], max_rows=10))
        if ml.dropped:
            S.append(Spacer(1, 6))
            S.append(Paragraph("Columns excluded from modelling: " +
                               ", ".join(f"{_t(k)} ({_t(v)})" for k, v in list(ml.dropped.items())[:10]), st["small"]))

    # ---- recommendations
    S.append(Paragraph("6. Recommendations", st["h1"]))
    for i, r in enumerate(insights["recommendations"], 1):
        S.append(Paragraph(f"<b>{i}.</b> {_t(r)}", st["body"]))
        S.append(Spacer(1, 3))

    S.append(Spacer(1, 10))
    S.append(Paragraph(
        "Method note: all statistics, insights and recommendations were produced by locally executed Python code "
        "(pandas, scikit-learn, SciPy) - no external AI service was used. Findings describe associations in the "
        "uploaded data and do not prove causation. Model scores are measured on a held-out test split.", st["small"]))

    doc.build(S, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
