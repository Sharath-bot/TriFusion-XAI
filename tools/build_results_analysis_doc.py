from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
ASSETS = DOCS / "generated_assets"
OUTPUT = DOCS / "TriFusion_XAI_Results_and_Split_Analysis.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(15, 23, 42)
MUTED = RGBColor(71, 85, 105)
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
WHITE = "FFFFFF"


def fmt(value, digits: int = 3) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}"


def fmt_int(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{int(value):,}"


def load_data() -> dict[str, pd.DataFrame]:
    return {
        "baseline": pd.read_csv(RESULTS / "baseline_v2" / "tables" / "baseline_results_all.csv"),
        "split_comparison": pd.read_csv(RESULTS / "baseline_v2" / "tables" / "split_comparison.csv"),
        "xgboost": pd.read_csv(RESULTS / "deployment_v2" / "xgboost" / "xgboost_results.csv"),
        "fusion": pd.read_csv(RESULTS / "deployment_v2" / "late_fusion" / "late_fusion_results.csv"),
    }


def build_summaries(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    baseline = data["baseline"].copy()
    split_order = ["50:50", "70:30", "75:25", "80:20", "90:10"]

    sample_rows = []
    total_samples = None
    for split in split_order:
        row = baseline[baseline["Split"] == split].iloc[0]
        test_samples = int(row[["TN", "FP", "FN", "TP"]].sum())
        if total_samples is None:
            left, right = split.split(":")
            train_fraction = int(left) / 100
            total_samples = round(test_samples / (1 - train_fraction))
        sample_rows.append(
            {
                "Split": split,
                "Train Samples": int(total_samples - test_samples),
                "Test Samples": test_samples,
            }
        )
    samples = pd.DataFrame(sample_rows)

    best_by_split = (
        baseline.sort_values(["Split", "ROC_AUC", "F1", "MCC"], ascending=[True, False, False, False])
        .groupby("Split", as_index=False)
        .head(1)
        .merge(samples, on="Split", how="left")
    )
    best_by_split["Rank"] = best_by_split["ROC_AUC"].rank(ascending=False, method="dense").astype(int)
    best_by_split = best_by_split.sort_values("Rank")

    best_by_modality_split = (
        baseline.sort_values(["Split", "Dataset", "ROC_AUC", "F1", "MCC"], ascending=[True, True, False, False, False])
        .groupby(["Split", "Dataset"], as_index=False)
        .head(1)
    )
    best_by_modality_split["Split"] = pd.Categorical(best_by_modality_split["Split"], categories=split_order, ordered=True)
    best_by_modality_split["Dataset"] = pd.Categorical(
        best_by_modality_split["Dataset"],
        categories=["Clinical", "Laboratory", "Lifestyle"],
        ordered=True,
    )
    best_by_modality_split = best_by_modality_split.sort_values(["Split", "Dataset"])

    xgb = data["xgboost"].copy()
    xgb["Model"] = "Optimized XGBoost"
    xgb_display = xgb.rename(
        columns={
            "modality": "Dataset",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "specificity": "Specificity",
            "f1": "F1",
            "roc_auc": "ROC_AUC",
            "mcc": "MCC",
        }
    )
    xgb_display["Dataset"] = xgb_display["Dataset"].str.title()

    fusion = data["fusion"].copy()
    fusion_display = pd.DataFrame(
        [
            {
                "Model": "Late Fusion",
                "Accuracy": fusion.loc[0, "accuracy"],
                "Precision": fusion.loc[0, "precision"],
                "Recall": fusion.loc[0, "recall"],
                "Specificity": fusion.loc[0, "specificity"],
                "F1": fusion.loc[0, "f1"],
                "ROC_AUC": fusion.loc[0, "roc_auc"],
                "MCC": fusion.loc[0, "mcc"],
                "Balanced Accuracy": fusion.loc[0, "balanced_accuracy"],
                "Train Samples": int(fusion.loc[0, "train_rows"]),
                "Test Samples": int(fusion.loc[0, "test_rows"]),
            }
        ]
    )

    return {
        "samples": samples,
        "best_by_split": best_by_split,
        "best_by_modality_split": best_by_modality_split,
        "xgb_display": xgb_display,
        "fusion_display": fusion_display,
    }


def get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    if bold:
        candidates = [
            "C:/Windows/Fonts/calibrib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ] + candidates
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_text(draw: ImageDraw.ImageDraw, xy, text: str, font, fill=(15, 23, 42), anchor=None):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def create_line_chart(best: pd.DataFrame, path: Path) -> None:
    width, height = 1500, 820
    margin_left, margin_right, margin_top, margin_bottom = 135, 60, 95, 135
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = get_font(34, bold=True)
    label_font = get_font(22)
    small_font = get_font(18)
    colors = {"Clinical": (37, 99, 235), "Laboratory": (15, 118, 110), "Lifestyle": (202, 138, 4)}

    draw_text(draw, (margin_left, 32), "Best Baseline ROC-AUC Across Train/Test Splits", title_font)
    draw_text(draw, (margin_left, 72), "Each line uses the best baseline model for that modality and split.", small_font, fill=(71, 85, 105))

    plot_x0, plot_y0 = margin_left, margin_top
    plot_x1, plot_y1 = width - margin_right, height - margin_bottom
    draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], outline=(203, 213, 225), width=2)

    y_min, y_max = 0.55, 0.95
    ticks = [0.55, 0.65, 0.75, 0.85, 0.95]
    for tick in ticks:
        y = plot_y1 - (tick - y_min) / (y_max - y_min) * (plot_y1 - plot_y0)
        draw.line([plot_x0, y, plot_x1, y], fill=(226, 232, 240), width=1)
        draw_text(draw, (plot_x0 - 18, y), f"{tick:.2f}", small_font, fill=(71, 85, 105), anchor="ra")

    splits = ["50:50", "70:30", "75:25", "80:20", "90:10"]
    x_positions = [
        plot_x0 + i * ((plot_x1 - plot_x0) / (len(splits) - 1))
        for i in range(len(splits))
    ]
    for x, split in zip(x_positions, splits):
        draw.line([x, plot_y1, x, plot_y1 + 9], fill=(71, 85, 105), width=2)
        draw_text(draw, (x, plot_y1 + 18), split, label_font, fill=(71, 85, 105), anchor="mt")

    for dataset, group in best.groupby("Dataset"):
        group = group.copy()
        group["Split"] = group["Split"].astype(str)
        values = [float(group[group["Split"] == split]["ROC_AUC"].iloc[0]) for split in splits]
        points = []
        for x, value in zip(x_positions, values):
            y = plot_y1 - (value - y_min) / (y_max - y_min) * (plot_y1 - plot_y0)
            points.append((x, y))
        color = colors[str(dataset)]
        draw.line(points, fill=color, width=5, joint="curve")
        for x, y in points:
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=color)

    legend_x = plot_x0
    legend_y = height - 72
    for dataset in ["Clinical", "Laboratory", "Lifestyle"]:
        color = colors[dataset]
        draw.rectangle([legend_x, legend_y, legend_x + 28, legend_y + 16], fill=color)
        draw_text(draw, (legend_x + 38, legend_y - 3), dataset, label_font)
        legend_x += 225

    draw_text(draw, (plot_x0, height - 32), "Source: results/baseline_v2/tables/baseline_results_all.csv", small_font, fill=(100, 116, 139))
    image.save(path)


def create_deployment_bar_chart(xgb: pd.DataFrame, fusion: pd.DataFrame, path: Path) -> None:
    width, height = 1500, 820
    margin_left, margin_right, margin_top, margin_bottom = 135, 70, 95, 155
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = get_font(34, bold=True)
    label_font = get_font(20)
    small_font = get_font(18)

    rows = []
    for _, row in xgb.iterrows():
        rows.append((f"{row['Dataset']} XGB", float(row["F1"]), float(row["ROC_AUC"])))
    rows.append(("Late Fusion", float(fusion.loc[0, "F1"]), float(fusion.loc[0, "ROC_AUC"])))

    draw_text(draw, (margin_left, 32), "Final Deployment Metrics", title_font)
    draw_text(draw, (margin_left, 72), "F1 and ROC-AUC for optimized XGBoost models and final late fusion.", small_font, fill=(71, 85, 105))

    plot_x0, plot_y0 = margin_left, margin_top
    plot_x1, plot_y1 = width - margin_right, height - margin_bottom
    draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], outline=(203, 213, 225), width=2)

    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        y = plot_y1 - tick * (plot_y1 - plot_y0)
        draw.line([plot_x0, y, plot_x1, y], fill=(226, 232, 240), width=1)
        draw_text(draw, (plot_x0 - 18, y), f"{tick:.2f}", small_font, fill=(71, 85, 105), anchor="ra")

    group_width = (plot_x1 - plot_x0) / len(rows)
    bar_width = group_width * 0.22
    colors = {"F1": (37, 99, 235), "ROC-AUC": (15, 118, 110)}
    for i, (label, f1, roc) in enumerate(rows):
        center = plot_x0 + group_width * i + group_width / 2
        for j, (metric, value) in enumerate([("F1", f1), ("ROC-AUC", roc)]):
            x0 = center + (j - 0.5) * bar_width * 1.35 - bar_width / 2
            x1 = x0 + bar_width
            y0 = plot_y1 - value * (plot_y1 - plot_y0)
            draw.rectangle([x0, y0, x1, plot_y1], fill=colors[metric])
            draw_text(draw, ((x0 + x1) / 2, y0 - 24), f"{value:.3f}", small_font, fill=(15, 23, 42), anchor="mm")
        draw_text(draw, (center, plot_y1 + 24), label, label_font, fill=(71, 85, 105), anchor="mt")

    legend_x = plot_x0
    legend_y = height - 78
    for metric in ["F1", "ROC-AUC"]:
        draw.rectangle([legend_x, legend_y, legend_x + 28, legend_y + 16], fill=colors[metric])
        draw_text(draw, (legend_x + 38, legend_y - 3), metric, label_font)
        legend_x += 180

    draw_text(draw, (plot_x0, height - 32), "Source: deployment_v2 xgboost and late_fusion result files", small_font, fill=(100, 116, 139))
    image.save(path)


def set_run_font(run, name="Calibri", size=None, color=None, bold=None, italic=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:ascii"), name)
    rpr.rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_paragraph_spacing(paragraph, before=0, after=6, line=1.10):
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = line


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.10

    for style_name in ["List Bullet", "List Number"]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.line_spacing = 1.167

    header = section.header
    hp = header.paragraphs[0]
    hp.text = "TriFusion-XAI Results Analysis"
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(hp.runs[0], size=9, color=MUTED)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = fp.add_run("Page ")
    set_run_font(run, size=9, color=MUTED)
    add_page_number(fp)
    return doc


def paragraph_border_bottom(paragraph, color="B7C5D8", size="8"):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    p_bdr.append(bottom)


def add_title_block(doc: Document):
    p = doc.add_paragraph()
    set_paragraph_spacing(p, before=18, after=3)
    r = p.add_run("TriFusion-XAI")
    set_run_font(r, size=26, color=INK, bold=True)

    p = doc.add_paragraph()
    set_paragraph_spacing(p, before=0, after=12)
    r = p.add_run("Results and Train-Test Split Analysis")
    set_run_font(r, size=16, color=MUTED)

    rows = [
        ("Document purpose", "Guide-ready results narrative for thesis review and paper drafting"),
        ("Experiment focus", "Baseline split study, optimized XGBoost models, and final late-fusion deployment"),
        ("Primary result files", "results/baseline_v2/tables and results/deployment_v2"),
        ("Prepared on", date.today().isoformat()),
    ]
    table = add_table(doc, ["Field", "Details"], rows, [1.75, 4.75], font_size=9.5)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT

    rule = doc.add_paragraph()
    paragraph_border_bottom(rule)
    set_paragraph_spacing(rule, before=10, after=10)


def add_para(doc: Document, text: str, style=None, bold_prefix: str | None = None):
    p = doc.add_paragraph(style=style)
    set_paragraph_spacing(p)
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        set_run_font(run, bold=True)
        rest = text[len(bold_prefix):]
        if rest:
            p.add_run(rest)
    else:
        p.add_run(text)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    return p


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin_name, margin_value in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(margin_value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_in: float):
    width = int(width_in * 1440)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width))
    tc_w.set(qn("w:type"), "dxa")


def fix_table_geometry(table, widths_in: list[float], indent_dxa: int = 120):
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(int(w * 1440) for w in widths_in)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")

    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")

    tbl_grid = tbl.tblGrid
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths_in:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(int(width * 1440)))
        tbl_grid.append(grid_col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            set_cell_width(cell, widths_in[idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_row_behavior(row, repeat_header: bool = False):
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    if repeat_header and tr_pr.find(qn("w:tblHeader")) is None:
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)


def add_table(doc: Document, headers: list[str], rows: list[list[str] | tuple], widths: list[float], font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_row_behavior(table.rows[0], repeat_header=True)
    hdr = table.rows[0].cells
    for idx, header in enumerate(headers):
        hdr[idx].text = ""
        p = hdr[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header)
        set_run_font(run, size=font_size, color=INK, bold=True)
        set_cell_shading(hdr[idx], LIGHT_BLUE)

    for row_values in rows:
        row = table.add_row()
        set_row_behavior(row)
        cells = row.cells
        for idx, value in enumerate(row_values):
            cells[idx].text = ""
            p = cells[idx].paragraphs[0]
            if idx == 0 or isinstance(value, str) and len(value) > 12 and not value.replace(".", "", 1).isdigit():
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            set_run_font(run, size=font_size, color=INK)

    fix_table_geometry(table, widths)
    return table


def add_callout(doc: Document, label: str, text: str):
    table = add_table(doc, [label], [[text]], [6.5], font_size=10)
    set_cell_shading(table.rows[0].cells[0], LIGHT_BLUE)
    set_cell_shading(table.rows[1].cells[0], LIGHT_GRAY)
    p = doc.add_paragraph()
    set_paragraph_spacing(p, after=6)
    return table


def add_figure(doc: Document, image_path: Path, caption: str):
    doc.add_picture(str(image_path), width=Inches(6.3))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_spacing(p, before=2, after=8)
    r = p.add_run(caption)
    set_run_font(r, size=9, color=MUTED, italic=True)


def build_document():
    DOCS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)

    data = load_data()
    summaries = build_summaries(data)
    roc_chart = ASSETS / "split_roc_auc_trend.png"
    deploy_chart = ASSETS / "deployment_metrics.png"
    create_line_chart(summaries["best_by_modality_split"], roc_chart)
    create_deployment_bar_chart(summaries["xgb_display"], summaries["fusion_display"], deploy_chart)

    doc = setup_document()
    props = doc.core_properties
    props.title = "TriFusion-XAI Results and Train-Test Split Analysis"
    props.subject = "Experimental results narrative for thesis review"
    props.author = "TriFusion-XAI"
    props.keywords = "diabetes screening, train-test split, XGBoost, late fusion, SHAP"

    add_title_block(doc)

    add_callout(
        doc,
        "Key conclusion",
        (
            "The full split experiment shows that the strongest baseline performance comes from the "
            "Laboratory modality, with SVM winning every split by ROC-AUC. The final deployment uses "
            "the 80/20 split because it gives the optimized XGBoost and late-fusion workflow 9,537 "
            "training samples while retaining a 2,385-patient holdout set. This is a defensible "
            "balance between learning capacity and evaluation reliability."
        ),
    )

    doc.add_heading("1. Why Multiple Train-Test Splits Were Tested", level=1)
    add_para(
        doc,
        (
            "Multiple train-test splits were tested to verify whether model performance was stable as "
            "the amount of training data changed. In a medical screening model, a single split can be "
            "misleading because a favorable test partition may overstate performance. The split study "
            "therefore checks model robustness, compares modality behavior, and supports the final "
            "selection of the deployment training setup."
        ),
    )
    for item in [
        "50/50 provides the largest test set and is useful for conservative evaluation, but the model has less training data.",
        "70/30 and 75/25 provide middle-ground checks between learning capacity and test-set size.",
        "80/20 gives the model more training data while still preserving a sizable test set.",
        "90/10 maximizes training data, but its smaller test set makes the evaluation estimate less stable.",
    ]:
        add_bullet(doc, item)

    doc.add_page_break()
    doc.add_heading("2. Experiment Setup", level=1)
    sample_rows = [
        [row["Split"], fmt_int(row["Train Samples"]), fmt_int(row["Test Samples"]), f"{int(row['Train Samples'] + row['Test Samples']):,}"]
        for _, row in summaries["samples"].iterrows()
    ]
    add_table(doc, ["Split", "Train Samples", "Test Samples", "Total"], sample_rows, [1.0, 1.7, 1.7, 1.3], font_size=9.5)
    add_para(
        doc,
        (
            "The baseline split experiment evaluated Clinical, Laboratory, and Lifestyle modalities "
            "across Decision Tree, Random Forest, and SVM models. Metrics reported here include "
            "accuracy, precision, recall, specificity, F1, ROC-AUC, MCC, and Kappa where available."
        ),
    )

    doc.add_heading("3. Overall Split Comparison", level=1)
    add_para(
        doc,
        (
            "Table 2 identifies the best baseline row for each split by ROC-AUC, using F1 and MCC as "
            "secondary tie-breakers. This table answers which split produced the strongest baseline "
            "result in the saved experiment."
        ),
    )
    overall_rows = []
    for _, row in summaries["best_by_split"].sort_values("Split").iterrows():
        overall_rows.append(
            [
                row["Split"],
                fmt_int(row["Train Samples"]),
                fmt_int(row["Test Samples"]),
                f"{row['Dataset']} {row['Model']}",
                fmt(row["Accuracy"]),
                fmt(row["F1"]),
                fmt(row["ROC_AUC"]),
                fmt(row["MCC"]),
                str(row["Rank"]),
            ]
        )
    add_table(
        doc,
        ["Split", "Train", "Test", "Best Baseline", "Acc.", "F1", "ROC-AUC", "MCC", "Rank"],
        overall_rows,
        [0.62, 0.72, 0.72, 1.55, 0.55, 0.52, 0.66, 0.55, 0.46],
        font_size=8.2,
    )
    add_para(
        doc,
        (
            "Observation: Laboratory SVM is the best baseline model in every split. Its strongest "
            "ROC-AUC is observed at 50/50 (0.927), while 80/20 remains close (0.915) with substantially "
            "more training data. This supports using the split study as a robustness analysis rather "
            "than treating one split as universally dominant."
        ),
        bold_prefix="Observation:",
    )

    add_figure(doc, roc_chart, "Figure 1. ROC-AUC trend for the best baseline model within each modality and split.")

    doc.add_heading("4. Model-Wise and Modality-Wise Comparison", level=1)
    add_para(
        doc,
        (
            "The modality-wise table shows that model behavior was not identical across data sources. "
            "Laboratory variables produced the strongest and most stable results, Clinical variables "
            "showed high recall but lower precision, and Lifestyle-only prediction was the weakest."
        ),
    )
    modality_rows = []
    for _, row in summaries["best_by_modality_split"].iterrows():
        modality_rows.append(
            [
                row["Split"],
                row["Dataset"],
                row["Model"],
                fmt(row["Accuracy"]),
                fmt(row["Precision"]),
                fmt(row["Recall"]),
                fmt(row["Specificity"]),
                fmt(row["F1"]),
                fmt(row["ROC_AUC"]),
                fmt(row["MCC"]),
            ]
        )
    add_table(
        doc,
        ["Split", "Modality", "Model", "Acc.", "Prec.", "Recall", "Spec.", "F1", "ROC", "MCC"],
        modality_rows,
        [0.56, 0.74, 0.55, 0.48, 0.50, 0.55, 0.50, 0.48, 0.48, 0.46],
        font_size=7.8,
    )

    doc.add_heading("5. Trend Analysis", level=1)
    trend_rows = [
        [
            "Accuracy",
            "Stable but modality-dependent",
            "Laboratory accuracy remains near 0.90 across all splits; Clinical and Lifestyle are lower.",
        ],
        [
            "Recall",
            "High for Clinical and Laboratory SVM",
            "High recall indicates strong sensitivity, useful for screening, but precision must also be considered.",
        ],
        [
            "ROC-AUC",
            "Laboratory dominates",
            "Laboratory ROC-AUC stays above 0.914 across all split winners, showing strong separation ability.",
        ],
        [
            "MCC",
            "Best for Laboratory",
            "MCC is strongest in Laboratory models, which is important because the diabetic class is smaller.",
        ],
        [
            "Split stability",
            "No single split dominates all modalities",
            "This is why the final choice should consider both metrics and evaluation reliability.",
        ],
    ]
    add_table(doc, ["Metric", "Trend", "Interpretation"], trend_rows, [1.0, 1.65, 3.85], font_size=9)

    doc.add_heading("6. Winner Analysis", level=1)
    winner_rows = [
        [
            "50/50",
            "Laboratory SVM",
            "Best overall ROC-AUC and F1 in the baseline split study.",
            "Less training data for complex models.",
        ],
        [
            "70/30",
            "Laboratory SVM",
            "Maintains strong recall and ROC-AUC with more training data.",
            "Slightly lower ROC-AUC than 50/50.",
        ],
        [
            "75/25",
            "Laboratory SVM",
            "Very similar to 70/30, suggesting stable Laboratory signal.",
            "No clear advantage over adjacent splits.",
        ],
        [
            "80/20",
            "Laboratory SVM",
            "Preserves a 2,385-patient holdout while giving more training data.",
            "Baseline metrics are slightly below 50/50, but it is better suited for final optimized training.",
        ],
        [
            "90/10",
            "Laboratory SVM",
            "Strong ROC-AUC with maximum training size.",
            "Only 1,193 test samples, so estimates are less stable.",
        ],
    ]
    add_table(doc, ["Split", "Winner", "Why it won", "Caveat"], winner_rows, [0.7, 1.15, 2.75, 1.9], font_size=8.6)

    doc.add_heading("7. Final Decision: Why 80/20 Was Used for Deployment", level=1)
    decision_rows = [
        [
            "Training capacity",
            "80/20 provides 9,537 training samples, more than 50/50, 70/30, and 75/25.",
        ],
        [
            "Evaluation reliability",
            "The 2,385-patient holdout is much larger than the 90/10 holdout of 1,193 samples.",
        ],
        [
            "Deployment consistency",
            "The saved deployment_v2 XGBoost, preprocessing, SHAP, and late-fusion artifacts are aligned to the 80/20 workflow.",
        ],
        [
            "Model improvement",
            "The final late-fusion model improves over individual modalities with ROC-AUC 0.940, F1 0.696, MCC 0.660, and accuracy 0.934.",
        ],
        [
            "Research defensibility",
            "80/20 is not claimed to win every baseline metric; it is selected as the best practical balance for optimized final modeling.",
        ],
    ]
    add_table(doc, ["Reason", "Explanation"], decision_rows, [1.55, 4.95], font_size=9)

    deployment_rows = []
    for _, row in summaries["xgb_display"].iterrows():
        deployment_rows.append(
            [
                row["Dataset"],
                "Optimized XGBoost",
                fmt(row["Accuracy"]),
                fmt(row["Precision"]),
                fmt(row["Recall"]),
                fmt(row["F1"]),
                fmt(row["ROC_AUC"]),
                fmt(row["MCC"]),
            ]
        )
    fusion = summaries["fusion_display"].iloc[0]
    deployment_rows.append(
        [
            "All modalities",
            "Late Fusion",
            fmt(fusion["Accuracy"]),
            fmt(fusion["Precision"]),
            fmt(fusion["Recall"]),
            fmt(fusion["F1"]),
            fmt(fusion["ROC_AUC"]),
            fmt(fusion["MCC"]),
        ]
    )
    add_table(
        doc,
        ["Input", "Model", "Acc.", "Prec.", "Recall", "F1", "ROC-AUC", "MCC"],
        deployment_rows,
        [1.1, 1.45, 0.55, 0.55, 0.58, 0.52, 0.68, 0.55],
        font_size=8.4,
    )
    add_figure(doc, deploy_chart, "Figure 2. Final deployment comparison for optimized XGBoost and late fusion.")

    doc.add_heading("8. Questions Your Guide May Ask", level=1)
    qa_rows = [
        [
            "Why test multiple splits?",
            "To check whether performance is stable when the model receives different amounts of training data and different holdout sizes.",
        ],
        [
            "Which split performed best?",
            "For baseline experiments, Laboratory SVM at 50/50 had the highest ROC-AUC. For final deployment, 80/20 was selected for practical optimized training and reliable holdout evaluation.",
        ],
        [
            "Did all models behave similarly?",
            "No. Laboratory models were much stronger than Clinical and Lifestyle-only models, showing that biomarkers carry the strongest diabetes signal.",
        ],
        [
            "Is the improvement statistically meaningful?",
            "The saved artifacts support descriptive comparison. Formal claims should add confidence intervals, repeated random seeds, bootstrap testing, McNemar tests, or DeLong tests.",
        ],
        [
            "Why use late fusion?",
            "Late fusion combines complementary Clinical, Laboratory, and Lifestyle probability signals and achieved the strongest final deployment ROC-AUC and MCC.",
        ],
    ]
    add_table(doc, ["Question", "Answer"], qa_rows, [1.75, 4.75], font_size=8.8)

    doc.add_heading("9. Deployment Readiness Notes", level=1)
    add_para(
        doc,
        (
            "The current Streamlit application is realistic for a project demo, guide review, and research prototype. "
            "It should not be described as clinically deployable without external validation, privacy/security review, "
            "monitoring, clinician workflow validation, and applicable regulatory assessment."
        ),
    )
    for item in [
        "The app now presents results as clinical screening support rather than a diagnosis.",
        "A laboratory guardrail elevates the displayed risk label when HbA1c or fasting glucose falls in prediabetes or diabetes ranges.",
        "For clinical use, validate on external patient cohorts and evaluate subgroup performance and calibration.",
        "For publication, report confidence intervals and formal statistical comparisons for the selected metrics.",
    ]:
        add_bullet(doc, item)

    doc.add_heading("10. Source Files and References", level=1)
    sources = [
        "results/baseline_v2/tables/baseline_results_all.csv",
        "results/baseline_v2/tables/split_comparison.csv",
        "results/deployment_v2/xgboost/xgboost_results.csv",
        "results/deployment_v2/late_fusion/late_fusion_results.csv",
        "American Diabetes Association diagnosis guidance: https://diabetes.org/about-diabetes/diagnosis",
        "FDA Clinical Decision Support Software guidance: https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software",
    ]
    for source in sources:
        add_bullet(doc, source)

    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    output = build_document()
    print(output)
