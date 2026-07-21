import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import logging

logger = logging.getLogger("CellObjectDetect.ExcelExporter")

NOT_CALCULATED = "Not Calculated, cells override"

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
DATA_FONT = Font(name="Segoe UI", size=10, color="0F172A")
OVERRIDE_FONT = Font(name="Segoe UI", size=10, italic=True, color="B91C1C")
OVERRIDE_FILL = PatternFill(start_color="FEF2F2", end_color="FEF2F2", fill_type="solid")
MATCH_FILL = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid")
MATCH_FONT = Font(name="Segoe UI", size=10, bold=True, color="065F46")
LOST_FILL = PatternFill(start_color="FFFBEB", end_color="FFFBEB", fill_type="solid")
LOST_FONT = Font(name="Segoe UI", size=10, italic=True, color="92400E")
SELECTED_FILL = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
SELECTED_FONT = Font(name="Segoe UI", size=10, bold=True, color="854D0E")

THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0")
)


def export_metrics_to_excel(
    metrics_data: List[Dict[str, Any]],
    output_filepath: Union[str, Path],
    image_name: str = "Sample_Image",
    model_name: str = "Cellpose",
    pair_name: Optional[str] = None,
    day1_metrics: Optional[List[Dict]] = None,
    day6_metrics: Optional[List[Dict]] = None,
    match_results: Optional[List[Dict]] = None,
    selected_cell_id: Optional[int] = None
) -> str:
    filepath = Path(output_filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = _clean_df(pd.DataFrame(metrics_data))
    total_cells = len(metrics_data)
    overlapping_count = sum(1 for d in metrics_data if d.get("Overlap Status") == "Overlapping / Stacked Cells")
    single_count = total_cells - overlapping_count

    summary_rows = [
        {"Metric": "Analysis Date", "Value": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")},
        {"Metric": "Experiment Pair", "Value": pair_name or image_name},
        {"Metric": "Image Name", "Value": image_name},
        {"Metric": "Segmentation Model", "Value": model_name},
        {"Metric": "Total Detected Objects", "Value": total_cells},
        {"Metric": "Single Cells", "Value": single_count},
        {"Metric": "Overlapping / Combined Cells", "Value": overlapping_count},
        {"Metric": "Overlap Rule", "Value": NOT_CALCULATED},
    ]
    df_summary = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary_Report", index=False)
        df.to_excel(writer, sheet_name="Cell_Metrics", index=False)

        if match_results:
            df_match = pd.DataFrame(match_results)
            cols_map = {}
            for c in df_match.columns:
                if c == "day1_cell":
                    cols_map[c] = "T0 (Day1) Cell_ID"
                elif c == "day6_cell":
                    cols_map[c] = "T1 (Day6) Cell_ID"
                elif c == "distance_px":
                    cols_map[c] = "Center_Distance_px"
                elif c == "iou":
                    cols_map[c] = "Intersection_Union_IoU"
                elif c == "size_ratio":
                    cols_map[c] = "Size_Ratio"
                elif c == "score":
                    cols_map[c] = "Match_Score"
                else:
                    cols_map[c] = c
            df_match = df_match.rename(columns=cols_map)
            df_match["Matching_Status"] = df_match.apply(
                lambda r: "Matched" if pd.notna(r.get("T0 (Day1) Cell_ID")) and pd.notna(r.get("T1 (Day6) Cell_ID"))
                else ("Lost in T1" if pd.notna(r.get("T0 (Day1) Cell_ID")) else "Not in T0"),
                axis=1
            )
            df_match.to_excel(writer, sheet_name="Cell_Matching", index=False)

        if day1_metrics is not None:
            _clean_df(pd.DataFrame(day1_metrics)).to_excel(writer, sheet_name="T0_Day1_Detailed", index=False)
        if day6_metrics is not None:
            _clean_df(pd.DataFrame(day6_metrics)).to_excel(writer, sheet_name="T1_Day6_Detailed", index=False)

        # Comparison sheet if both day1 and day6 exist
        if day1_metrics is not None and day6_metrics is not None and match_results is not None:
            comp_rows = []
            for m in match_results:
                d1_id = m.get("day1_cell")
                d6_id = m.get("day6_cell")
                d1 = next((x for x in day1_metrics if x.get("Cell ID") == d1_id), None) if d1_id else None
                d6 = next((x for x in day6_metrics if x.get("Cell ID") == d6_id), None) if d6_id else None
                row = {
                    "T0_Cell_ID": d1_id if d1_id else "—",
                    "T1_Cell_ID": d6_id if d6_id else "—",
                    "Status": "Matched" if d1_id and d6_id else ("Lost in T1" if d1_id else "New in T0"),
                    "Distance_px": m.get("distance_px", "—"),
                    "IoU": m.get("iou", "—"),
                    "Score": m.get("score", "—"),
                }
                if d1:
                    row["T0_Area"] = d1.get("Area (sq px)", "—")
                    row["T0_Perimeter"] = d1.get("Perimeter (px)", "—")
                    row["T0_Circularity"] = d1.get("Circularity", "—")
                    row["T0_Mean_Intensity"] = d1.get("Mean Intensity", "—")
                if d6:
                    row["T1_Area"] = d6.get("Area (sq px)", "—")
                    row["T1_Perimeter"] = d6.get("Perimeter (px)", "—")
                    row["T1_Circularity"] = d6.get("Circularity", "—")
                    row["T1_Mean_Intensity"] = d6.get("Mean Intensity", "—")
                if d1 and d6:
                    try:
                        a1 = float(d1.get("Area (sq px)", 0))
                        a6 = float(d6.get("Area (sq px)", 0))
                        row["Area_Change_Percentage"] = f"{((a6 - a1) / a1 * 100):+.1f}%" if a1 > 0 else "—"
                    except (ValueError, TypeError):
                        row["Area_Change_Percentage"] = "—"
                    try:
                        m1 = float(d1.get("Mean Intensity", 0))
                        m6 = float(d6.get("Mean Intensity", 0))
                        row["Intensity_Change_Percentage"] = f"{((m6 - m1) / m1 * 100):+.1f}%" if m1 > 0 else "—"
                    except (ValueError, TypeError):
                        row["Intensity_Change_Percentage"] = "—"
                comp_rows.append(row)
            pd.DataFrame(comp_rows).to_excel(writer, sheet_name="T0_vs_T1_Comparison", index=False)

    _style_excel_workbook(filepath, selected_cell_id)
    logger.info(f"Excel report created: {filepath}")
    return str(filepath.resolve())


def _clean_df(df):
    if "is_overlapping" in df.columns:
        df = df.drop(columns=["is_overlapping"])
    if "xai_details" in df.columns:
        df = df.drop(columns=["xai_details"])
    return df


def _style_excel_workbook(filepath: Path, selected_cell_id: Optional[int] = None):
    wb = openpyxl.load_workbook(filepath)

    for sheet in wb.worksheets:
        sheet.views.sheetView[0].showGridLines = False
        sheet.sheet_properties.tabColor = "1E293B"

        for col in range(1, sheet.max_column + 1):
            cell = sheet.cell(row=1, column=col)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        is_match = sheet.title == "Cell_Matching"
        is_compare = sheet.title == "T0_vs_T1_Comparison"
        cell_id_col = None
        for col in range(1, sheet.max_column + 1):
            h = str(sheet.cell(row=1, column=col).value or "")
            if "Cell_ID" in h or "Cell ID" in h:
                cell_id_col = col
                break

        for row in range(2, sheet.max_row + 1):
            for col in range(1, sheet.max_column + 1):
                cell = sheet.cell(row=row, column=col)
                cell.border = THIN_BORDER
                cell.alignment = Alignment(horizontal="center", vertical="center")

                val = str(cell.value or "")
                if val == NOT_CALCULATED:
                    cell.font = OVERRIDE_FONT
                    cell.fill = OVERRIDE_FILL
                elif is_match or is_compare:
                    header = str(sheet.cell(row=1, column=col).value or "")
                    if "Status" in header:
                        if "Matched" in val:
                            cell.font = MATCH_FONT
                            cell.fill = MATCH_FILL
                        elif "Lost" in val or "Not in" in val or "New in" in val:
                            cell.font = LOST_FONT
                            cell.fill = LOST_FILL
                    else:
                        cell.font = DATA_FONT
                else:
                    cell.font = DATA_FONT

            # Highlight selected cell
            if selected_cell_id is not None and cell_id_col:
                try:
                    if int(sheet.cell(row=row, column=cell_id_col).value or 0) == selected_cell_id:
                        for col in range(1, sheet.max_column + 1):
                            c2 = sheet.cell(row=row, column=col)
                            c2.fill = SELECTED_FILL
                            c2.font = SELECTED_FONT
                except (ValueError, TypeError):
                    pass

        for col in sheet.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            sheet.column_dimensions[col_letter].width = max(max_len + 4, 14)

        sheet.auto_filter.ref = sheet.dimensions

    wb.save(filepath)
