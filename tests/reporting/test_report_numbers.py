"""Kiểm khớp số liệu đã in trong README.md và reports/report.md với CSV nguồn trong reports/results/."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

README_MODELS: dict[str, str] = {
    "LightGBM (chọn theo CV)": "LightGBM (mặc định)",
    "Gradient Boosting (Hist, tuned)": "Gradient Boosting (Hist) (tuned)",
    "Random Forest (tuned)": "Random Forest (tuned)",
    "MLP PyTorch — mở rộng học sâu": "MLP PyTorch (best)",
    "MLP sklearn — mở rộng học sâu": "MLP sklearn (best)",
    "Logistic Regression (tuned)": "Logistic Regression (tuned)",
    "Mốc Dummy (đoán theo tỷ lệ lớp)": "Baseline (Dummy)",
}

TABLE14_SPLITS: frozenset[str] = frozenset(
    {
        "thời gian sử dụng (tháng)",
        "hạng tín dụng (crclscod[0])",
        "tuổi thiết bị (ngày)",
    }
)


def _parse_markdown_table(text: str, marker: str) -> tuple[list[str], list[list[str]]]:
    """Lấy bảng Markdown đầu tiên sau dòng chứa `marker`: trả về (header, data_rows)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if marker in line)
    table_lines: list[str] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines.append(stripped)
        elif table_lines:
            break
    assert len(table_lines) >= 3, f"Không tìm thấy bảng Markdown sau {marker!r}"
    sep_cells = [c.strip() for c in table_lines[1].strip("|").split("|")]
    assert all(cell and set(cell) <= {"-", ":"} for cell in sep_cells)
    header = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    rows = [
        [cell.strip().replace("**", "") for cell in row.strip("|").split("|")]
        for row in table_lines[2:]
    ]
    assert all(len(row) == len(header) for row in rows)
    return header, rows


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _assert_rounded_equal(
    printed: str,
    csv_value: str,
    *,
    row: str,
    col: str,
    decimal_comma: bool = False,
) -> None:
    if decimal_comma:
        assert "." not in printed, (
            f"hàng {row!r}, cột {col!r}: kỳ vọng dấu phẩy thập phân, in={printed!r}, CSV={csv_value!r}"
        )
    norm = printed.replace(",", ".") if decimal_comma else printed
    decimals = len(norm.split(".", 1)[1]) if "." in norm else 0
    quantum = Decimal(1).scaleb(-decimals)
    expected = Decimal(csv_value).quantize(quantum, rounding=ROUND_HALF_UP)
    actual = Decimal(norm)
    assert actual == expected and str(expected) == norm, (
        f"hàng {row!r}, cột {col!r}: in={printed!r}, CSV={csv_value!r} (làm tròn={expected})"
    )


def test_readme_results_table_matches_final_test_csv():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    header, rows = _parse_markdown_table(text, "## 6. Kết quả chính")
    assert header == [
        "Mô hình",
        "ROC-AUC",
        "PR-AUC",
        "Accuracy (0.5)",
        "F1 (0.5)",
        "Ngưỡng OOF",
        "Accuracy / Recall ở ngưỡng đó",
    ]
    csv_rows = _read_csv_rows(ROOT / "reports" / "results" / "final_test_results.csv")
    by_key = {(r["model"], r["threshold_rule"]): r for r in csv_rows}

    assert len(rows) == len(README_MODELS) == 7
    assert {r[0] for r in rows} == set(README_MODELS)
    assert {r["model"] for r in csv_rows} == set(README_MODELS.values())

    for r in rows:
        label = r[0]
        model = README_MODELS[label]
        default_row = by_key[(model, "default")]
        oof_row = by_key[(model, "oof_balanced")]

        for idx, col_label, csv_col in (
            (1, "ROC-AUC", "roc_auc"),
            (2, "PR-AUC", "pr_auc"),
            (3, "Accuracy (0.5)", "accuracy"),
            (4, "F1 (0.5)", "f1"),
        ):
            _assert_rounded_equal(r[idx], default_row[csv_col], row=label, col=col_label)

        if model == "Baseline (Dummy)":
            assert r[5] == "—" and r[6] == "—"
        else:
            _assert_rounded_equal(r[5], oof_row["threshold"], row=label, col="Ngưỡng OOF")
            acc_oof, rec_oof = (part.strip() for part in r[6].split("/"))
            _assert_rounded_equal(acc_oof, oof_row["accuracy"], row=label, col="Accuracy (OOF)")
            _assert_rounded_equal(rec_oof, oof_row["recall"], row=label, col="Recall (OOF)")


def test_report_table14_matches_exp8_subgroups_csv():
    text = (ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    sec_pos = text.index("### 7.4 ")
    header, rows = _parse_markdown_table(text[sec_pos:], "<b>Bảng 14.</b>")
    assert header == [
        "Cách chia",
        "Nhóm",
        "n",
        "Churn rate",
        "Accuracy",
        "Precision",
        "Recall",
        "ROC-AUC",
    ]
    csv_rows = _read_csv_rows(ROOT / "reports" / "results" / "exp8_subgroups.csv")
    by_key = {(r["cách chia"], r["nhóm"]): r for r in csv_rows}
    expected_keys = {k for k in by_key if k[0] in TABLE14_SPLITS}

    assert len(rows) == len(expected_keys) == 15
    assert {(r[0], r[1]) for r in rows} == expected_keys

    for r in rows:
        key = (r[0], r[1])
        csv_row = by_key[key]
        row_label = f"{r[0]} / {r[1]}"
        for idx, col_label, csv_col in (
            (2, "n", "n"),
            (3, "Churn rate", "churn rate"),
            (4, "Accuracy", "accuracy"),
            (5, "Precision", "precision"),
            (6, "Recall", "recall"),
            (7, "ROC-AUC", "roc_auc"),
        ):
            _assert_rounded_equal(
                r[idx],
                csv_row[csv_col],
                row=row_label,
                col=col_label,
                decimal_comma=True,
            )
