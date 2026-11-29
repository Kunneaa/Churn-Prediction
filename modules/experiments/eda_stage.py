"""Giai đoạn EDA: sinh bộ 8 biểu đồ khám phá dữ liệu (01–08) khớp notebook."""

import matplotlib.pyplot as plt
import pandas as pd

from modules.datasets import TARGET
from modules.preprocessing import clean
from modules.reporting import (
    category_churn,
    plot_boxplots,
    plot_category_volume,
    plot_churn_rate_by_category,
    plot_correlation,
    plot_missing,
    plot_numeric_distributions,
    plot_target,
)

EDA_KEY_NUMERIC: tuple[str, ...] = (
    "rev_Mean",
    "mou_Mean",
    "totmrc_Mean",
    "ovrmou_Mean",
    "change_mou",
    "drop_blk_Mean",
    "custcare_Mean",
    "months",
    "eqpdays",
    "hnd_price",
    "avgrev",
    "totcalls",
)

EDA_BOXPLOT_COLUMNS: tuple[str, ...] = (
    "rev_Mean",
    "mou_Mean",
    "ovrmou_Mean",
    "eqpdays",
    "months",
)

EDA_CATEGORY_COLUMNS: tuple[str, ...] = (
    "area",
    "prizm_social_one",
    "marital",
    "new_cell",
    "dualband",
    "hnd_webcap",
    "refurb_new",
    "asl_flag",
    "creditcd",
)


def _present(df: pd.DataFrame, cols: tuple[str, ...]) -> list[str]:
    return [c for c in cols if c in df.columns]


def eda_figures(raw: pd.DataFrame) -> None:
    """Sinh 8 hình EDA (01–08) khớp notebook và đóng từng figure sau khi lưu."""
    cleaned = clean(raw, treat_hidden_missing=True)
    plt.close(plot_target(raw[TARGET], save="01_target_distribution"))
    plt.close(
        plot_missing(raw, "Giá trị thiếu tường minh (NaN) trong dữ liệu thô", save="02_missing_raw")
    )
    plt.close(
        plot_missing(
            cleaned,
            "Giá trị thiếu sau khi chuyển 'thiếu ẩn' thành NaN",
            save="03_missing_after_clean",
        )
    )
    plt.close(
        plot_numeric_distributions(
            raw, _present(raw, EDA_KEY_NUMERIC), save="04_numeric_distributions"
        )
    )
    plt.close(plot_boxplots(raw, _present(raw, EDA_BOXPLOT_COLUMNS), save="05_boxplots"))
    plt.close(
        plot_churn_rate_by_category(
            raw, _present(raw, EDA_CATEGORY_COLUMNS), save="06_churn_by_category"
        )
    )
    plt.close(
        plot_category_volume(
            category_churn(raw, "crclscod").head(25),
            "25 mã crclscod phổ biến nhất: số khách hàng (cột) và churn rate (đường)",
            save="07_crclscod",
        )
    )
    plt.close(plot_correlation(cleaned, top_k=25, save="08_correlation"))
