"""PetFinder.my Cat Adoption Speed Classifier — Streamlit Application.

Programming for Data Science Term Project.
Walks through a complete, leakage-free classification workflow:
1. Overview
2. Visualizations
3. Pre-processing (including Scale Check & Leakage Prevention)
4. Feature Importance
5. Model (Random Forest inside a scikit-learn Pipeline)
6. Make a Prediction
"""

from pathlib import Path
from typing import Dict, List

import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Use non-interactive backend safely for headless/cloud environments
matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cat Adoption Speed Classifier",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Targeted editorial spacing & zero-height scroll-iframe collapse
st.markdown(
    """
<style>
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 5.5rem;
    padding-right: 2.5rem;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {
    justify-content: flex-start;
    text-align: left;
}
div[data-testid="stElementContainer"]:has(iframe[height="0"]) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    line-height: 0 !important;
}
</style>
<div id="app-top-anchor"></div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants & HearthCode Ember Light Styling
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/petfinder_cats.csv")
SOURCE_URL = "https://www.kaggle.com/c/petfinder-adoption-prediction"

NUMERIC_COLS: List[str] = ["Age", "Fee", "PhotoAmt", "VideoAmt", "Quantity"]
CATEGORICAL_COLS: List[str] = [
    "Breed1",
    "Color1",
    "Gender",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
]
FEATURE_COLS: List[str] = NUMERIC_COLS + CATEGORICAL_COLS
TARGET_COL = "AdoptedWithin30Days"

STEPS: List[str] = [
    "Overview",
    "Visualizations",
    "Pre-processing",
    "Feature Importance",
    "Model",
    "Make a Prediction",
]
STEP_HINTS: Dict[str, str] = {
    "Overview": "Context, schema & class balance",
    "Visualizations": "Distributions, scatter & class gaps",
    "Pre-processing": "Audit, correlations, encoding & scale check",
    "Feature Importance": "Training-only ranking & Top-8 check",
    "Model": "Leakage-free Random Forest evaluation",
    "Make a Prediction": "Live cat listing adoption forecast",
}

# HearthCode Ember Light palette (extracted from hearth-theme ember-light.json
# and NotefunColors.emberLight) matching .streamlit/config.toml
HEARTH_PAPER = "#FAF5EF"    # Warm alabaster paper (app backgroundColor)
HEARTH_SURFACE = "#F5ECE0"  # Elevated warm parchment plot face
HEARTH_BORDER = "#D0C4B3"   # Subtle parchment border & gridlines
HEARTH_INK = "#30261B"      # Primary espresso ink
HEARTH_MUTED = "#5A5045"    # Secondary muted brown-gray ink
HEARTH_EMBER = "#A85120"    # Primary burnt ember accent (statusBar.background)
HEARTH_OCHRE = "#BA7239"    # Warm amber/ochre accent (editorWarning.foreground)
HEARTH_SLATE = "#4C7688"    # Deep slate teal (button.background / accentPrimary)
HEARTH_SAGE = "#6A7D58"     # Moss sage green (gitDecoration.addedResourceForeground)

CLASS_FAST = "Fast (<=30 Days)"
CLASS_SLOW = "Slow / Not Adopted (>30 Days)"
CLASS_ORDER = [CLASS_FAST, CLASS_SLOW]
CLASS_SHORT_LABELS = {
    CLASS_FAST: "Fast\n(<=30 Days)",
    CLASS_SLOW: "Slow / Not Adopted\n(>30 Days)",
}
CLASS_PALETTE = {
    CLASS_FAST: HEARTH_SLATE,  # #4C7688 — HearthCode Ember Light slate teal
    CLASS_SLOW: HEARTH_EMBER,  # #A85120 — HearthCode Ember Light burnt ember
}

HEARTH_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "hearth_ember_diverging", [HEARTH_SLATE, HEARTH_PAPER, HEARTH_EMBER]
)
HEARTH_SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "hearth_ember_seq", [HEARTH_SURFACE, "#E6C7A8", HEARTH_OCHRE, HEARTH_EMBER]
)

NUMERIC_UNITS: Dict[str, str] = {
    "Age": "Age (months)",
    "Fee": "Adoption Fee (MYR)",
    "PhotoAmt": "Number of Listing Photos",
    "VideoAmt": "Number of Listing Videos",
    "Quantity": "Number of Cats in Listing",
}

sns.set_theme(
    style="whitegrid",
    context="notebook",
    rc={
        "figure.facecolor": HEARTH_PAPER,
        "axes.facecolor": HEARTH_SURFACE,
        "axes.edgecolor": HEARTH_BORDER,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": HEARTH_INK,
        "axes.titlecolor": HEARTH_INK,
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "text.color": HEARTH_INK,
        "xtick.color": HEARTH_MUTED,
        "ytick.color": HEARTH_MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "grid.color": HEARTH_BORDER,
        "grid.alpha": 0.55,
        "legend.facecolor": HEARTH_PAPER,
        "legend.edgecolor": HEARTH_BORDER,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9.5,
    },
)


# ---------------------------------------------------------------------------
# Cached Data Loading & Leakage-Free Model Training
# Caching pattern (@st.cache_data / @st.cache_resource) follows official
# Streamlit documentation (https://docs.streamlit.io/).
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path_str: str) -> pd.DataFrame:
    """Load the cleaned PetFinder.my cat dataset from a relative path."""
    return pd.read_csv(Path(path_str))


def _build_rf_pipeline(selected_features: List[str]) -> Pipeline:
    """Construct a leakage-free scikit-learn Pipeline for Random Forest.

    Pipeline + ColumnTransformer pattern adapted from official scikit-learn
    documentation (https://scikit-learn.org/stable/modules/compose.html) and
    course guidelines to guarantee all transformers fit strictly on X_train.
    """
    sel_num = [c for c in selected_features if c in NUMERIC_COLS]
    sel_cat = [c for c in selected_features if c in CATEGORICAL_COLS]

    transformers = []
    if sel_num:
        transformers.append(
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                sel_num,
            )
        )
    if sel_cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                sel_cat,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )


def _map_encoded_to_original(encoded_name: str) -> str:
    """Map a ColumnTransformer output feature name back to its original column."""
    if encoded_name.startswith("num__"):
        return encoded_name[len("num__") :]
    if encoded_name.startswith("cat__"):
        remainder = encoded_name[len("cat__") :]
        for col in CATEGORICAL_COLS:
            if remainder.startswith(f"{col}_"):
                return col
    return encoded_name


@st.cache_resource
def train_and_evaluate(path_str: str) -> Dict[str, object]:
    """Split data 80/20 stratified, fit Pipeline strictly on train, evaluate on test."""
    data = load_data(path_str)
    X = data[FEATURE_COLS]
    y = data[TARGET_COL]

    # Step 1: Stratified 80/20 split BEFORE any fitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Step 2: Fit full 14-feature Random Forest Pipeline ONLY on training data
    full_pipeline = _build_rf_pipeline(FEATURE_COLS)
    full_pipeline.fit(X_train, y_train)

    # Evaluate on untouched test set
    y_pred = full_pipeline.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_error = 1.0 - test_accuracy
    majority_baseline = float(y.value_counts(normalize=True).max())

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    cm_df = pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER)

    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).T

    # Step 3: Extract aligned Before & After training sample rows (Step 3 preview)
    preprocessor = full_pipeline.named_steps["preprocessor"]
    X_train_encoded = preprocessor.transform(X_train)
    encoded_feature_names = list(preprocessor.get_feature_names_out())
    raw_train_preview_df = X_train.head(5).reset_index(drop=True)
    encoded_preview_df = pd.DataFrame(
        X_train_encoded[:5], columns=encoded_feature_names
    )

    # Step 4: Training-set feature importances (zero leakage)
    raw_importances = full_pipeline.named_steps["classifier"].feature_importances_
    encoded_fi_df = (
        pd.DataFrame(
            {
                "Encoded Feature": encoded_feature_names,
                "Original Feature": [
                    _map_encoded_to_original(n) for n in encoded_feature_names
                ],
                "Importance": raw_importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    agg_fi_df = (
        encoded_fi_df.groupby("Original Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    agg_fi_df["Rank"] = np.arange(1, len(agg_fi_df) + 1)
    agg_fi_df["Share (%)"] = (agg_fi_df["Importance"] * 100).round(2)
    agg_fi_df["Type"] = agg_fi_df["Original Feature"].apply(
        lambda c: "Numeric" if c in NUMERIC_COLS else "Categorical"
    )
    agg_fi_df = agg_fi_df[["Rank", "Original Feature", "Type", "Importance", "Share (%)"]]

    # Step 5: Honest Top-8 leakage-free feature selection comparison (selected on train only)
    top8_features = agg_fi_df["Original Feature"].head(8).tolist()
    top8_pipeline = _build_rf_pipeline(top8_features)
    top8_pipeline.fit(X_train[top8_features], y_train)
    top8_pred = top8_pipeline.predict(X_test[top8_features])
    top8_accuracy = float(accuracy_score(y_test, top8_pred))
    top8_error = 1.0 - top8_accuracy

    return {
        "pipeline": full_pipeline,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "accuracy": test_accuracy,
        "error_rate": test_error,
        "baseline": majority_baseline,
        "baseline_lift_pp": (test_accuracy - majority_baseline) * 100.0,
        "cm_df": cm_df,
        "report_df": report_df,
        "encoded_shape": X_train_encoded.shape,
        "raw_train_preview_df": raw_train_preview_df,
        "encoded_preview_df": encoded_preview_df,
        "encoded_fi_df": encoded_fi_df,
        "agg_fi_df": agg_fi_df,
        "top8_features": top8_features,
        "top8_accuracy": top8_accuracy,
        "top8_error": top8_error,
    }


# ---------------------------------------------------------------------------
# Navigation & Bulletproof Scroll-to-Top Helpers
# ---------------------------------------------------------------------------
def _set_step(step_idx: int) -> None:
    """Switch active workflow step by index and queue scroll-to-top on rerun."""
    clamped = max(0, min(step_idx, len(STEPS) - 1))
    st.session_state["active_step_idx"] = clamped
    st.session_state["scroll_nonce"] = st.session_state.get("scroll_nonce", 0) + 1
    st.session_state["pending_scroll_top"] = True


def _run_pending_scroll_to_top() -> None:
    """Force Streamlit's viewport to (0, 0) once after any step transition."""
    if not st.session_state.get("pending_scroll_top", False):
        return
    nonce = st.session_state.get("scroll_nonce", 0)
    st.session_state["pending_scroll_top"] = False
    components.html(
        f"""
        <!-- nonce:{nonce} -->
        <script>
        (function() {{
            function scrollToTop() {{
                try {{
                    const win = window.parent;
                    const doc = win.document;
                    const anchor = doc.getElementById("app-top-anchor");
                    if (anchor && typeof anchor.scrollIntoView === "function") {{
                        anchor.scrollIntoView({{ block: "start", behavior: "instant" }});
                    }}
                    win.scrollTo({{ top: 0, left: 0, behavior: "instant" }});
                    if (doc.documentElement) doc.documentElement.scrollTop = 0;
                    if (doc.body) doc.body.scrollTop = 0;
                    const selectors = [
                        '[data-testid="stMain"]',
                        '[data-testid="stAppViewContainer"]',
                        'section.main',
                        '.main'
                    ];
                    selectors.forEach(function(sel) {{
                        const el = doc.querySelector(sel);
                        if (el) {{
                            el.scrollTop = 0;
                            if (typeof el.scrollTo === "function") {{
                                el.scrollTo({{ top: 0, left: 0, behavior: "instant" }});
                            }}
                        }}
                    }});
                }} catch (e) {{}}
            }}
            window.requestAnimationFrame(scrollToTop);
            setTimeout(scrollToTop, 0);
            setTimeout(scrollToTop, 120);
            setTimeout(scrollToTop, 280);
        }})();
        </script>
        """,
        height=0,
    )


def _render_step_footer(step_idx: int) -> None:
    """Render a clean bottom-of-section Previous / Next navigation bar."""
    st.divider()
    with st.container(border=True):
        nav_prev, nav_mid, nav_next = st.columns(
            [1.25, 1.5, 1.25], vertical_alignment="center"
        )
        with nav_prev:
            if step_idx > 0:
                prev_step = STEPS[step_idx - 1]
                st.button(
                    f"← Previous: {prev_step}",
                    key=f"footer_prev_{step_idx}",
                    type="secondary",
                    width="stretch",
                    on_click=_set_step,
                    args=(step_idx - 1,),
                )
            else:
                st.caption("Start of workflow")

        with nav_mid:
            if step_idx < len(STEPS) - 1:
                next_step = STEPS[step_idx + 1]
                st.markdown(
                    f"<div style='text-align:center; font-size:0.9rem; color:{HEARTH_MUTED};'>"
                    f"<strong>Step {step_idx + 1} of {len(STEPS)}</strong> · "
                    f"Next: {next_step} ({STEP_HINTS[next_step]})</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='text-align:center; font-size:0.9rem; color:{HEARTH_MUTED};'>"
                    f"<strong>Step {len(STEPS)} of {len(STEPS)}</strong> · "
                    f"End of workflow — test presets above or revisit any step</div>",
                    unsafe_allow_html=True,
                )

        with nav_next:
            if step_idx < len(STEPS) - 1:
                next_step = STEPS[step_idx + 1]
                st.button(
                    f"Next: {next_step} →",
                    key=f"footer_next_{step_idx}",
                    type="primary",
                    width="stretch",
                    on_click=_set_step,
                    args=(step_idx + 1,),
                )
            else:
                st.button(
                    "Back to Overview ↺",
                    key=f"footer_reset_{step_idx}",
                    type="secondary",
                    width="stretch",
                    on_click=_set_step,
                    args=(0,),
                )


# ---------------------------------------------------------------------------
# Step 2 Dynamic Interpretations & Isolated @st.fragment Sections
# ---------------------------------------------------------------------------
def _scatter_explanation(
    data: pd.DataFrame, x_col: str, y_col: str, clip_outliers: bool
) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the scatter plot."""
    corr_val = data[x_col].corr(data[y_col])
    x_max, y_max = data[x_col].max(), data[y_col].max()
    x_p99, y_p99 = data[x_col].quantile(0.99), data[y_col].quantile(0.99)

    fast_df = data[data[TARGET_COL] == CLASS_FAST]
    slow_df = data[data[TARGET_COL] == CLASS_SLOW]

    clip_note = (
        f" Zoomed to the 99th percentile ({x_col} <= {x_p99:.0f}, "
        f"{y_col} <= {y_p99:.0f}); full extremes reach {x_col} = {x_max:.0f} and {y_col} = {y_max:.0f}."
        if clip_outliers
        else f" Full range plotted up to {x_col} = {x_max:.0f} and {y_col} = {y_max:.0f}."
    )

    if {x_col, y_col} == {"Age", "PhotoAmt"}:
        return (
            f"Compares **{NUMERIC_UNITS[x_col]}** against **{NUMERIC_UNITS[y_col]}** by outcome (`r = {corr_val:.2f}`). "
            f"Fast adoptions cluster among younger kittens (median Age = {fast_df['Age'].median():.0f} mo, "
            f"mean PhotoAmt = {fast_df['PhotoAmt'].mean():.2f}), while older and low-photo cats drift slower "
            f"(Slow mean Age = {slow_df['Age'].mean():.2f} mo).{clip_note} "
            f"Heavy overlap between classes motivates a non-linear ensemble combining all 14 predictors."
        )

    return (
        f"Compares **{NUMERIC_UNITS[x_col]}** versus **{NUMERIC_UNITS[y_col]}** by outcome (`r = {corr_val:.2f}`). "
        f"Fast listings average {x_col} = {fast_df[x_col].mean():.2f} and {y_col} = {fast_df[y_col].mean():.2f}, "
        f"vs. {x_col} = {slow_df[x_col].mean():.2f} and {y_col} = {slow_df[y_col].mean():.2f} for slow/unadopted cats.{clip_note} "
        f"Overlapping class clouds confirm that numeric pairs alone cannot linearly separate adoption speed."
    )


def _hist_explanation(data: pd.DataFrame, col: str, clip_outliers: bool) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the histogram."""
    s = data[col]
    mean_v, med_v, max_v, skew_v = s.mean(), s.median(), s.max(), s.skew()
    p99 = s.quantile(0.99)
    clip_note = (
        f" (zoomed <= {p99:.0f}; true max = {max_v:.0f})"
        if clip_outliers
        else f" (full range up to {max_v:.0f})"
    )

    if col == "Age":
        pct_kitten = (s <= 6).mean() * 100
        return (
            f"Distribution of **Cat Age in months**{clip_note} is strongly right-skewed (`skew = {skew_v:.2f}`). "
            f"Median age is **{med_v:.0f} months** with **{pct_kitten:.1f}%** kittens (0–6 mo), while adult and senior "
            f"cats pull the mean to **{mean_v:.2f} months**. Tree-based splits handle this skew naturally without "
            f"distance distortion from extreme ages."
        )
    if col == "Fee":
        pct_free = (s == 0).mean() * 100
        return (
            f"Distribution of **Adoption Fee (MYR)**{clip_note} is zero-inflated (`skew = {skew_v:.2f}`): "
            f"**{pct_free:.1f}%** of listings are free (`Fee = 0`, median = {med_v:.0f}), while paid listings lift "
            f"the mean to **{mean_v:.2f}**. `Fee` acts mainly as a free-vs-paid tier signal."
        )
    if col == "PhotoAmt":
        pct_zero = (s == 0).mean() * 100
        return (
            f"Distribution of **Listing Photos**{clip_note} centers around 1–5 photos (median = **{med_v:.0f}**, "
            f"mean = **{mean_v:.2f}**, `skew = {skew_v:.2f}`), while **{pct_zero:.1f}%** lack photos entirely. "
            f"Photo completeness strongly affects adopter engagement online."
        )
    return (
        f"Distribution of **{NUMERIC_UNITS[col]}**{clip_note} is right-skewed (`skew = {skew_v:.2f}`) "
        f"with median **{med_v:.0f}**, mean **{mean_v:.2f}**, and max **{max_v:.0f}**. "
        f"Skewed count tails favor tree-based models over scale-sensitive distance classifiers."
    )


def _boxplot_explanation(data: pd.DataFrame, col: str, clip_outliers: bool) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the class-comparison box plot."""
    fast_s = data.loc[data[TARGET_COL] == CLASS_FAST, col]
    slow_s = data.loc[data[TARGET_COL] == CLASS_SLOW, col]
    f_med, s_med = fast_s.median(), slow_s.median()
    f_iqr = fast_s.quantile(0.75) - fast_s.quantile(0.25)
    s_iqr = slow_s.quantile(0.75) - slow_s.quantile(0.25)
    f_mean, s_mean = fast_s.mean(), slow_s.mean()
    max_v = data[col].max()
    p99 = data[col].quantile(0.99)

    zoom_text = (
        f" Y-axis capped at the 99th percentile ({p99:.0f}; true max = {max_v:.0f})."
        if clip_outliers
        else f" Full range shown up to {max_v:.0f}."
    )

    if col == "Age":
        return (
            f"Compares **Age (months)** across fast and slow adoption outcomes.{zoom_text} "
            f"Fast-adopted cats are younger and tighter in spread (median **{f_med:.0f} mo**, IQR {f_iqr:.0f}, "
            f"mean {f_mean:.2f}) than slow/unadopted cats (median **{s_med:.0f} mo**, IQR {s_iqr:.0f}, "
            f"mean {s_mean:.2f}), making `Age` a top classification driver."
        )
    if col == "PhotoAmt":
        return (
            f"Compares **Listing Photo Count** across target classes.{zoom_text} "
            f"Fast-adopted listings average more photos (median **{f_med:.0f}**, mean **{f_mean:.2f}**, IQR {f_iqr:.0f}) "
            f"than slow listings (median **{s_med:.0f}**, mean **{s_mean:.2f}**, IQR {s_iqr:.0f}), supplying "
            f"strong non-linear splits in Random Forest (ranked #1 in Feature Importance)."
        )
    return (
        f"Compares **{NUMERIC_UNITS[col]}** across `{CLASS_FAST}` and `{CLASS_SLOW}`.{zoom_text} "
        f"Fast listings have median **{f_med:.0f}** (mean {f_mean:.2f}, IQR {f_iqr:.0f}) vs. slow median "
        f"**{s_med:.0f}** (mean {s_mean:.2f}, IQR {s_iqr:.0f}). Overlapping medians indicate `{col}` helps "
        f"mainly through interactions with age, photos, breed, and medical status."
    )


@st.fragment
def _render_scatter_section(data: pd.DataFrame) -> None:
    """Isolated fragment for the Scatter Plot so controls update only this chart."""
    st.subheader("1. Scatter Plot — Two Numeric Predictors by Adoption Outcome")
    sc_ctrl1, sc_ctrl2, sc_ctrl3 = st.columns([1, 1, 1.3], vertical_alignment="bottom")
    with sc_ctrl1:
        scatter_x = st.selectbox(
            "X-axis numeric variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("Age"),
            key="scatter_x",
        )
    with sc_ctrl2:
        scatter_y = st.selectbox(
            "Y-axis numeric variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("PhotoAmt"),
            key="scatter_y",
        )
    with sc_ctrl3:
        scatter_clip = st.checkbox(
            "Clip extreme outliers at 99th percentile",
            value=True,
            key="scatter_clip",
        )

    sc_chart_col, sc_text_col = st.columns([1.85, 1.15])
    with sc_chart_col:
        plot_df = data[[scatter_x, scatter_y, TARGET_COL]].copy()
        if scatter_clip:
            x_cap = plot_df[scatter_x].quantile(0.99)
            y_cap = plot_df[scatter_y].quantile(0.99)
            plot_df = plot_df[
                (plot_df[scatter_x] <= x_cap) & (plot_df[scatter_y] <= y_cap)
            ]

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        sns.scatterplot(
            data=plot_df,
            x=scatter_x,
            y=scatter_y,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            alpha=0.45,
            s=28,
            edgecolor="none",
            ax=ax,
        )
        title_suffix = " (<= 99th Pct)" if scatter_clip else " (Full Range)"
        ax.set_title(
            f"{NUMERIC_UNITS[scatter_x]} vs {NUMERIC_UNITS[scatter_y]}{title_suffix}"
        )
        ax.set_xlabel(NUMERIC_UNITS[scatter_x])
        ax.set_ylabel(NUMERIC_UNITS[scatter_y])
        ax.legend(title="AdoptedWithin30Days", loc="upper right", frameon=True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with sc_text_col:
        with st.container(border=True):
            st.markdown("**Key Observations**")
            st.markdown(_scatter_explanation(data, scatter_x, scatter_y, scatter_clip))
            st.caption(
                f"True dataset max — Age: {data['Age'].max()} mo · Fee: {data['Fee'].max()} MYR · "
                f"PhotoAmt: {data['PhotoAmt'].max()} · VideoAmt: {data['VideoAmt'].max()} · Quantity: {data['Quantity'].max()}"
            )


@st.fragment
def _render_histogram_section(data: pd.DataFrame) -> None:
    """Isolated fragment for the Histogram so controls update only this chart."""
    st.subheader("2. Histogram — Distribution & Skewness")
    h_ctrl1, h_ctrl2, h_ctrl3 = st.columns([1, 1, 1.3], vertical_alignment="bottom")
    with h_ctrl1:
        hist_col = st.selectbox(
            "Select numeric variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("Age"),
            key="hist_col",
        )
    with h_ctrl2:
        show_kde = st.checkbox("Overlay density curve (KDE)", value=True, key="hist_kde")
    with h_ctrl3:
        hist_clip = st.checkbox(
            "Zoom to 99th percentile (hide extreme tail)",
            value=True,
            key="hist_clip",
        )

    h_chart_col, h_text_col = st.columns([1.85, 1.15])
    with h_chart_col:
        hist_series = data[hist_col]
        if hist_clip:
            p99_val = hist_series.quantile(0.99)
            plot_series = hist_series[hist_series <= p99_val]
        else:
            plot_series = hist_series

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        bins_count = min(30, max(7, int(plot_series.nunique())))
        sns.histplot(
            plot_series,
            bins=bins_count,
            kde=show_kde and plot_series.nunique() > 5,
            color=HEARTH_SLATE,
            edgecolor=HEARTH_PAPER,
            linewidth=0.6,
            alpha=0.84,
            ax=ax,
        )
        full_mean = float(hist_series.mean())
        full_median = float(hist_series.median())
        ax.axvline(
            full_median,
            color=HEARTH_EMBER,
            linestyle="--",
            linewidth=2,
            label=f"Median = {full_median:.1f}",
        )
        ax.axvline(
            full_mean,
            color=HEARTH_SAGE,
            linestyle="-",
            linewidth=2,
            label=f"Mean = {full_mean:.2f}",
        )
        suffix = " (<= 99th Pct)" if hist_clip else " (Full Range)"
        ax.set_title(f"Distribution of {NUMERIC_UNITS[hist_col]}{suffix}")
        ax.set_xlabel(NUMERIC_UNITS[hist_col])
        ax.set_ylabel("Number of Cat Listings")
        ax.legend(frameon=True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with h_text_col:
        with st.container(border=True):
            st.markdown("**Key Observations**")
            st.markdown(_hist_explanation(data, hist_col, hist_clip))


@st.fragment
def _render_boxplot_section(data: pd.DataFrame) -> None:
    """Isolated fragment for the Box Plot with aligned 1:2.3 control grid."""
    st.subheader("3. Box Plot — Numeric Spread Across Target Classes")
    b_ctrl1, b_ctrl2 = st.columns([1, 2.3], vertical_alignment="bottom")
    with b_ctrl1:
        box_col = st.selectbox(
            "Select numeric variable to compare",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("Age"),
            key="box_col",
        )
    with b_ctrl2:
        box_clip = st.checkbox(
            "Cap y-axis at 99th percentile to highlight medians & IQR",
            value=True,
            key="box_clip",
        )

    b_chart_col, b_text_col = st.columns([1.85, 1.15])
    with b_chart_col:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        sns.boxplot(
            data=data,
            x=TARGET_COL,
            y=box_col,
            order=CLASS_ORDER,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            legend=False,
            width=0.45,
            linewidth=1.1,
            fliersize=3,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([CLASS_SHORT_LABELS[c] for c in CLASS_ORDER])
        if box_clip:
            y_upper = data[box_col].quantile(0.99)
            ax.set_ylim(-0.05 * max(y_upper, 1), y_upper * 1.08)
        suffix = " (<= 99th Pct)" if box_clip else " (Full Range)"
        ax.set_title(f"{NUMERIC_UNITS[box_col]} by Adoption Outcome{suffix}")
        ax.set_xlabel("Adoption Outcome (AdoptedWithin30Days)")
        ax.set_ylabel(NUMERIC_UNITS[box_col])
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with b_text_col:
        fast_box = data.loc[data[TARGET_COL] == CLASS_FAST, box_col]
        slow_box = data.loc[data[TARGET_COL] == CLASS_SLOW, box_col]
        with st.container(border=True):
            st.markdown("**Key Observations**")
            st.markdown(_boxplot_explanation(data, box_col, box_clip))
            st.caption(
                f"Fast median: {fast_box.median():.0f} (IQR {fast_box.quantile(0.75) - fast_box.quantile(0.25):.0f}) · "
                f"Slow median: {slow_box.median():.0f} (IQR {slow_box.quantile(0.75) - slow_box.quantile(0.25):.0f})"
            )


# ---------------------------------------------------------------------------
# Step 6 Isolated Interactive Prediction Fragment & Quick Presets
# ---------------------------------------------------------------------------
def _get_default_profile(data: pd.DataFrame) -> Dict[str, object]:
    """Build median/mode default listing values from the cleaned cat dataset."""
    profile: Dict[str, object] = {
        "Age": int(data["Age"].median()),
        "Fee": int(data["Fee"].median()),
        "PhotoAmt": int(data["PhotoAmt"].median()),
        "VideoAmt": int(data["VideoAmt"].median()),
        "Quantity": int(data["Quantity"].median()),
    }
    for col in CATEGORICAL_COLS:
        profile[col] = str(data[col].value_counts().index[0])
    return profile


FAST_PRESET_PROFILE: Dict[str, object] = {
    "Age": 2,
    "Fee": 0,
    "PhotoAmt": 6,
    "VideoAmt": 0,
    "Quantity": 1,
    "Breed1": "Persian",
    "Color1": "Golden",
    "Gender": "Female",
    "MaturitySize": "Small",
    "FurLength": "Long",
    "Vaccinated": "Yes",
    "Dewormed": "Yes",
    "Sterilized": "No",
    "Health": "Healthy",
}

SLOW_PRESET_PROFILE: Dict[str, object] = {
    "Age": 96,
    "Fee": 100,
    "PhotoAmt": 0,
    "VideoAmt": 0,
    "Quantity": 3,
    "Breed1": "Domestic Short Hair",
    "Color1": "Black",
    "Gender": "Mixed/Group",
    "MaturitySize": "Large",
    "FurLength": "Short",
    "Vaccinated": "Not Sure",
    "Dewormed": "No",
    "Sterilized": "Not Sure",
    "Health": "Healthy",
}


def _apply_prediction_profile(profile: Dict[str, object], label: str) -> None:
    """Populate all 14 Step 6 form inputs in session state for 1-click comparison."""
    for col in FEATURE_COLS:
        st.session_state[f"pred_{col}"] = profile[col]
    st.session_state["pred_profile_label"] = label


@st.fragment
def _render_prediction_workspace(
    data: pd.DataFrame, results: Dict[str, object]
) -> None:
    """Isolated Step 6 fragment with 1-click presets, compact form, and top-right live result."""
    default_profile = _get_default_profile(data)
    for col in FEATURE_COLS:
        key = f"pred_{col}"
        if key not in st.session_state:
            st.session_state[key] = default_profile[col]
    if "pred_profile_label" not in st.session_state:
        st.session_state["pred_profile_label"] = "Default Listing (Dataset Median / Mode)"

    def _ordered_options(col_name: str) -> List[str]:
        return data[col_name].value_counts().index.tolist()

    # 3 One-Click Quick Preset Buttons directly above the workspace
    preset_c1, preset_c2, preset_c3 = st.columns(3, gap="small")
    with preset_c1:
        st.button(
            "Fast Profile: Young Kitten",
            key="preset_fast",
            type="secondary",
            width="stretch",
            on_click=_apply_prediction_profile,
            args=(FAST_PRESET_PROFILE, "Preset — Fast Profile: Young Kitten"),
        )
    with preset_c2:
        st.button(
            "Slow Profile: Senior · 0 Photos",
            key="preset_slow",
            type="secondary",
            width="stretch",
            on_click=_apply_prediction_profile,
            args=(SLOW_PRESET_PROFILE, "Preset — Slow Profile: Senior · 0 Photos"),
        )
    with preset_c3:
        st.button(
            "Reset Defaults",
            key="preset_reset",
            type="secondary",
            width="stretch",
            on_click=_apply_prediction_profile,
            args=(default_profile, "Default Listing (Dataset Median / Mode)"),
        )

    pred_form_col, pred_res_col = st.columns([1.85, 1.15])

    with pred_form_col:
        with st.form("cat_prediction_form"):
            # Group 1: Cat Profile (6 fields -> 2 compact rows x 3 columns)
            st.markdown("**Cat Profile**")
            p_r1_c1, p_r1_c2, p_r1_c3 = st.columns(3)
            with p_r1_c1:
                st.slider(
                    "Age (months)",
                    min_value=0,
                    max_value=212,
                    key="pred_Age",
                    help="Cat age in months (dataset median = 3 months).",
                )
            with p_r1_c2:
                st.selectbox(
                    "Primary Breed",
                    options=_ordered_options("Breed1"),
                    key="pred_Breed1",
                )
            with p_r1_c3:
                st.selectbox(
                    "Primary Color",
                    options=_ordered_options("Color1"),
                    key="pred_Color1",
                )

            p_r2_c1, p_r2_c2, p_r2_c3 = st.columns(3)
            with p_r2_c1:
                st.selectbox(
                    "Gender",
                    options=_ordered_options("Gender"),
                    key="pred_Gender",
                )
            with p_r2_c2:
                st.selectbox(
                    "Maturity Size",
                    options=_ordered_options("MaturitySize"),
                    key="pred_MaturitySize",
                )
            with p_r2_c3:
                st.selectbox(
                    "Fur Length",
                    options=_ordered_options("FurLength"),
                    key="pred_FurLength",
                )

            # Group 2: Listing & Media (4 fields -> 1 compact row x 4 columns)
            st.markdown("**Listing & Media**")
            l_c1, l_c2, l_c3, l_c4 = st.columns(4)
            with l_c1:
                st.slider(
                    "Photos",
                    min_value=0,
                    max_value=30,
                    key="pred_PhotoAmt",
                    help="Number of listing photos uploaded (median = 3).",
                )
            with l_c2:
                st.slider(
                    "Videos",
                    min_value=0,
                    max_value=6,
                    key="pred_VideoAmt",
                    help="Number of listing videos uploaded (median = 0).",
                )
            with l_c3:
                st.number_input(
                    "Fee (MYR)",
                    min_value=0,
                    max_value=800,
                    step=10,
                    key="pred_Fee",
                    help="Adoption fee in MYR (0 = free adoption).",
                )
            with l_c4:
                st.slider(
                    "Quantity",
                    min_value=1,
                    max_value=20,
                    key="pred_Quantity",
                    help="Number of cats in listing (median = 1).",
                )

            # Group 3: Medical & Health Status (4 fields -> 1 compact row x 4 columns)
            st.markdown("**Medical & Health**")
            m_c1, m_c2, m_c3, m_c4 = st.columns(4)
            with m_c1:
                st.selectbox(
                    "Vaccinated",
                    options=_ordered_options("Vaccinated"),
                    key="pred_Vaccinated",
                )
            with m_c2:
                st.selectbox(
                    "Dewormed",
                    options=_ordered_options("Dewormed"),
                    key="pred_Dewormed",
                )
            with m_c3:
                st.selectbox(
                    "Sterilized",
                    options=_ordered_options("Sterilized"),
                    key="pred_Sterilized",
                )
            with m_c4:
                st.selectbox(
                    "Health",
                    options=_ordered_options("Health"),
                    key="pred_Health",
                )

            submitted = st.form_submit_button(
                "Predict Adoption Speed",
                type="primary",
                width="stretch",
            )
            if submitted:
                st.session_state["pred_profile_label"] = "Custom Listing (Form Submitted)"

    # Build 1-row DataFrame from active session state and run the exact fitted Pipeline
    current_row = {col: st.session_state[f"pred_{col}"] for col in FEATURE_COLS}
    user_input_df = pd.DataFrame([current_row])[FEATURE_COLS]
    pipe: Pipeline = results["pipeline"]
    pred_label = str(pipe.predict(user_input_df)[0])
    pred_probs = pipe.predict_proba(user_input_df)[0]
    prob_map = {
        cls_name: float(prob)
        for cls_name, prob in zip(list(pipe.classes_), pred_probs)
    }

    with pred_res_col:
        # 1. Prediction Result at the TOP (immediately visible without scrolling)
        with st.container(border=True):
            st.markdown("**Prediction Result**")
            st.caption(f"Evaluating: {st.session_state['pred_profile_label']}")

            if pred_label == CLASS_FAST:
                st.success(f"**Predicted Class:** {pred_label}")
            else:
                st.warning(f"**Predicted Class:** {pred_label}")

            fig, ax = plt.subplots(figsize=(4.8, 2.2))
            probs_ordered = [prob_map.get(c, 0.0) * 100 for c in CLASS_ORDER]
            short_y = [CLASS_SHORT_LABELS[c] for c in CLASS_ORDER[::-1]]
            bars = ax.barh(
                short_y,
                probs_ordered[::-1],
                color=[CLASS_PALETTE[c] for c in CLASS_ORDER[::-1]],
                height=0.46,
                edgecolor=HEARTH_PAPER,
                linewidth=0.7,
            )
            for bar, p_pct in zip(bars, probs_ordered[::-1]):
                ax.text(
                    min(p_pct + 2, 95),
                    bar.get_y() + bar.get_height() / 2,
                    f"{p_pct:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=9.5,
                    fontweight="bold",
                )
            ax.set_xlim(0, 114)
            ax.set_xlabel("Estimated Probability (%)")
            ax.set_title("Class Probabilities", fontsize=10.5)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(
                "Processed directly through the training-fitted `ColumnTransformer` "
                "(`SimpleImputer` + `OneHotEncoder`) inside `model_pipeline`."
            )

        # 2. Compact Model Reliability strip directly beneath Prediction Result
        with st.container(border=True):
            st.markdown("**Model Reliability**")
            rel_c1, rel_c2, rel_c3 = st.columns(3)
            rel_c1.metric("Accuracy", f"{results['accuracy'] * 100:.2f}%")
            rel_c2.metric("Error Rate", f"{results['error_rate'] * 100:.2f}%")
            rel_c3.metric("Baseline", f"{results['baseline'] * 100:.2f}%")
            st.caption(
                f"Random Forest (200 trees) · {results['test_rows']:,} held-out test cats "
                f"(+{results['baseline_lift_pp']:.2f} pp vs. majority class)."
            )


# ---------------------------------------------------------------------------
# Load Data & Single Source of Truth for Cached Evaluation Metrics
# ---------------------------------------------------------------------------
df = load_data(str(DATA_PATH))
eval_results = train_and_evaluate(str(DATA_PATH))

test_acc: float = eval_results["accuracy"]
test_err: float = eval_results["error_rate"]
majority_base: float = eval_results["baseline"]
baseline_lift_pp: float = eval_results["baseline_lift_pp"]
minority_share_pct: float = (1.0 - majority_base) * 100.0

if (
    "active_step_idx" not in st.session_state
    or not isinstance(st.session_state["active_step_idx"], int)
    or not (0 <= st.session_state["active_step_idx"] < len(STEPS))
):
    st.session_state["active_step_idx"] = 0

active_idx: int = st.session_state["active_step_idx"]
active_step: str = STEPS[active_idx]

# ---------------------------------------------------------------------------
# Sidebar — Interactive Step Navigation & Compact Persistent Model Summary
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Cat Adoption Classifier")
    st.caption("PetFinder.my · Programming for Data Science")

    st.markdown("**Workflow Steps**")
    for idx, step_name in enumerate(STEPS):
        st.button(
            f"{idx + 1}. {step_name}",
            key=f"sb_nav_{idx}",
            type="primary" if idx == active_idx else "tertiary",
            width="stretch",
            on_click=_set_step,
            args=(idx,),
        )

    st.divider()
    with st.container(border=True):
        st.markdown("**Model Summary**")
        st.caption("RandomForestClassifier · 200 trees · 80/20")
        st.metric(
            "Test Accuracy",
            f"{test_acc * 100:.2f}%",
            delta=f"+{baseline_lift_pp:.2f} pp vs baseline",
        )
        st.metric("Test Error Rate", f"{test_err * 100:.2f}%")
        st.caption(
            f"Majority baseline: {majority_base * 100:.2f}% · "
            f"Train {eval_results['train_rows']:,} / Test {eval_results['test_rows']:,}"
        )

# ---------------------------------------------------------------------------
# Clean Single-Line Editorial Header & Step Eyebrow (Above the Fold)
# ---------------------------------------------------------------------------
st.caption(
    f"Step {active_idx + 1} of {len(STEPS)} · {active_step} — "
    f"{df.shape[0]:,} cats · {len(FEATURE_COLS)} predictors · 80/20 stratified split"
)
st.title("PetFinder.my Cat Adoption Speed Classification")

# ===========================================================================
# STEP 1 - OVERVIEW
# ===========================================================================
if active_idx == 0:
    st.markdown(
        f"**Dataset:** PetFinder.my Adoption Prediction — Cat Subset · "
        f"[Kaggle Source]({SOURCE_URL})"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows (Listings)", f"{df.shape[0]:,}")
    m2.metric("Columns", f"{df.shape[1]}")
    m3.metric("Predictors", f"{len(FEATURE_COLS)}")
    m4.metric("Literal NaNs", f"{int(df.isna().sum().sum())}")

    ctx_col, struct_col = st.columns([1.05, 1])
    with ctx_col:
        with st.container(border=True):
            st.markdown("**Why This Problem Matters Today**")
            st.markdown(
                """
Animal shelters and rescue groups operate under tight kennel capacity, funding, and volunteer
hours. When cats remain unadopted beyond 30 days, shelter crowding increases, veterinary costs
accumulate, and fewer stray or abandoned animals can be rescued.

Predicting adoption speed helps **animal shelters, rescue volunteers, and online adoption
platforms** flag cats at higher risk of long stays early—so teams can prioritize better listing
photos, complete vaccination/sterilization records, and targeted promotion for older cats.
"""
            )

    with struct_col:
        with st.container(border=True):
            st.markdown("**Rows, Target & Predictors**")
            st.markdown(
                """
- **Row unit:** One cat or cat-group adoption listing on PetFinder.my in Malaysia (`Type == 2`).
- **Binary Target (`AdoptedWithin30Days`):** `Fast (<=30 Days)` (`AdoptionSpeed` in `{0, 1, 2}`)
  vs. `Slow / Not Adopted (>30 Days)` (`{3, 4}`). Original `AdoptionSpeed` dropped.
- **5 Numeric Predictors:** `Age` (months), `Fee` (MYR), `PhotoAmt`, `VideoAmt`, `Quantity`.
- **9 Categorical Predictors:** `Breed1` (Top 8 + `"Other"`), `Color1` (7 colors),
  `Gender`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`.
"""
            )

    st.subheader("Interactive Data Preview (First 20 Rows)")
    st.dataframe(df.head(20), width="stretch", height=310)

    dtype_col, desc_col = st.columns([1, 1.35])
    with dtype_col:
        st.subheader("Column Data Types & Cardinality")
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Role": [
                    "Target"
                    if c == TARGET_COL
                    else ("Numeric" if c in NUMERIC_COLS else "Categorical")
                    for c in df.columns
                ],
                "Dtype": [str(df[c].dtype) for c in df.columns],
                "Unique": [int(df[c].nunique()) for c in df.columns],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True, height=320)

    with desc_col:
        st.subheader("Numeric Summary Statistics (`describe()`)")
        st.dataframe(df[NUMERIC_COLS].describe().round(2), width="stretch", height=320)

    st.subheader("Target Class Distribution (`AdoptedWithin30Days`)")
    target_counts = df[TARGET_COL].value_counts().reindex(CLASS_ORDER)
    target_pcts = (target_counts / len(df) * 100).round(2)
    class_summary_df = pd.DataFrame(
        {
            "Target Class": CLASS_ORDER,
            "Listing Count": target_counts.values,
            "Percentage (%)": target_pcts.values,
        }
    )

    t1_c1, t1_c2 = st.columns([1, 1.5])
    with t1_c1:
        st.dataframe(class_summary_df, width="stretch", hide_index=True)
        with st.container(border=True):
            st.markdown(
                f"**Class Balance Takeaway:** The target is well-balanced at "
                f"**{target_pcts.iloc[0]:.2f}%** fast adoptions ({target_counts.iloc[0]:,}) vs. "
                f"**{target_pcts.iloc[1]:.2f}%** slow/unadopted listings ({target_counts.iloc[1]:,}). "
                f"A naive majority-class classifier achieves **{majority_base * 100:.2f}%** accuracy."
            )
    with t1_c2:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        short_x = [CLASS_SHORT_LABELS[c] for c in CLASS_ORDER]
        bars = ax.bar(
            short_x,
            target_counts.values,
            color=[CLASS_PALETTE[c] for c in CLASS_ORDER],
            width=0.48,
            edgecolor=HEARTH_PAPER,
            linewidth=0.8,
        )
        for bar, cnt, pct in zip(bars, target_counts.values, target_pcts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 75,
                f"{cnt:,} ({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title(f"Class Balance of AdoptedWithin30Days (n = {len(df):,} Cats)")
        ax.set_xlabel("Adoption Outcome")
        ax.set_ylabel("Number of Cat Listings")
        ax.set_ylim(0, max(target_counts.values) * 1.18)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    _render_step_footer(0)

# ===========================================================================
# STEP 2 - VISUALIZATIONS (Isolated @st.fragment Charts)
# ===========================================================================
elif active_idx == 1:
    st.markdown(
        "Explore numeric relationships, distribution skewness, and target-class separation. "
        "Each chart updates independently without reloading the rest of the page."
    )

    _render_scatter_section(df)
    st.divider()
    _render_histogram_section(df)
    st.divider()
    _render_boxplot_section(df)

    _render_step_footer(1)

# ===========================================================================
# STEP 3 - PRE-PROCESSING
# ===========================================================================
elif active_idx == 2:
    with st.container(border=True):
        st.markdown(
            f"**Data Leakage Safeguard:** Exploratory views below justify each pre-processing "
            f"choice without touching test statistics. During modeling (Steps 4–6), every fitted "
            f"transformer (`SimpleImputer` and `OneHotEncoder`) is fitted **strictly on `X_train` "
            f"({eval_results['train_rows']:,} rows)** inside one scikit-learn `Pipeline` and applied "
            f"unchanged to `X_test` and live user inputs."
        )

    # --- Technique 1: Missing Value & Semantic Uncertainty Audit ---
    st.subheader("1. Missing Value & Semantic Uncertainty Audit")
    nan_total = int(df.isna().sum().sum())
    not_spec_total = int((df == "Not Specified").sum().sum())
    not_sure_series = (df == "Not Sure").sum()
    uncertain_cols = not_sure_series[not_sure_series > 0].sort_values(ascending=False)

    audit_highlight_df = pd.DataFrame(
        {
            "Column": uncertain_cols.index,
            "Literal NaN": [int(df[c].isna().sum()) for c in uncertain_cols.index],
            "'Not Sure' Count": uncertain_cols.values,
            "Share of Listings (%)": (uncertain_cols.values / len(df) * 100).round(2),
            "Action": ["Preserved as valid category"] * len(uncertain_cols),
        }
    )

    aud_c1, aud_c2 = st.columns([1.3, 1])
    with aud_c1:
        st.markdown("**Columns Containing Semantic Uncertainty (`\"Not Sure\"`)**")
        st.dataframe(audit_highlight_df, width="stretch", hide_index=True)
        st.caption(
            f"All other {len(df.columns) - len(uncertain_cols)} columns have 0 NaNs, "
            f"0 `'Not Specified'`, and 0 `'Not Sure'` entries (dataset totals: {nan_total} NaN, "
            f"{not_spec_total} `'Not Specified'`, {int(not_sure_series.sum()):,} `'Not Sure'`)."
        )
    with aud_c2:
        with st.container(border=True):
            st.markdown("**Before vs. After Justification**")
            st.markdown(
                """
- **Before:** `0` literal `NaN` values, but `1,975` explicit **`"Not Sure"`** cells in
  `Sterilized` (`10.17%`), `Vaccinated` (`9.63%`), and `Dewormed` (`8.98%`).
- **After:** We **preserve `"Not Sure"` as its own category** rather than overwriting it
  with `"Yes"`/`"No"`, because unverified medical history carries real adoption signal.
  `SimpleImputer` remains active inside the Pipeline as an unseen-data safety net.
"""
            )

    st.divider()

    # --- Technique 2: Correlation Analysis & Heatmap ---
    st.subheader("2. Correlation Analysis & Heatmap (Numeric Predictors)")
    corr_matrix = df[NUMERIC_COLS].corr()
    mask_upper = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    corr_c1, corr_c2 = st.columns([1.35, 1])
    with corr_c1:
        fig, ax = plt.subplots(figsize=(6.2, 4.1))
        sns.heatmap(
            corr_matrix,
            mask=mask_upper,
            annot=True,
            fmt=".3f",
            cmap=HEARTH_DIVERGING_CMAP,
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            square=True,
            linewidths=0.8,
            linecolor=HEARTH_PAPER,
            cbar_kws={"shrink": 0.82, "label": "Pearson r"},
            ax=ax,
        )
        ax.set_title("Lower-Triangle Pearson Correlation Matrix (5 Numeric Predictors)")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with corr_c2:
        with st.container(border=True):
            st.markdown("**Correlation Interpretation**")
            st.markdown(
                """
- **Strongest pair:** `PhotoAmt` & `VideoAmt` (`r = +0.187`) — a weak positive link showing
  active rescuers who upload more photos are slightly more likely to add a video.
- **All other pairs:** Near-zero linear correlation (`|r| <= 0.081`), e.g., `PhotoAmt`–`Quantity`
  (`+0.081`) and `Age`–`Quantity` (`-0.063`).
- **Conclusion:** Zero multicollinearity or redundant numeric predictors exist (no pair approaches
  `|r| >= 0.70`), so all 5 numeric variables stay intact and PCA is unnecessary.
"""
            )

    st.divider()

    # --- Technique 3: Categorical Encoding & Domain-Based Discretization ---
    st.subheader("3. Categorical Encoding (`OneHotEncoder`) & Domain-Based Discretization (`Age`)")

    st.markdown("#### 3A. Categorical Encoding — Aligned Before vs. After (`X_train`, First 5 Cats)")
    enc_c1, enc_c2 = st.columns(2)
    with enc_c1:
        st.markdown(
            f"**Before Encoding (`{eval_results['train_rows']:,} × {len(FEATURE_COLS)}`):** "
            "5 numeric + 9 string categorical columns (rare `Breed1` IDs from 68 raw cat breeds "
            "grouped into Top 8 + `'Other'`)."
        )
        st.dataframe(eval_results["raw_train_preview_df"], width="stretch")

    with enc_c2:
        enc_rows, enc_cols = eval_results["encoded_shape"]
        st.markdown(
            f"**After `OneHotEncoder(handle_unknown='ignore')` (`{enc_rows:,} × {enc_cols}`):** "
            f"Same 5 training cats transformed into 5 numeric + {enc_cols - len(NUMERIC_COLS)} binary columns, "
            "avoiding artificial ordinal order on nominal labels."
        )
        preview_cols = eval_results["encoded_preview_df"].columns[:10]
        st.dataframe(
            eval_results["encoded_preview_df"][preview_cols].round(1),
            width="stretch",
        )
        st.caption(f"Showing first 10 of {enc_cols} encoded columns for the exact same 5 `X_train` rows.")

    st.markdown("#### 3B. Domain-Based Discretization of `Age` — Before vs. After")
    age_bins = [-1, 6, 12, 84, np.inf]
    age_labels = ["Kitten (0–6m)", "Junior (7–12m)", "Adult (13–84m)", "Senior (85+m)"]
    age_stage = pd.cut(df["Age"], bins=age_bins, labels=age_labels)
    stage_df = (
        df.assign(LifeStage=age_stage)
        .groupby("LifeStage", observed=False)
        .agg(
            Listings=(TARGET_COL, "size"),
            FastAdopted=(TARGET_COL, lambda s: int((s == CLASS_FAST).sum())),
        )
        .reset_index()
    )
    stage_df["Share (%)"] = (stage_df["Listings"] / len(df) * 100).round(2)
    stage_df["Fast Rate (%)"] = (
        stage_df["FastAdopted"] / stage_df["Listings"] * 100
    ).round(2)

    disc_c1, disc_c2 = st.columns([1.05, 1.35])
    with disc_c1:
        st.markdown(
            """
- **Before (Continuous `Age`):** Strongly right-skewed months (`min = 0`, `median = 3`,
  `mean = 7.54`, `max = 212`).
- **After (Fixed Veterinary Life Stages):** Reveals a sharp adoption cliff after 6 months
  (`60.70%` fast adoption for Kittens vs. `39.82%` for Juniors and `29.17%` for Seniors).
- **Zero-Leakage Safety:** Fixed domain cut points (`6`, `12`, `84` months) learn nothing from
  the test set. For modeling, we retain continuous `Age` so trees learn exact month thresholds.
"""
        )
        st.dataframe(stage_df, width="stretch", hide_index=True)

    with disc_c2:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        bar_colors = [HEARTH_SLATE, HEARTH_SAGE, HEARTH_OCHRE, HEARTH_EMBER]
        bars = ax.bar(
            stage_df["LifeStage"],
            stage_df["Fast Rate (%)"],
            color=bar_colors,
            edgecolor=HEARTH_PAPER,
            linewidth=0.8,
            width=0.52,
        )
        for bar, rate, n_cnt in zip(
            bars, stage_df["Fast Rate (%)"], stage_df["Listings"]
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{rate:.1f}%\n(n={n_cnt:,})",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
            )
        ax.axhline(
            majority_base * 100,
            color=HEARTH_MUTED,
            linestyle="--",
            linewidth=1.3,
            label=f"Overall Fast Rate ({majority_base * 100:.1f}%)",
        )
        ax.set_title("Fast Adoption Rate (<=30 Days) Across Fixed Feline Life Stages")
        ax.set_xlabel("Discretized Cat Life Stage")
        ax.set_ylabel("Fast Adoption Rate (%)")
        ax.set_ylim(0, 76)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.divider()

    # --- Mandatory Scale Check & Normalization Decision ---
    st.subheader("4. Scale Check & Normalization Decision")
    scale_df = pd.DataFrame(
        {
            "Numeric Feature": NUMERIC_COLS,
            "Min": [df[c].min() for c in NUMERIC_COLS],
            "Median": [df[c].median() for c in NUMERIC_COLS],
            "Max": [df[c].max() for c in NUMERIC_COLS],
            "Std Dev": [round(float(df[c].std()), 2) for c in NUMERIC_COLS],
        }
    )

    sc_check1, sc_check2 = st.columns([1.05, 1.35])
    with sc_check1:
        st.dataframe(scale_df, width="stretch", hide_index=True)
    with sc_check2:
        with st.container(border=True):
            st.markdown("**Decision: Normalization / Standardization is NOT Applied**")
            st.markdown(
                """
Although the 5 numeric features span very different ranges (`VideoAmt` `0–6` vs. `Fee` `0–800`
and `Age` `0–212`), our chosen classifier in Step 5 (**Model**) is **`RandomForestClassifier`**.
Decision trees split each feature independently using rank-order thresholds (`x <= t`), making
Random Forest **invariant to monotonic feature scaling**.

*(If we had selected a distance-based algorithm such as `KNeighborsClassifier`, features like
`Fee` and `Age` would dominate Euclidean distance and we would strictly fit `StandardScaler` or
`MinMaxScaler` on `X_train` inside the Pipeline.)*
"""
            )

    _render_step_footer(2)

# ===========================================================================
# STEP 4 - FEATURE IMPORTANCE
# ===========================================================================
elif active_idx == 3:
    st.markdown(
        "**Method:** Random Forest Gini Feature Importance (`feature_importances_`, `random_state=42`), "
        "computed strictly on `X_train, y_train`. Because the dataset combines 5 skewed numeric variables "
        "with 9 nominal categorical variables (38 one-hot columns), Random Forest evaluates all 14 predictors "
        "jointly while capturing non-linear thresholds and interactions; one-hot importances are summed "
        "back to each original predictor."
    )

    agg_fi_df: pd.DataFrame = eval_results["agg_fi_df"]
    encoded_fi_df: pd.DataFrame = eval_results["encoded_fi_df"]

    fi_col1, fi_col2 = st.columns([1.4, 1])
    with fi_col1:
        st.subheader("Aggregated Importance (14 Predictors)")
        fig, ax = plt.subplots(figsize=(7.2, 4.7))
        plot_fi = agg_fi_df.sort_values("Importance", ascending=True)
        bar_palette = [
            HEARTH_EMBER if t == "Numeric" else HEARTH_SLATE for t in plot_fi["Type"]
        ]
        bars = ax.barh(
            plot_fi["Original Feature"],
            plot_fi["Importance"],
            color=bar_palette,
            edgecolor=HEARTH_PAPER,
            linewidth=0.6,
        )
        for bar, val in zip(bars, plot_fi["Importance"]):
            ax.text(
                val + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f} ({val * 100:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.6,
            )
        ax.set_title("Random Forest Importance by Original Predictor (Training Set Only)")
        ax.set_xlabel("Aggregated Gini Importance")
        ax.set_ylabel("Predictor")
        ax.set_xlim(0, plot_fi["Importance"].max() * 1.28)
        ax.legend(
            handles=[
                Patch(facecolor=HEARTH_EMBER, edgecolor=HEARTH_PAPER, label="Numeric Predictor"),
                Patch(facecolor=HEARTH_SLATE, edgecolor=HEARTH_PAPER, label="Categorical Predictor (OHE Sum)"),
            ],
            loc="lower right",
            frameon=True,
        )
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with fi_col2:
        st.subheader("Sorted Importance Table")
        display_fi = agg_fi_df.copy()
        display_fi["Importance"] = display_fi["Importance"].round(4)
        st.dataframe(display_fi, width="stretch", hide_index=True, height=460)

    with st.expander("View Top 15 Individual One-Hot Encoded Features (Training Set Only)"):
        top15_enc = encoded_fi_df.head(15).copy()
        top15_enc["Importance"] = top15_enc["Importance"].round(4)
        st.dataframe(top15_enc, width="stretch", hide_index=True)

    st.subheader("Interpretation of Rankings")
    top2_share = (agg_fi_df["Importance"].iloc[0] + agg_fi_df["Importance"].iloc[1]) * 100
    last2 = agg_fi_df.tail(2)
    st.markdown(
        f"""
- **Dominant Drivers (`PhotoAmt` & `Age`):** Listing photo count (**{agg_fi_df['Share (%)'].iloc[0]:.2f}%**)
  and cat age (**{agg_fi_df['Share (%)'].iloc[1]:.2f}%**) jointly account for **{top2_share:.1f}%** of
  total Random Forest split importance, echoing the kitten adoption cliff and photo differences seen in
  **Visualizations** and **Pre-processing**.
- **Secondary Tier (`Color1`, `Breed1`, `Quantity`, `Gender`, `MaturitySize`, `Fee`):** Appearance and
  listing logistics contribute `5%–12%` each as adopters filter by coat color, breed, group size, and fee.
- **Lowest-Ranked Predictors (`{last2['Original Feature'].iloc[0]}` & `{last2['Original Feature'].iloc[1]}`):**
  `{last2['Original Feature'].iloc[0]}` (`{last2['Share (%)'].iloc[0]:.2f}%`) and
  `{last2['Original Feature'].iloc[1]}` (`{last2['Share (%)'].iloc[1]:.2f}%`) rank last due to low
  variance—over `95%` of listings have `0` videos and `96.7%` are listed as `"Healthy"`.
"""
    )

    st.divider()

    st.subheader("Feature Selection Check: Full 14 Features vs. Top-8 (Training-Selected)")
    top8_acc = eval_results["top8_accuracy"]
    top8_err = eval_results["top8_error"]
    top8_list = eval_results["top8_features"]

    fs_comp_df = pd.DataFrame(
        {
            "Feature Set": [
                "Full Model (All 14 Features)",
                "Top-8 Selected Features (Train-Only)",
            ],
            "Included Predictors": [
                "All 5 numeric + 9 categorical predictors",
                ", ".join(top8_list),
            ],
            "Test Accuracy (%)": [round(test_acc * 100, 2), round(top8_acc * 100, 2)],
            "Test Error Rate (%)": [round(test_err * 100, 2), round(top8_err * 100, 2)],
        }
    )

    fs_c1, fs_c2 = st.columns([1.4, 1])
    with fs_c1:
        st.dataframe(fs_comp_df, width="stretch", hide_index=True)
    with fs_c2:
        diff_pp = (top8_acc - test_acc) * 100
        with st.container(border=True):
            st.markdown(
                f"**Decision: Keep all 14 features.** Restricting to the Top-8 drops test accuracy "
                f"by **{abs(diff_pp):.2f} percentage points** (`{top8_acc * 100:.2f}%` vs. "
                f"`{test_acc * 100:.2f}%`, baseline `{majority_base * 100:.2f}%`). Medical readiness "
                f"(`Dewormed`, `Sterilized`, `Vaccinated`), `FurLength`, `VideoAmt`, and `Health` "
                f"add valuable interaction splits."
            )

    st.caption(
        "**Why PCA is not used:** Only 5 numeric predictors exist with weak pairwise correlations "
        "(max `|r| = 0.187`), and replacing `Age` or `PhotoAmt` with principal components would sacrifice "
        "interpretability without solving any multicollinearity."
    )

    _render_step_footer(3)

# ===========================================================================
# STEP 5 - MODEL
# ===========================================================================
elif active_idx == 4:
    mod_col, perf_col = st.columns([1.3, 1])
    with mod_col:
        with st.container(border=True):
            st.markdown("**Model Choice & Leakage-Free Pipeline**")
            st.markdown(
                f"""
- **Train/Test Split:** Stratified **80/20** split (`random_state=42`) — **{eval_results['train_rows']:,}**
  train / **{eval_results['test_rows']:,}** test rows preserving the `{majority_base * 100:.2f}% / {minority_share_pct:.2f}%` balance.
- **Why Random Forest (`RandomForestClassifier`, 200 trees) over `kNN`:**
  1. **Mixed Data Types:** Handles 5 numeric features and 38 one-hot categorical columns cleanly without distance distortion.
  2. **Scale Invariance:** Follows our **Pre-processing Scale Check**—no scaling required (unlike `kNN`).
  3. **Outlier Robustness:** Right-skewed extremes (`Age = 212`, `Fee = 800`) do not distort tree splits.
  4. **Interpretability:** Provides training-set feature importances and ensemble class probabilities.
- **Pipeline (fitted strictly on `X_train`):**
  `Numeric (Median Imputer)` + `Categorical (Mode Imputer → OneHotEncoder)` → `RandomForestClassifier(200)`
"""
            )
            with st.expander("Inspect exact scikit-learn Pipeline code"):
                st.code(
                    """Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                ["Age", "Fee", "PhotoAmt", "VideoAmt", "Quantity"]),
        ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                ["Breed1", "Color1", "Gender", "MaturitySize", "FurLength",
                 "Vaccinated", "Dewormed", "Sterilized", "Health"]),
    ])),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
])""",
                    language="python",
                )

    with perf_col:
        with st.container(border=True):
            st.markdown("**Held-Out Test Performance**")
            p_m1, p_m2 = st.columns(2)
            p_m1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
            p_m2.metric("Test Error Rate", f"{test_err * 100:.2f}%")
            st.metric(
                "Majority-Class Baseline",
                f"{majority_base * 100:.2f}%",
                delta=f"+{baseline_lift_pp:.2f} pp improvement",
            )
            st.markdown(
                f"Evaluated on **{eval_results['test_rows']:,} unseen cat listings**, the pipeline "
                f"beats always-predict-majority (`{majority_base * 100:.2f}%`) by **+{baseline_lift_pp:.2f} pp**. "
                f"Because real-world adoption also depends on unmeasured cues (photo aesthetics, description "
                f"tone, shelter foot traffic), `{test_acc * 100:.2f}%` is an honest, leakage-free tabular result."
            )

    st.divider()

    cm_col, rep_col = st.columns([1.05, 1.25])
    with cm_col:
        st.subheader(f"Confusion Matrix (Test Set, n = {eval_results['test_rows']:,})")
        cm_plot_df = eval_results["cm_df"].rename(
            index=CLASS_SHORT_LABELS, columns=CLASS_SHORT_LABELS
        )
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        sns.heatmap(
            cm_plot_df,
            annot=True,
            fmt="d",
            cmap=HEARTH_SEQUENTIAL_CMAP,
            cbar=False,
            linewidths=0.9,
            linecolor=HEARTH_PAPER,
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title("Confusion Matrix — Held-Out Test Set")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with rep_col:
        st.subheader("Classification Report (Test Set)")
        report_display = eval_results["report_df"].copy()
        for col_name in ["precision", "recall", "f1-score"]:
            report_display[col_name] = report_display[col_name].round(4)
        report_display["support"] = report_display["support"].astype(int)
        st.dataframe(report_display, width="stretch")
        fast_rec = float(eval_results["report_df"].loc[CLASS_FAST, "recall"]) * 100
        fast_f1 = float(eval_results["report_df"].loc[CLASS_FAST, "f1-score"])
        slow_rec = float(eval_results["report_df"].loc[CLASS_SLOW, "recall"]) * 100
        slow_f1 = float(eval_results["report_df"].loc[CLASS_SLOW, "f1-score"])
        st.caption(
            f"Recall is `{fast_rec:.2f}%` (`F1 = {fast_f1:.4f}`) for Fast adoptions and "
            f"`{slow_rec:.2f}%` (`F1 = {slow_f1:.4f}`) for Slow / Not Adopted listings."
        )

    _render_step_footer(4)

# ===========================================================================
# STEP 6 - MAKE A PREDICTION (Isolated @st.fragment Workspace)
# ===========================================================================
elif active_idx == 5:
    st.markdown(
        "Compare quick preset cat profiles in one click or customize any listing attribute below "
        "to run the exact training-fitted scikit-learn `Pipeline`."
    )

    _render_prediction_workspace(df, eval_results)

    _render_step_footer(5)

# Execute zero-height scroll-to-top once whenever a step transition occurred
_run_pending_scroll_to_top()
