"""PetFinder.my Cat Adoption Speed Classifier — Streamlit Application.

Programming for Data Science Term Project.
Walks through a complete, leakage-free classification workflow:
1. Data Overview
2. Data Visualization
3. Data Pre-processing (including Scale Check & Leakage Prevention)
4. Feature Importance & Selection
5. Classification Model (Random Forest inside a scikit-learn Pipeline)
6. Interactive Prediction Interface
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
)

# Prevent bottom-right floating Streamlit Cloud badges ("Manage app") and
# right-edge scrollbars from overlapping page content or bottom navigation.
st.markdown(
    """
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 5.5rem;
    padding-right: 2.5rem;
}
</style>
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
    "Prediction",
]
STEP_HINTS: Dict[str, str] = {
    "Overview": "Context, schema & class balance",
    "Visualizations": "Distributions, scatter & class gaps",
    "Pre-processing": "Audit, correlations, encoding & scale check",
    "Feature Importance": "Training-only ranking & Top-8 check",
    "Model": "Leakage-free Random Forest evaluation",
    "Prediction": "Live cat listing adoption forecast",
}
STEP_COL_WEIGHTS: List[float] = [0.95, 1.15, 1.15, 1.45, 0.80, 1.00]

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
    df = load_data(path_str)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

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

    # Step 3: Extract aligned Before & After training sample rows (Tab 3 preview)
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
# Navigation Helpers (Session-State Guided Workflow)
# ---------------------------------------------------------------------------
def _set_step(step_name: str) -> None:
    """Update the active workflow step and queue a scroll-to-top on rerun."""
    st.session_state["active_step"] = step_name
    st.session_state["scroll_to_top_trigger"] = (
        st.session_state.get("scroll_to_top_trigger", 0) + 1
    )
    st.session_state["pending_scroll_top"] = True


def _run_pending_scroll_to_top() -> None:
    """Scroll Streamlit's viewport to (0, 0) once after a step change."""
    if not st.session_state.get("pending_scroll_top", False):
        return
    trigger_id = st.session_state.get("scroll_to_top_trigger", 0)
    st.session_state["pending_scroll_top"] = False
    components.html(
        f"""
        <!-- scroll-to-top-{trigger_id} -->
        <script>
        (function() {{
            function scrollTopNow() {{
                try {{
                    const win = window.parent;
                    const doc = win.document;
                    win.scrollTo(0, 0);
                    if (doc.documentElement) doc.documentElement.scrollTop = 0;
                    if (doc.body) doc.body.scrollTop = 0;
                    const selectors = [
                        '[data-testid="stAppViewContainer"]',
                        '[data-testid="stMain"]',
                        'section.main',
                        '.main'
                    ];
                    selectors.forEach(function(sel) {{
                        const el = doc.querySelector(sel);
                        if (el) el.scrollTo(0, 0);
                    }});
                }} catch (e) {{}}
            }}
            scrollTopNow();
            window.requestAnimationFrame(scrollTopNow);
            setTimeout(scrollTopNow, 50);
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
                    args=(prev_step,),
                )
            else:
                st.caption("Start of workflow")

        with nav_mid:
            if step_idx < len(STEPS) - 1:
                next_step = STEPS[step_idx + 1]
                st.markdown(
                    f"<div style='text-align:center; font-size:0.9rem; color:{HEARTH_MUTED};'>"
                    f"<strong>Step {step_idx + 1} of {len(STEPS)}</strong> · "
                    f"Up next: {next_step} ({STEP_HINTS[next_step]})</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='text-align:center; font-size:0.9rem; color:{HEARTH_MUTED};'>"
                    f"<strong>Step {len(STEPS)} of {len(STEPS)}</strong> · "
                    f"End of workflow — adjust inputs above or revisit any step</div>",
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
                    args=(next_step,),
                )
            else:
                st.button(
                    "Back to Overview ↺",
                    key=f"footer_reset_{step_idx}",
                    type="secondary",
                    width="stretch",
                    on_click=_set_step,
                    args=(STEPS[0],),
                )


# ---------------------------------------------------------------------------
# Helper Functions for Tab 2 Dynamic Grounded Explanations
# ---------------------------------------------------------------------------
def _scatter_explanation(
    df: pd.DataFrame, x_col: str, y_col: str, clip_outliers: bool
) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the scatter plot."""
    corr_val = df[x_col].corr(df[y_col])
    x_max, y_max = df[x_col].max(), df[y_col].max()
    x_p99, y_p99 = df[x_col].quantile(0.99), df[y_col].quantile(0.99)

    fast_df = df[df[TARGET_COL] == CLASS_FAST]
    slow_df = df[df[TARGET_COL] == CLASS_SLOW]

    clip_note = (
        f" The view is zoomed to the 99th percentile ({x_col} <= {x_p99:.0f}, "
        f"{y_col} <= {y_p99:.0f}) for readability, while true dataset extremes reach "
        f"{x_col} = {x_max:.0f} and {y_col} = {y_max:.0f}."
        if clip_outliers
        else f" All extreme values are plotted, reaching {x_col} = {x_max:.0f} and {y_col} = {y_max:.0f}."
    )

    if {x_col, y_col} == {"Age", "PhotoAmt"}:
        return (
            f"This scatter plot compares **{NUMERIC_UNITS[x_col]}** against **{NUMERIC_UNITS[y_col]}**, "
            f"colored by adoption outcome (`r = {corr_val:.2f}`). "
            f"Fast adoptions (<=30 days) cluster heavily among young kittens (median Age = "
            f"{fast_df['Age'].median():.0f} mo) with multiple listing photos (mean PhotoAmt = "
            f"{fast_df['PhotoAmt'].mean():.2f}), whereas older cats and low-photo listings shift toward "
            f"slower adoption (Slow mean Age = {slow_df['Age'].mean():.2f} mo).{clip_note} "
            f"Substantial overlap between the two classes explains why a non-linear ensemble combining "
            f"all 14 features is needed rather than a simple linear boundary."
        )

    return (
        f"This scatter plot displays **{NUMERIC_UNITS[x_col]}** versus **{NUMERIC_UNITS[y_col]}** "
        f"colored by `AdoptedWithin30Days`, showing a very weak linear relationship (`r = {corr_val:.2f}`). "
        f"Fast-adopted listings average {x_col} = {fast_df[x_col].mean():.2f} and {y_col} = "
        f"{fast_df[y_col].mean():.2f}, compared with {x_col} = {slow_df[x_col].mean():.2f} and "
        f"{y_col} = {slow_df[y_col].mean():.2f} for slow/unadopted listings.{clip_note} "
        f"Because the two target classes overlap across most numeric pairs, combining numeric and "
        f"categorical attributes helps the classifier separate adoption outcomes."
    )


def _hist_explanation(df: pd.DataFrame, col: str, clip_outliers: bool) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the histogram."""
    s = df[col]
    mean_v, med_v, max_v, skew_v = s.mean(), s.median(), s.max(), s.skew()
    p99 = s.quantile(0.99)
    clip_note = (
        f" (zoomed to the 99th percentile <= {p99:.0f}; true max = {max_v:.0f})"
        if clip_outliers
        else f" (full range up to max = {max_v:.0f})"
    )

    if col == "Age":
        pct_kitten = (s <= 6).mean() * 100
        return (
            f"This histogram shows the distribution of **Cat Age in months**{clip_note}. "
            f"The distribution is strongly right-skewed (`skewness = {skew_v:.2f}`): the median age is "
            f"only **{med_v:.0f} months** and **{pct_kitten:.1f}%** of all listings are kittens (0–6 months), "
            f"while a long tail of adult and senior cats pulls the mean up to **{mean_v:.2f} months** "
            f"(max = {max_v:.0f} months). For classification, this heavy skew means distance-based models "
            f"can be distorted by extreme ages, whereas tree-based splits handle skewed distributions naturally."
        )
    if col == "Fee":
        pct_free = (s == 0).mean() * 100
        return (
            f"This histogram shows the distribution of **Adoption Fee (MYR)**{clip_note}. "
            f"Fees are zero-inflated and heavily right-skewed (`skewness = {skew_v:.2f}`): **{pct_free:.1f}%** "
            f"of cat listings are free (`Fee = 0`, median = {med_v:.0f}), while paid listings pull the mean "
            f"to **{mean_v:.2f}** (max = {max_v:.0f}). This makes `Fee` behave largely as a free-vs-paid "
            f"indicator plus a tier signal for pedigreed or medically vetted cats."
        )
    if col == "PhotoAmt":
        pct_zero = (s == 0).mean() * 100
        return (
            f"This histogram shows the distribution of **Number of Listing Photos**{clip_note}. "
            f"Most listings include 1 to 5 photos (median = **{med_v:.0f}**, mean = **{mean_v:.2f}**, "
            f"`skewness = {skew_v:.2f}`), while **{pct_zero:.1f}%** have zero photos and a few reach "
            f"{max_v:.0f} photos. Listing richness varies widely across rescues and directly influences "
            f"how quickly adopters engage with a cat's profile."
        )
    return (
        f"This histogram displays the distribution of **{NUMERIC_UNITS[col]}**{clip_note}. "
        f"The feature is right-skewed (`skewness = {skew_v:.2f}`) with a median of **{med_v:.0f}**, "
        f"mean of **{mean_v:.2f}**, and maximum of **{max_v:.0f}**. Such skewed count distributions "
        f"reinforce choosing a tree-based classifier (Random Forest) that is insensitive to heavy tails."
    )


def _boxplot_explanation(df: pd.DataFrame, col: str, clip_outliers: bool) -> str:
    """Return a concise 2–4 sentence data-grounded explanation for the class-comparison box plot."""
    fast_s = df.loc[df[TARGET_COL] == CLASS_FAST, col]
    slow_s = df.loc[df[TARGET_COL] == CLASS_SLOW, col]
    f_med, s_med = fast_s.median(), slow_s.median()
    f_iqr = fast_s.quantile(0.75) - fast_s.quantile(0.25)
    s_iqr = slow_s.quantile(0.75) - slow_s.quantile(0.25)
    f_mean, s_mean = fast_s.mean(), slow_s.mean()
    max_v = df[col].max()
    p99 = df[col].quantile(0.99)

    zoom_text = (
        f" The y-axis is capped at the 99th percentile ({p99:.0f}) so medians and interquartile ranges "
        f"remain legible (true max = {max_v:.0f})."
        if clip_outliers
        else f" All extreme outliers up to {max_v:.0f} are displayed."
    )

    if col == "Age":
        return (
            f"This box plot compares **Age (months)** between fast-adopted and slow/unadopted cats.{zoom_text} "
            f"Fast-adopted cats are noticeably younger and tighter in spread (median = **{f_med:.0f} mo**, "
            f"IQR = {f_iqr:.0f} mo, mean = {f_mean:.2f} mo) than slow/unadopted cats (median = **{s_med:.0f} mo**, "
            f"IQR = {s_iqr:.0f} mo, mean = {s_mean:.2f} mo). Because age shifts both the median and upper "
            f"quartile between classes, `Age` is one of the strongest predictors for the classification task."
        )
    if col == "PhotoAmt":
        return (
            f"This box plot compares **Listing Photo Count** across the two adoption classes.{zoom_text} "
            f"Fast-adopted listings have a slightly higher spread and mean (median = **{f_med:.0f}**, "
            f"mean = **{f_mean:.2f}**, IQR = {f_iqr:.0f}) than slow/unadopted listings (median = **{s_med:.0f}**, "
            f"mean = **{s_mean:.2f}**, IQR = {s_iqr:.0f}). Even moderate differences in photo completeness "
            f"provide strong non-linear split signals in Random Forest trees (ranked #1 in Feature Importance)."
        )
    return (
        f"This box plot compares **{NUMERIC_UNITS[col]}** across `{CLASS_FAST}` and `{CLASS_SLOW}`.{zoom_text} "
        f"Fast-adopted cats have median **{f_med:.0f}** (mean = {f_mean:.2f}, IQR = {f_iqr:.0f}), compared "
        f"with median **{s_med:.0f}** (mean = {s_mean:.2f}, IQR = {s_iqr:.0f}) for slow/unadopted cats. "
        f"Heavy overlap in medians indicates that `{col}` contributes primarily through interactions with "
        f"age, photo count, breed, and medical status rather than acting as a standalone separator."
    )


# ---------------------------------------------------------------------------
# Load Data & Single Source of Truth for Cached Evaluation Metrics
# ---------------------------------------------------------------------------
df = load_data(str(DATA_PATH))
eval_results = train_and_evaluate(str(DATA_PATH))

model_pipeline: Pipeline = eval_results["pipeline"]
test_acc: float = eval_results["accuracy"]
test_err: float = eval_results["error_rate"]
majority_base: float = eval_results["baseline"]
baseline_lift_pp: float = eval_results["baseline_lift_pp"]

if "active_step" not in st.session_state or st.session_state["active_step"] not in STEPS:
    st.session_state["active_step"] = STEPS[0]
active_step: str = st.session_state["active_step"]
active_idx: int = STEPS.index(active_step)

# ---------------------------------------------------------------------------
# Sidebar — Compact Persistent Model Summary & Live Step Tracker
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Cat Adoption Classifier")
    st.caption("PetFinder.my · Programming for Data Science")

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

    st.markdown("**Workflow Progress**")
    tracker_lines = []
    for idx, step_name in enumerate(STEPS):
        if idx == active_idx:
            tracker_lines.append(f"{idx + 1}. **{step_name}** *(Current)*")
        else:
            tracker_lines.append(f"{idx + 1}. {step_name}")
    st.markdown("\n".join(tracker_lines))
    st.caption(
        "All imputers and encoders fit strictly on `X_train` inside one scikit-learn `Pipeline`."
    )

# ---------------------------------------------------------------------------
# Main Header & Interactive Top Step Bar (Synced with Bottom Navigation)
# ---------------------------------------------------------------------------
st.title("PetFinder.my Cat Adoption Speed Classification")
st.markdown(
    "A leakage-free machine learning workflow predicting whether a rescued cat "
    "listing is adopted within 30 days on **PetFinder.my**."
)
st.caption(
    f"{df.shape[0]:,} cats · {len(FEATURE_COLS)} predictors (5 numeric, 9 categorical) · "
    f"80/20 stratified split"
)

top_nav_cols = st.columns(STEP_COL_WEIGHTS, gap="small")
for idx, (col, step_name) in enumerate(zip(top_nav_cols, STEPS)):
    with col:
        st.button(
            f"{idx + 1}. {step_name}",
            key=f"top_nav_{idx}",
            type="primary" if step_name == active_step else "secondary",
            width="stretch",
            on_click=_set_step,
            args=(step_name,),
        )

st.divider()

# ===========================================================================
# STEP 1 - OVERVIEW
# ===========================================================================
if active_step == "Overview":
    st.header("PetFinder.my Adoption Prediction — Cat Subset")
    st.markdown(
        f"**Dataset Source:** [PetFinder.my Adoption Prediction (Kaggle)]({SOURCE_URL})"
    )

    # Surface 4 clean KPI metrics immediately at top of Overview
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows (Listings)", f"{df.shape[0]:,}")
    m2.metric("Columns", f"{df.shape[1]}")
    m3.metric("Predictors", f"{len(FEATURE_COLS)}")
    m4.metric("Literal NaNs", f"{int(df.isna().sum().sum())}")

    ctx_col, struct_col = st.columns([1.15, 1])
    with ctx_col:
        st.subheader("Why This Problem Matters Today")
        st.markdown(
            """
Animal shelters and rescue groups operate under tight kennel space, funding, and volunteer capacity.
When cats remain unadopted beyond 30 days, shelter crowding rises, veterinary costs accumulate,
and fewer stray or abandoned animals can be rescued.

Predicting adoption speed helps **animal shelters, rescue volunteers, and online adoption platforms**
spot cats at higher risk of long stays early—so teams can target high-leverage support such as better
photos, updated vaccination/sterilization records, and featured promotions for older cats.
"""
        )

    with struct_col:
        with st.container(border=True):
            st.markdown("**Rows, Target & Predictors**")
            st.markdown(
                """
- **Row unit:** One individual cat or cat-group adoption listing on PetFinder.my in Malaysia
  (filtered to cats via `Type == 2`).
- **Binary Target (`AdoptedWithin30Days`):**
  - `Fast (<=30 Days)` (`AdoptionSpeed` in `{0, 1, 2}`)
  - `Slow / Not Adopted (>30 Days)` (`AdoptionSpeed` in `{3, 4}`)
  - *(Original `AdoptionSpeed` dropped to prevent target leakage.)*
- **5 Numeric Predictors:** `Age` (months), `Fee` (MYR), `PhotoAmt`, `VideoAmt`, `Quantity`
- **9 Categorical Predictors:** `Breed1` (Top 8 + `"Other"`), `Color1` (7 colors),
  `Gender`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`
"""
            )

    st.subheader("Interactive Data Preview (First 20 Rows)")
    st.dataframe(df.head(20), width="stretch")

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
        st.dataframe(schema_df, width="stretch", hide_index=True)

    with desc_col:
        st.subheader("Numeric Summary Statistics (`describe()`)")
        st.dataframe(df[NUMERIC_COLS].describe().round(2), width="stretch")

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
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        short_x = [CLASS_SHORT_LABELS[c] for c in CLASS_ORDER]
        bars = ax.bar(
            short_x,
            target_counts.values,
            color=[CLASS_PALETTE[c] for c in CLASS_ORDER],
            width=0.50,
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
# STEP 2 - VISUALIZATIONS
# ===========================================================================
elif active_step == "Visualizations":
    st.header("Exploratory Data Visualization")
    st.markdown(
        "Compare numeric relationships, skewness, and target-class separation across all three "
        "chart types using the interactive controls below."
    )

    # --- Chart 1: Scatter Plot ---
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
        plot_df = df[[scatter_x, scatter_y, TARGET_COL]].copy()
        if scatter_clip:
            x_cap = plot_df[scatter_x].quantile(0.99)
            y_cap = plot_df[scatter_y].quantile(0.99)
            plot_df = plot_df[
                (plot_df[scatter_x] <= x_cap) & (plot_df[scatter_y] <= y_cap)
            ]

        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        sns.scatterplot(
            data=plot_df,
            x=scatter_x,
            y=scatter_y,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            alpha=0.45,
            s=30,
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
            st.markdown(_scatter_explanation(df, scatter_x, scatter_y, scatter_clip))
            st.caption(
                f"True dataset max — Age: {df['Age'].max()} mo · Fee: {df['Fee'].max()} MYR · "
                f"PhotoAmt: {df['PhotoAmt'].max()} · VideoAmt: {df['VideoAmt'].max()} · Quantity: {df['Quantity'].max()}"
            )

    st.divider()

    # --- Chart 2: Histogram ---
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
        hist_series = df[hist_col]
        if hist_clip:
            p99_val = hist_series.quantile(0.99)
            plot_series = hist_series[hist_series <= p99_val]
        else:
            plot_series = hist_series

        fig, ax = plt.subplots(figsize=(7.6, 4.2))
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
            st.markdown(_hist_explanation(df, hist_col, hist_clip))

    st.divider()

    # --- Chart 3: Box Plot Comparing Target Classes ---
    st.subheader("3. Box Plot — Numeric Spread Across Target Classes")
    b_ctrl1, b_ctrl2 = st.columns([1.1, 2.2], vertical_alignment="bottom")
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
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        sns.boxplot(
            data=df,
            x=TARGET_COL,
            y=box_col,
            order=CLASS_ORDER,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            legend=False,
            width=0.46,
            linewidth=1.1,
            fliersize=3,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([CLASS_SHORT_LABELS[c] for c in CLASS_ORDER])
        if box_clip:
            y_upper = df[box_col].quantile(0.99)
            ax.set_ylim(-0.05 * max(y_upper, 1), y_upper * 1.08)
        suffix = " (<= 99th Pct)" if box_clip else " (Full Range)"
        ax.set_title(f"{NUMERIC_UNITS[box_col]} by Adoption Outcome{suffix}")
        ax.set_xlabel("Adoption Outcome (AdoptedWithin30Days)")
        ax.set_ylabel(NUMERIC_UNITS[box_col])
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with b_text_col:
        fast_box = df.loc[df[TARGET_COL] == CLASS_FAST, box_col]
        slow_box = df.loc[df[TARGET_COL] == CLASS_SLOW, box_col]
        with st.container(border=True):
            st.markdown("**Key Observations**")
            st.markdown(_boxplot_explanation(df, box_col, box_clip))
            st.caption(
                f"Fast median: {fast_box.median():.0f} (IQR {fast_box.quantile(0.75) - fast_box.quantile(0.25):.0f}) · "
                f"Slow median: {slow_box.median():.0f} (IQR {slow_box.quantile(0.75) - slow_box.quantile(0.25):.0f})"
            )

    _render_step_footer(1)

# ===========================================================================
# STEP 3 - PRE-PROCESSING
# ===========================================================================
elif active_step == "Pre-processing":
    st.header("Data Pre-processing & Leakage Safeguards")
    with st.container(border=True):
        st.markdown(
            f"**Data Leakage Prevention:** Tables and charts below explore the dataset to justify "
            f"each preprocessing choice without leaking test statistics. During modeling (Steps 4–6), "
            f"all fitted transformers (`SimpleImputer` and `OneHotEncoder`) live inside a single "
            f"scikit-learn `Pipeline` fitted **strictly on `X_train` ({eval_results['train_rows']:,} rows)** "
            f"and applied unchanged to `X_test` and live user inputs."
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
            "Pre-processing Action": ["Preserved as valid category"] * len(uncertain_cols),
        }
    )

    aud_c1, aud_c2 = st.columns([1.3, 1])
    with aud_c1:
        st.markdown("**Columns Containing Semantic Uncertainty (`\"Not Sure\"`)**")
        st.dataframe(audit_highlight_df, width="stretch", hide_index=True)
        st.caption(
            f"All remaining {len(df.columns) - len(uncertain_cols)} columns have 0 literal NaNs, "
            f"0 `'Not Specified'`, and 0 `'Not Sure'` entries (dataset total: {nan_total} NaN, "
            f"{not_spec_total} `'Not Specified'`, {int(not_sure_series.sum()):,} `'Not Sure'`)."
        )
    with aud_c2:
        with st.container(border=True):
            st.markdown("**Before vs. After Justification**")
            st.markdown(
                """
- **Before:** `0` literal `NaN` values, but `1,975` explicit **`"Not Sure"`** cells in
  `Sterilized` (`10.17%`), `Vaccinated` (`9.63%`), and `Dewormed` (`8.98%`).
- **After:** We **preserve `"Not Sure"` as a meaningful category** rather than imputing it
  with `"Yes"`/`"No"`, because unverified medical status carries real adoption signal.
- **Inference Guard:** `SimpleImputer` (median for numeric, most-frequent for categorical)
  remains active inside the training-fitted `Pipeline` to handle any future missing inputs safely.
"""
            )

    st.divider()

    # --- Technique 2: Correlation Analysis & Heatmap ---
    st.subheader("2. Correlation Analysis & Heatmap (Numeric Predictors)")
    corr_matrix = df[NUMERIC_COLS].corr()
    mask_upper = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    corr_c1, corr_c2 = st.columns([1.35, 1])
    with corr_c1:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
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
  `|r| >= 0.70`), so all 5 numeric variables are kept intact and PCA is unnecessary.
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
- **After (Fixed Veterinary Life Stages):** Reveals a sharp adoption drop after 6 months
  (`60.70%` fast adoption for Kittens vs. `39.82%` for Juniors and `29.17%` for Seniors).
- **Zero-Leakage Safety:** Fixed domain boundaries (`6`, `12`, `84` months) learn nothing from
  the test set. For modeling, we retain continuous `Age` so Random Forest trees can learn exact
  month-level thresholds automatically.
"""
        )
        st.dataframe(stage_df, width="stretch", hide_index=True)

    with disc_c2:
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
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
and `Age` `0–212`), our chosen classifier in the **Model** step is **`RandomForestClassifier`**.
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
elif active_step == "Feature Importance":
    st.header("Feature Importance & Feature Selection (Training Set Only)")
    st.markdown(
        "**Method:** Random Forest Gini Feature Importance (`feature_importances_`, `random_state=42`), "
        "computed strictly on `X_train, y_train`. Because our data mixes 5 skewed numeric variables with "
        "9 nominal categorical variables (38 one-hot columns), Random Forest evaluates all 14 predictors "
        "jointly while capturing non-linear thresholds and interactions; one-hot importances are summed "
        "back to each original feature."
    )

    agg_fi_df: pd.DataFrame = eval_results["agg_fi_df"]
    encoded_fi_df: pd.DataFrame = eval_results["encoded_fi_df"]

    fi_col1, fi_col2 = st.columns([1.4, 1])
    with fi_col1:
        st.subheader("Aggregated Importance (14 Predictors)")
        fig, ax = plt.subplots(figsize=(7.2, 4.9))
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
        st.dataframe(display_fi, width="stretch", hide_index=True, height=490)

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
elif active_step == "Model":
    st.header("Classification Model — Random Forest Pipeline")

    mod_col, perf_col = st.columns([1.35, 1])
    with mod_col:
        st.subheader("Model Choice & Pipeline Summary")
        st.markdown(
            f"""
- **Train/Test Split:** Stratified **80/20** split (`random_state=42`) — **{eval_results['train_rows']:,}**
  training listings / **{eval_results['test_rows']:,}** held-out test listings preserving the `54.92% / 45.08%` class ratio.
- **Why Random Forest (`RandomForestClassifier`, 200 trees) over `kNN`:**
  1. **Mixed Data Types:** Handles 5 numeric features and 38 one-hot categorical indicators cleanly without high-dimensional distance distortion.
  2. **Scale Invariance:** Aligns with our **Pre-processing Scale Check**—no feature scaling is required (unlike distance-based `kNN`).
  3. **Outlier Robustness:** Extreme right-skewed values (`Age = 212`, `Fee = 800`) do not warp tree split thresholds.
  4. **Interpretability:** Exposes training-set feature importances and ensemble probabilities for shelter staff.
- **Leakage-Free Pipeline Flow (fitted on `X_train` only):**
  `Numeric (Median Imputer)` + `Categorical (Mode Imputer → OneHotEncoder)` → `RandomForestClassifier(200 trees)`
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
            st.subheader("Held-Out Test Performance")
            p_m1, p_m2 = st.columns(2)
            p_m1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
            p_m2.metric("Test Error Rate", f"{test_err * 100:.2f}%")
            st.metric(
                "Majority-Class Baseline",
                f"{majority_base * 100:.2f}%",
                delta=f"+{baseline_lift_pp:.2f} pp improvement",
            )
            st.markdown(
                f"Evaluated on **{eval_results['test_rows']:,} unseen cat listings**, the pipeline beats "
                f"always-predict-majority (`{majority_base * 100:.2f}%`) by **+{baseline_lift_pp:.2f} pp**. "
                f"Because adoption also depends on unmeasured cues (photo quality, description tone, shelter traffic), "
                f"~61% accuracy is an honest, leakage-free tabular result."
            )

    st.divider()

    cm_col, rep_col = st.columns([1.05, 1.25])
    with cm_col:
        st.subheader(f"Confusion Matrix (Test Set, n = {eval_results['test_rows']:,})")
        cm_plot_df = eval_results["cm_df"].rename(
            index=CLASS_SHORT_LABELS, columns=CLASS_SHORT_LABELS
        )
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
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
# STEP 6 - PREDICTION
# ===========================================================================
elif active_step == "Prediction":
    st.header("Live Adoption Speed Prediction")
    st.markdown(
        "Configure a cat listing below and submit to run the exact training-fitted scikit-learn `Pipeline`."
    )

    pred_form_col, pred_res_col = st.columns([1.85, 1.15])

    def _ordered_options(col_name: str) -> List[str]:
        return df[col_name].value_counts().index.tolist()

    with pred_form_col:
        with st.form("cat_prediction_form"):
            # Group 1: Cat Profile (6 fields -> 2 complete rows x 3 columns)
            st.markdown("**Cat Profile**")
            p_r1_c1, p_r1_c2, p_r1_c3 = st.columns(3)
            with p_r1_c1:
                age_input = st.slider(
                    "Age (months)",
                    min_value=0,
                    max_value=212,
                    value=int(df["Age"].median()),
                    help="Cat age in months (dataset median = 3 months).",
                )
            with p_r1_c2:
                breed_input = st.selectbox(
                    "Primary Breed (Breed1)",
                    options=_ordered_options("Breed1"),
                    index=0,
                )
            with p_r1_c3:
                color_input = st.selectbox(
                    "Primary Color (Color1)",
                    options=_ordered_options("Color1"),
                    index=0,
                )

            p_r2_c1, p_r2_c2, p_r2_c3 = st.columns(3)
            with p_r2_c1:
                gender_input = st.selectbox(
                    "Gender",
                    options=_ordered_options("Gender"),
                    index=0,
                )
            with p_r2_c2:
                maturity_input = st.selectbox(
                    "Maturity Size",
                    options=_ordered_options("MaturitySize"),
                    index=0,
                )
            with p_r2_c3:
                fur_input = st.selectbox(
                    "Fur Length",
                    options=_ordered_options("FurLength"),
                    index=0,
                )

            st.divider()

            # Group 2: Listing & Media (4 fields -> 2 complete rows x 2 columns)
            st.markdown("**Listing & Media**")
            l_r1_c1, l_r1_c2 = st.columns(2)
            with l_r1_c1:
                photo_input = st.slider(
                    "Number of Photos (PhotoAmt)",
                    min_value=0,
                    max_value=30,
                    value=int(df["PhotoAmt"].median()),
                    help="Number of listing photos uploaded (dataset median = 3).",
                )
            with l_r1_c2:
                video_input = st.slider(
                    "Number of Videos (VideoAmt)",
                    min_value=0,
                    max_value=6,
                    value=int(df["VideoAmt"].median()),
                    help="Number of listing videos uploaded (median = 0).",
                )

            l_r2_c1, l_r2_c2 = st.columns(2)
            with l_r2_c1:
                fee_input = st.number_input(
                    "Adoption Fee (MYR)",
                    min_value=0,
                    max_value=800,
                    value=int(df["Fee"].median()),
                    step=10,
                    help="Adoption fee in Malaysian Ringgit (0 = free adoption).",
                )
            with l_r2_c2:
                quantity_input = st.slider(
                    "Cats in Listing (Quantity)",
                    min_value=1,
                    max_value=20,
                    value=int(df["Quantity"].median()),
                    help="Number of cats represented in the listing (median = 1).",
                )

            st.divider()

            # Group 3: Medical & Health Status (4 fields -> 2 complete rows x 2 columns)
            st.markdown("**Medical & Health Status**")
            m_r1_c1, m_r1_c2 = st.columns(2)
            with m_r1_c1:
                vaccinated_input = st.selectbox(
                    "Vaccinated",
                    options=_ordered_options("Vaccinated"),
                    index=0,
                )
            with m_r1_c2:
                dewormed_input = st.selectbox(
                    "Dewormed",
                    options=_ordered_options("Dewormed"),
                    index=0,
                )

            m_r2_c1, m_r2_c2 = st.columns(2)
            with m_r2_c1:
                sterilized_input = st.selectbox(
                    "Sterilized",
                    options=_ordered_options("Sterilized"),
                    index=0,
                )
            with m_r2_c2:
                health_input = st.selectbox(
                    "Health Condition",
                    options=_ordered_options("Health"),
                    index=0,
                )

            submitted = st.form_submit_button(
                "Predict Adoption Speed",
                type="primary",
                width="stretch",
            )

    with pred_res_col:
        with st.container(border=True):
            st.markdown("**Model Reliability**")
            rel_c1, rel_c2 = st.columns(2)
            rel_c1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
            rel_c2.metric("Test Error Rate", f"{test_err * 100:.2f}%")
            st.caption(
                f"Random Forest (200 trees) on {eval_results['test_rows']:,} held-out test listings "
                f"(baseline: {majority_base * 100:.2f}%, +{baseline_lift_pp:.2f} pp)."
            )

        with st.container(border=True):
            st.markdown("**Prediction Result**")

            if submitted:
                user_input_df = pd.DataFrame(
                    [
                        {
                            "Age": age_input,
                            "Fee": fee_input,
                            "PhotoAmt": photo_input,
                            "VideoAmt": video_input,
                            "Quantity": quantity_input,
                            "Breed1": breed_input,
                            "Color1": color_input,
                            "Gender": gender_input,
                            "MaturitySize": maturity_input,
                            "FurLength": fur_input,
                            "Vaccinated": vaccinated_input,
                            "Dewormed": dewormed_input,
                            "Sterilized": sterilized_input,
                            "Health": health_input,
                        }
                    ]
                )[FEATURE_COLS]

                # Pass directly into the exact same training-fitted Pipeline
                pred_label = str(model_pipeline.predict(user_input_df)[0])
                pred_probs = model_pipeline.predict_proba(user_input_df)[0]
                pipeline_classes = list(model_pipeline.classes_)
                prob_map = {
                    cls_name: float(prob)
                    for cls_name, prob in zip(pipeline_classes, pred_probs)
                }

                if pred_label == CLASS_FAST:
                    st.success(f"**Predicted Class:** {pred_label}")
                else:
                    st.warning(f"**Predicted Class:** {pred_label}")

                fig, ax = plt.subplots(figsize=(4.8, 2.3))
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
                    "Your 1-row input passed through the exact training-fitted `ColumnTransformer` "
                    "(`SimpleImputer` + `OneHotEncoder`) inside `model_pipeline`."
                )
            else:
                st.markdown(
                    "Adjust the cat listing attributes on the left and click **Predict Adoption Speed** "
                    "to view the predicted class and probability breakdown."
                )

    _render_step_footer(5)

# Execute zero-height scroll-to-top once whenever a step transition occurred
_run_pending_scroll_to_top()
