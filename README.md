# Cat Adoption Speed Classification — PetFinder.my Streamlit App

**Author:** Tonay Çulha  
**Student Number:** `0515230005`  
**Course:** Programming for Data Science — Classification App with Streamlit  
**Live Deployed App:** https://cat-adoption-0515230005.streamlit.app  
**GitHub Repository:** https://github.com/tonayculha/pds-streamlit-0515230005

---

## 1. Project Overview & Real-World Relevance

Animal shelters, foster networks, and volunteer rescue organizations continuously operate under tight kennel capacity and limited veterinary budgets. When cats remain unadopted for more than 30 days, shelter overcrowding increases, care costs accumulate, and fewer stray or abandoned animals can be rescued.

This interactive Streamlit application walks through a complete, **leakage-free binary classification workflow** predicting **`AdoptedWithin30Days`** (`"Fast (<=30 Days)"` vs. `"Slow / Not Adopted (>30 Days)"`) across **6,861 rescued cat listings** from Malaysia's leading pet adoption platform, PetFinder.my. Shelters, rescue volunteers, and adoption platforms can use these insights and live predictions to spot cats at higher risk of long stays and target practical interventions—such as uploading additional photos, clarifying vaccination/sterilization records, or promoting older cats in adoption campaigns.

### Application Structure (6 Guided Pages + Minimal Sidebar)
- **Top Navigation & Compact Inspector Sidebar:** Native sticky top navigation bar (`st.navigation(..., position="top")`) linking all 6 pages (`Overview`, `Visualizations`, `Pre-processing`, `Feature Importance`, `Model`, `Prediction`), synchronized with bottom `Previous` / `Next` controls (`st.switch_page`). The compact inspector sidebar displays dynamic workflow progress (`Step X of 6`), live Model Performance (`Test Accuracy`, `Test Error Rate`, baseline lift), Pipeline Specs, and repository/dataset links.
- **Step 1 — Overview:** Problem relevance, source citation, row/target/predictor definitions, top KPI strip, interactive data preview, schema/dtypes, `describe()` summary, and class balance table + bar chart.
- **Step 2 — Visualizations:** Three isolated `@st.fragment` interactive charts—Scatter Plot, Histogram, and Class-Comparison Box Plot—each paired with dynamic 2–4 sentence data-grounded observations.
- **Step 3 — Pre-processing:** Missing-value and `"Not Sure"` medical-uncertainty audit, lower-triangle numeric Pearson correlation heatmap, aligned Before-vs-After `OneHotEncoder` preview, fixed veterinary life-stage `Age` discretization, mandatory **Scale Check & Normalization Decision**, and Data Leakage Safeguards.
- **Step 4 — Feature Importance:** Training-set-only Random Forest Gini importances (horizontal bar chart + sorted table + Top-15 one-hot expander), domain interpretation, honest Full-14 vs. Top-8 feature selection comparison, and rationale for not applying PCA.
- **Step 5 — Model:** Leakage-free `Pipeline` architecture, Random Forest vs. kNN rationale, held-out Test Accuracy & Test Error Rate beside the model summary, Confusion Matrix heatmap, and Classification Report.
- **Step 6 — Prediction:** Isolated `@st.fragment` prediction workspace featuring 3 one-click Quick Presets (*Young Kitten*, *Senior · 0 Photos*, *Reset Defaults*), a compact 14-feature `st.form`, instant live prediction + class probability chart at the top right, and a persistent **Model Reliability** strip directly beneath it.

---

## 2. Dataset Description & Modeling Summary

- **Original Source:** [PetFinder.my Adoption Prediction (Kaggle Competition)](https://www.kaggle.com/c/petfinder-adoption-prediction) by PetFinder.my.
- **Prepared Dataset (`data/petfinder_cats.csv`):** Reproducibly generated from the raw Kaggle CSVs via `prepare_data.py` by filtering exclusively to cats (`Type == 2`), mapping integer codes to human-readable labels, grouping rare `Breed1` values outside the top 8 into `"Other"`, and removing identifier, constant, free-text, and leakage columns (`PetID`, `RescuerID`, `Name`, `Description`, `Type`, `Breed2`, `Color2`, `Color3`, `State`, and the original `AdoptionSpeed`).
- **Dimensions:** `6,861 rows × 15 columns` (5 numeric predictors + 9 categorical predictors + 1 binary target).
  - **Numeric predictors (5):** `Age` (months), `Fee` (MYR), `PhotoAmt`, `VideoAmt`, `Quantity`.
  - **Categorical predictors (9):** `Breed1`, `Color1`, `Gender`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`.
  - **Target (`AdoptedWithin30Days`):**
    - `Fast (<=30 Days)` (`AdoptionSpeed` in `{0, 1, 2}`): **3,768 listings (54.92%)**
    - `Slow / Not Adopted (>30 Days)` (`AdoptionSpeed` in `{3, 4}`): **3,093 listings (45.08%)**
- **Data Quality:** `0` literal `NaN` values; semantic uncertainty appears as `"Not Sure"` in `Sterilized` (`10.17%`), `Vaccinated` (`9.63%`), and `Dewormed` (`8.98%`).

### Leakage-Free Modeling Results
- **Split:** Stratified 80/20 split (`random_state=42`) → `5,488` train / `1,373` test listings.
- **Pipeline:** `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`) + `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`, fitted **strictly on `X_train, y_train`** (no scaling needed for tree-based models, per Step 3 Scale Check).
- **Majority-Class Baseline:** `54.92%`
- **Live Deployed App (Streamlit Community Cloud, latest `scikit-learn`):**
  - **Test Accuracy:** **`61.25%`** (`+6.33` percentage points over majority baseline)
  - **Test Error Rate (`1 - accuracy`):** **`38.75%`**
- **Local Verification (`scikit-learn 1.6.1` on Python 3.9):** **`60.74%`** Test Accuracy / **`39.26%`** Test Error Rate (`+5.82` pp over baseline; the 7-row difference out of 1,373 test listings reflects minor `RandomForestClassifier` internal differences across `scikit-learn` releases).
- **Top Training-Set Predictors:** `PhotoAmt` (`19.58%`) and `Age` (`18.84%`) jointly account for `38.4%` of aggregated Random Forest feature importance.

---

## 3. Repository Structure

```text
pds-streamlit-0515230005/
├── .streamlit/
│   └── config.toml            # HearthCode Ember Light theme configuration
├── app.py                     # Main 6-step Streamlit classification application
├── prepare_data.py            # Reproducible script used to generate data/petfinder_cats.csv
├── data/
│   └── petfinder_cats.csv     # Clean cat-only dataset (6,861 rows x 15 columns)
├── requirements.txt           # Pinned/compatible dependencies for local & Streamlit Cloud runs
├── .gitignore                 # Excludes .venv/, raw_data/, caches, and local PDFs
└── README.md                  # Project documentation, references, and AI Use Statement
```

---

## 4. How to Run Locally

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/tonayculha/pds-streamlit-0515230005.git
   cd pds-streamlit-0515230005
   ```

2. **Create and activate a Python virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   *(On Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   The app will open in your browser at `http://localhost:8501`.

---

## 5. References

1. **Dataset:** PetFinder.my (2019). *PetFinder.my Adoption Prediction* [Dataset]. Kaggle. Available at: https://www.kaggle.com/c/petfinder-adoption-prediction (used for academic, non-commercial coursework in accordance with competition/dataset rules).
2. **Scikit-learn:** Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*, JMLR 12, pp. 2825–2830. Official documentation for `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, and `RandomForestClassifier`: https://scikit-learn.org/stable/
3. **Streamlit:** Streamlit Inc. *Streamlit Documentation* (`st.navigation`, `st.Page`, `st.switch_page`, `st.sidebar`, `st.columns`, `st.container`, `st.form`, `st.fragment`, `st.cache_data`, `st.cache_resource`, `AppTest`): https://docs.streamlit.io/
4. **Pandas:** The pandas development team. *pandas Documentation*: https://pandas.pydata.org/docs/
5. **Matplotlib:** Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering, 9(3), 90–95. Official documentation: https://matplotlib.org/stable/
6. **Seaborn:** Waskom, M. L. (2021). *seaborn: statistical data visualization*, Journal of Open Source Software, 6(60), 3021. Official documentation: https://seaborn.pydata.org/

---

## 6. AI Use Statement

In accordance with the course Academic Integrity Policy, the use of generative AI tools during this project is transparently declared below:

- **AI Tools Used:** Google Gemini / Antigravity coding assistant.
- **Parts Assisted:**
  - Drafting the reproducible raw-to-clean data preparation script (`prepare_data.py`).
  - Scaffolding and iteratively refining the 6-page Streamlit application (`app.py`), native top navigation (`st.navigation(..., position="top")`), compact Model Summary inspector sidebar, elevated HearthCode Ember Light card styling and pure-CSS SVG mascot, `@st.fragment` chart/prediction isolation, theme config (`.streamlit/config.toml`), and interactive `st.form` prediction workspace.
  - Generating Matplotlib/Seaborn visualization templates and automated `streamlit.testing.v1.AppTest` verification scripts.
  - Organizing `README.md` structure and `.gitignore` rules.
- **How the Student Checked & Validated All Outputs:**
  - Directly verified raw CSV row counts, cat subset filtering (`6,861` rows), breed/color mappings, class balance (`54.92%` vs. `45.08%`), and `"Not Sure"` uncertainty counts in the terminal before building the app.
  - Audited the scikit-learn `Pipeline` and `train_test_split` order to ensure every data-dependent transformation (`SimpleImputer`, `OneHotEncoder`, and `RandomForestClassifier` feature importances) is fitted strictly on `X_train, y_train` with zero data leakage.
  - Executed automated headless `AppTest` checks covering all 6 pages (`st.navigation` + bottom `st.switch_page` navigation), Step 2 isolated fragment controls, and Step 6 Quick Preset + custom form predictions to confirm zero runtime exceptions, zero Streamlit errors, and zero deprecation warnings.
  - Reviewed all code, explanations, and interpretations to ensure full personal understanding and verified the live UI locally via `streamlit run app.py` and online on Streamlit Community Cloud.
