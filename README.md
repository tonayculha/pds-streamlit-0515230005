# Cat Adoption Speed Classification — PetFinder.my Streamlit App

**Author:** Tonay Çulha  
**Student Number:** `0515230005`  
**Course:** Programming for Data Science — Classification App with Streamlit  
**Live Deployed App:** `[ADD_DEPLOYED_STREAMLIT_URL_HERE]` *(e.g., `https://pds-streamlit-0515230005.streamlit.app`)*

---

## 1. Project Overview & Real-World Relevance

Animal shelters, foster networks, and volunteer rescue organizations continuously operate under tight kennel capacity and limited veterinary budgets. When cats remain unadopted for more than 30 days, shelter overcrowding increases, care costs accumulate, and fewer stray or abandoned animals can be rescued.

This interactive Streamlit application walks through a complete, **leakage-free binary classification workflow** predicting **`AdoptedWithin30Days`** (`"Fast (<=30 Days)"` vs. `"Slow / Not Adopted (>30 Days)"`) across **6,861 rescued cat listings** from Malaysia's leading pet adoption platform, PetFinder.my. Shelters, rescue volunteers, and adoption platforms can use these insights and live predictions to spot cats at higher risk of long stays and target practical interventions—such as uploading additional photos, clarifying vaccination/sterilization records, or promoting older cats in adoption campaigns.

### Application Structure (6 Tabs + Persistent Sidebar)
- **Sidebar:** Project guide and a persistent **Model Performance Card** (Algorithm, 80/20 Stratified Split, Test Accuracy, Test Error Rate, Majority-Class Baseline).
- **Tab 1 — Data Overview:** Problem relevance, source citation, row/target/predictor definitions, interactive data preview, schema/dtypes, `describe()` summary, and class balance table + bar chart.
- **Tab 2 — Data Visualization:** Interactive Scatter Plot, Histogram, and Class-Comparison Box Plot, each paired with dynamic 2–4 sentence data-grounded interpretations.
- **Tab 3 — Data Pre-processing:** Missing-value and `"Not Sure"` medical-uncertainty audit, numeric Pearson correlation heatmap, Before-vs-After `OneHotEncoder` and fixed veterinary life-stage `Age` discretization, mandatory **Scale Check & Normalization Decision**, and Data Leakage Prevention notes.
- **Tab 4 — Feature Importance & Selection:** Training-set-only Random Forest Gini importances (table + bar chart + Top-15 one-hot expander), domain interpretation, honest Full-14 vs. Top-8 feature selection comparison, and rationale for not applying PCA.
- **Tab 5 — Classification Model:** Leakage-free `Pipeline` architecture, Random Forest vs. kNN rationale, held-out Test Accuracy & Test Error Rate beside the model summary, Confusion Matrix heatmap, and Classification Report.
- **Tab 6 — Make a Prediction:** Interactive 14-feature form passing user inputs directly into the exact training-fitted `Pipeline`, displaying the predicted class, class probabilities, and persistent test accuracy/error rate.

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
- **Pipeline:** `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`) + `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`, fitted **strictly on `X_train, y_train`** (no scaling needed for tree-based models, per Tab 3 Scale Check).
- **Majority-Class Baseline:** `54.92%`
- **Test Accuracy:** **`60.74%`** (`+5.82` percentage points over majority baseline)
- **Test Error Rate (`1 - accuracy`):** **`39.26%`**
- **Top Training-Set Predictors:** `PhotoAmt` (`19.58%`) and `Age` (`18.84%`) jointly account for `38.4%` of aggregated Random Forest feature importance.

---

## 3. Repository Structure

```text
pds-streamlit-0515230005/
├── app.py                     # Main 6-tab Streamlit classification application
├── prepare_data.py            # Reproducible script used to generate data/petfinder_cats.csv
├── data/
│   └── petfinder_cats.csv     # Clean cat-only dataset (6,861 rows x 15 columns)
├── requirements.txt           # Python dependencies for local & Streamlit Community Cloud runs
├── .gitignore                 # Excludes .venv/, raw_data/, caches, and local PDFs
└── README.md                  # Project documentation, references, and AI Use Statement
```

---

## 4. How to Run Locally

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/<your-username>/pds-streamlit-0515230005.git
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
3. **Streamlit:** Streamlit Inc. *Streamlit Documentation* (`st.tabs`, `st.sidebar`, `st.columns`, `st.form`, `st.cache_data`, `st.cache_resource`, `AppTest`): https://docs.streamlit.io/
4. **Pandas:** The pandas development team. *pandas Documentation*: https://pandas.pydata.org/docs/
5. **Matplotlib:** Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering, 9(3), 90–95. Official documentation: https://matplotlib.org/stable/
6. **Seaborn:** Waskom, M. L. (2021). *seaborn: statistical data visualization*, Journal of Open Source Software, 6(60), 3021. Official documentation: https://seaborn.pydata.org/

---

## 6. AI Use Statement

In accordance with the course Academic Integrity Policy, the use of generative AI tools during this project is transparently declared below:

- **AI Tools Used:** Google Gemini / Antigravity coding assistant.
- **Parts Assisted:**
  - Drafting the reproducible raw-to-clean data preparation script (`prepare_data.py`).
  - Scaffolding the multi-tab Streamlit application layout (`app.py`), persistent sidebar card, and interactive `st.form` prediction interface.
  - Generating Matplotlib/Seaborn visualization templates and automated `streamlit.testing.v1.AppTest` verification scripts.
  - Organizing `README.md` structure and `.gitignore` rules.
- **How the Student Checked & Validated All Outputs:**
  - Directly verified raw CSV row counts, cat subset filtering (`6,861` rows), breed/color mappings, class balance (`54.92%` vs. `45.08%`), and `"Not Sure"` uncertainty counts in the terminal before building the app.
  - Audited the scikit-learn `Pipeline` and `train_test_split` order to ensure every data-dependent transformation (`SimpleImputer`, `OneHotEncoder`, and `RandomForestClassifier` feature importances) is fitted strictly on `X_train, y_train` with zero data leakage.
  - Executed automated headless `AppTest` checks covering all 6 tabs, interactive Tab 2 chart selectors, and multiple Tab 6 prediction profiles to confirm zero runtime exceptions, zero Streamlit errors, and zero deprecation warnings.
  - Reviewed all code, explanations, and interpretations to ensure full personal understanding and verified the live UI locally via `streamlit run app.py`.
