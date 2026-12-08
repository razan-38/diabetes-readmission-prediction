# Predicting 30-Day Hospital Readmission of Diabetic Patients

**Course:** ISE-291 Introduction to Data Science (Term 261)
**Dataset:** [Diabetes 130-US Hospitals (1999–2008), UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

## Objectives

Readmission within 30 days of discharge is costly for hospitals and risky for patients, and US hospitals with excess readmissions are penalised under the CMS Hospital Readmissions Reduction Program. Hospitals cannot easily tell at discharge which diabetic patients will return. This project aims to:

1. Identify the patient, admission and treatment factors linked to readmission within 30 days.
2. Build and compare at least three classification models that predict early readmission.
3. Group patients into risk profiles using clustering.
4. Give practical recommendations for discharge planning.

## Methodology

Following the Data Analytics Lifecycle (Discovery → Data Preparation → Model Planning → Model Building → Communicate Results):

- **Data:** 101,766 inpatient encounters, 50 columns (47 inputs, 1 target). Target `readmitted` converted to binary (1 = readmitted <30 days).
- **Data quality and cleaning:**
  - Replaced `?` with missing values and removed invalid gender rows.
  - Removed patients who died or went to hospice (they cannot be readmitted).
  - Kept only the first encounter per patient (one row per patient).
  - Dropped `weight` (~97% missing), constant columns and identifiers.
  - Imputed missing values ("Unknown" / "Not tested" categories, mode for small gaps).
  - Removed IQR outliers in lab procedures and medications; log-transformed skewed visit counts.
  - Merged duplicate "unknown" codes and grouped ICD-9 diagnoses into 9 disease groups.
  - Converted age to a numeric midpoint, then encoded (ordinal / one-hot) and scaled features.
- **Feature engineering:** `total_visits`, `num_med_changes`.
- **Final dataset:** 68,037 patients, 130 model features, 8.9% readmitted (strong class imbalance).
- **Exploratory analysis:** univariate, bivariate and multivariate plots, correlations and chi-square tests.
- **Modelling:** stratified 80/20 train/test split; random undersampling of the training set only; 5-fold stratified cross-validation with grid search; scaler fitted inside a pipeline to avoid leakage. Models: Logistic Regression, k-NN, Decision Tree. Patient segmentation with k-means.
- **Evaluation:** recall, precision, F1 (main metric), ROC-AUC and accuracy on the untouched test set, compared with an "always No" baseline.

## Key Findings

- **Prior inpatient visits are the strongest risk factor:** readmission rises from 8.1% (0 prior visits) to 13.0% (1), 18.2% (2) and 35.5% (5+).
- **Discharge destination** (chi-square = 1265.8, p < 0.001) and **primary diagnosis group** are significantly associated with readmission. Age, length of stay and number of diagnoses show small positive relationships.
- **HbA1c was not measured for most patients** (55,642 of 68,037), a process gap hospitals can address.
- **Model results (test set):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.638 | 0.137 | 0.575 | **0.221** | **0.650** |
| Decision Tree | 0.491 | 0.110 | 0.665 | 0.189 | 0.620 |
| k-NN | 0.566 | 0.110 | 0.546 | 0.184 | 0.573 |
| Baseline (always "No") | 0.911 | 0.000 | 0.000 | 0.000 | 0.500 |

Logistic regression gave the best F1 and ROC-AUC and is the easiest to explain. All models beat the baseline on recall, but precision is low, so the model should support clinicians rather than replace them.

- **k-means (k = 4)** produced clear risk groups. The highest-risk cluster (patients with many prior inpatient visits) had a 15.4% readmission rate versus 6.8% for the lowest-risk cluster.

## Recommendations

1. Compute a readmission risk score at discharge and prioritise follow-up for high-risk patients, especially those with prior admissions.
2. Strengthen coordination with nursing, rehabilitation and home-care services for patients not discharged home.
3. Make HbA1c testing routine for diabetic inpatients.

## Limitations

Data is from 1999–2008 (ICD-9 coding); post-discharge factors such as social support and adherence are not recorded; undersampling discards majority-class records; fairness across race, gender and age groups should be checked before any real use.

## Repository Contents

```
├── README.md
├── ISE291_Project_Diabetes_Readmission.ipynb   # full analysis notebook
├── diabetic_data.csv                           # raw dataset
└── IDS_mapping.csv                             # ID code descriptions
```

## How to Run

1. Requirements: Python 3.x with `pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, `jupyter`.
2. Keep the two CSV files in the same folder as the notebook.
3. Open the notebook and choose **Kernel → Restart & Run All**. The random seed is fixed (`RANDOM_STATE = 42`).
4. Running it also writes `diabetic_data_clean.csv` and `diabetic_data_model.csv`.

## My Contribution

I was responsible for the **Data Preparation** and **Model Comparison & Results** sections. In Data Preparation, I cleaned the raw data (handling `?` values, removing expired/hospice patients and repeat encounters, imputing missing values, treating outliers), merged inconsistent codes, grouped ICD-9 diagnoses, encoded and scaled the features, and engineered `total_visits` and `num_med_changes`. In Model Comparison & Results, I compared logistic regression, k-NN and the decision tree on the test set using recall, precision, F1 and ROC-AUC against an "always No" baseline, and selected logistic regression (F1 = 0.221, ROC-AUC = 0.650) as the final model.

## References

- Clore, Cios, DeShazo, Strack. "Diabetes 130-US Hospitals for Years 1999-2008." UCI Machine Learning Repository, 2014. doi: 10.24432/C5230J
- Strack et al. "Impact of HbA1c measurement on hospital readmission rates." *BioMed Research International*, 2014. doi: 10.1155/2014/781670
