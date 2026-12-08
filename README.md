# Bias Audit of a Loan / Hiring Classifier
**Sudhanshu Maurya** (202501100400326) — MLE Case Study 5 (AI201B)

Audits a Logistic Regression loan approval classifier for age-based demographic bias using IBM AI Fairness 360 (AIF360), reduces disparity with Reweighing and Equalized Odds post-processing, and explains individual predictions to stakeholders with SHAP.

## Problem

In automated loan or hiring screening, a model can look fine on overall accuracy while approving one demographic group at a noticeably lower rate than another. Accuracy alone misses that gap, so we check two standard fairness criteria from AIF360:

- **Demographic Parity** — whether both groups get approved at similar overall rates (Statistical Parity Difference close to `0`, Disparate Impact close to `1.0`).
- **Equalized Odds** — whether qualified applicants from both groups have similar True Positive Rates, and unqualified applicants have similar False Positive Rates (Average Odds Difference and Equal Opportunity Difference close to `0`).

## Data

UCI Statlog German Credit dataset (`data/german.data`, 1,000 applicants, 20 input features):

- **Target (`credit_approved`)**: `1` = Good credit / Approved (70.0%), `0` = Bad credit / Denied (30.0%).
- **Protected attribute (`age_25_or_older`)**: `1` = age >= 25 (851 applicants, 71.9% historical approval rate), `0` = age < 25 (149 applicants, 59.1% historical approval rate).
- Raw UCI codes (`A11`, `A34`, etc.) are mapped to readable names so feature labels make sense in SHAP plots.

## Approach

1. **Preprocess and split**: one-hot encode categorical columns (`drop_first=True`), run a stratified 60 / 20 / 20 train / validation / test split preserving both age group and approval label, and standardize only continuous numeric columns (`StandardScaler` fit on train only) while keeping `age_25_or_older` as exact `0 / 1`.
2. **Baseline audit**: train Logistic Regression (`max_iter=1000`) and evaluate accuracy plus AIF360 Demographic Parity and Equalized Odds metrics on the test set.
3. **Pre-processing (`Reweighing`)**: compute AIF360 sample weights on the training set (upweighting approved applicants under 25 to `1.189` and downweighting approved applicants 25+ to `0.973`), retrain Logistic Regression with those weights, and test how a protected-attribute flip (`age < 25` -> `age >= 25`) affects predictions.
4. **Post-processing (`EqOddsPostprocessing`)**: fit AIF360 Equalized Odds post-processing on the validation set (`seed=42`) to balance TPR and FPR across age groups, and apply it to both the baseline and reweighed test predictions.
5. **Explainability (`SHAP`)**: use `shap.LinearExplainer` on the reweighed Logistic Regression model to show global feature drivers and plain-English waterfall breakdowns for individual denied and approved test applicants.

## Tools

Python, pandas, scikit-learn, IBM AI Fairness 360 (`aif360`), SHAP (`shap`), matplotlib, Jupyter.

## Results

![Fairness Comparison](outputs/fairness_comparison.png)

| Stage | Accuracy | Balanced Acc | ROC-AUC | Demographic Parity Diff (SPD) | Disparate Impact (DI) | Equal Opportunity Diff (TPR) | FPR Diff | Average Odds Diff (EqOdds) |
|---|---|---|---|---|---|---|---|---|
| Baseline (LogReg) | 0.745 | 0.675 | 0.782 | -0.131 | 0.828 | -0.147 | 0.000 | -0.073 |
| Reweighing | 0.750 | 0.679 | 0.775 | 0.020 | 1.026 | -0.027 | 0.208 | 0.091 |
| EqOdds Post-processing | 0.740 | 0.662 | — | -0.031 | 0.959 | -0.091 | 0.167 | 0.038 |
| Reweighing + EqOdds | 0.755 | 0.677 | — | -0.076 | 0.902 | -0.044 | -0.021 | -0.032 |

- **Baseline** misses the standard `±0.10` fairness band on both Demographic Parity (`-0.131`) and Equal Opportunity (`-0.147`), approving qualified under-25 applicants less often. On the protected-attribute shift test (flipping only `age_25_or_older` from `0` to `1` for the 30 under-25 test applicants), baseline approval probability increases by `+0.0265` on average and flips 1 decision purely on age.
- **Reweighing** alone eliminates the Demographic Parity gap (`0.020`, DI `1.026`) and drops Equal Opportunity Diff to `-0.027`, though it pushes FPR Diff up to `+0.208` because the reweighed `age_25_or_older` coefficient flips from `+0.1713` to `-0.3849` to offset correlated proxy features.
- **EqOdds Post-processing** cuts the Equalized Odds gap roughly in half (`-0.073` -> `+0.038`) with a small 0.5% drop in accuracy.
- **Reweighing + EqOdds** gives the cleanest overall balance on the test set: `0.755` accuracy, SPD `-0.076`, DI `0.902`, TPR Diff `-0.044`, FPR Diff `-0.021`, and Average Odds Diff `-0.032` (every fairness difference well inside `±0.10`).

## Explaining individual decisions (SHAP)

![Global SHAP Summary](outputs/shap_summary.png)

Globally, checking account status, credit history, loan duration, installment rate, and loan amount drive most of the model's log-odds score.

![Denied Applicant Explanation](outputs/shap_individual_denied.png)

- **Denied applicant (Test #178, under 25, Reweighed P = 34.0%)**: the main reasons for denial are a long 45-month loan term (`-0.875`), having an active checking account with balance `< 0 DM` (`-0.627` / `-0.31`), and not having a longer established critical-cleared credit history (`-0.501`). In the baseline model, being under 25 hurt this applicant (`-0.142` SHAP); after Reweighing, age no longer penalizes them (`+0.319`).

![Approved Applicant Explanation](outputs/shap_individual_approved.png)

- **Approved applicant (Test #14, age >= 25, Reweighed P = 99.6%)**: pushed strongly toward approval by having no overdraft checking account (`+0.832`), 4–7 years of steady employment (`+0.697`), short 12-month loan duration (`+0.36`), and savings >= 1,000 DM (`+0.33`).

When `EqOddsPostprocessing` is applied on top of the classifier, SHAP explains the model's underlying risk score while post-processing applies a group-level fairness adjustment at the final decision step.

## Repo structure

```text
bias_audit.ipynb      end-to-end notebook: audit, mitigation, plots, and SHAP
data/german.data      UCI Statlog German Credit dataset (1,000 rows)
outputs/              comparison and SHAP plots saved from the notebook
requirements.txt      Python dependencies
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook bias_audit.ipynb
```
