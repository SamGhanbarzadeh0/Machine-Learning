# SVM–SVR Evaluation and Figure Guide

Notebook 06 evaluates support vector classification on Dermatology and support vector regression on NHANES. Notebooks 01–05 develop the numerical methods.

## Classification methods and estimands

The Dermatology task is six-class, single-label classification using 75 held-out records. One-vs-one (OVO), one-vs-rest (OVR), and the training-majority rule use the same held-out set. The primary reported metrics are accuracy, balanced accuracy, and macro-F1; they are accompanied by macro/weighted/micro precision, recall and F1, per-class support, specificity, negative predictive value, Jaccard, multiclass Matthews correlation coefficient (MCC), Cohen's kappa, and the confusion matrix. Classwise metrics make the relatively weaker recall for *pityriasis rosea* visible. The 95% Wilson accuracy interval describes uncertainty under a simple independent-record approximation.

The Dermatology analysis uses continuous OVR scores and pairwise OVO margins for score-based evaluation. Precision–recall curves include the positive-class prevalence for comparison. Hard class labels alone are insufficient for ROC-AUC, and signed margins are not calibrated probabilities.

## Regression methods and estimands

The NHANES task predicts body mass in kilograms from six body measurements and sex, excluding derived BMI. It uses the row-level split (seed 20261127; 6,641 training; 1,661 held-out records). The strong relationship between anthropometry and body mass makes high R² plausible, but the third-party CSVs lack participant identifiers and were examined during model development. The results are exploratory and do not establish participant-independent performance. The linear ridge control solves the normal equations using training data. Notebook 06 compares the fitted SVM and SVR with scikit-learn and evaluates regression on the later NHANES survey cycle.

Metric definitions:

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^n |y_i-\hat y_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^n(y_i-\hat y_i)^2},
$$

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y_{\mathrm{test}})^2},\qquad
\mathrm{bias}=\frac{1}{n}\sum_i(\hat y_i-y_i).
$$

A positive or negative R² measures regression performance. Ordinary feature-count-adjusted R² is inappropriate for nonlinear kernel-SVR without a defensible effective-degrees-of-freedom model. Percentage errors such as MAPE are undefined if any observed target is zero; they are omitted. Pearson correlation alone does not imply agreement; use Lin's CCC and the residual plots to assess agreement and bias.

## Figure captions for the report

| Figure basename (SVG/PNG) | Suggested report caption |
|---|---|
| `06- Dermatology Confusion Counts` | Held-out six-class confusion matrix for the OVO SVM; rows are observed diagnoses and columns are predictions. |
| `06- Dermatology Confusion Row Normalized` | Per-class conditional frequencies, revealing the pattern of class-specific misclassifications independent of support. |
| `06- Dermatology Classwise Metrics` | Precision, recall and F1 for each Dermatology diagnosis using the same fixed 75-record test partition. |
| `06- Dermatology Classification Comparison` | Comparison of OVO, OVR and the majority-class baseline under accuracy, balanced accuracy and macro-F1. |
| `06- NHANES Observed Versus Predicted` | Body-weight predictions by ε-SVR on the row-held-out NHANES split; kg units are retained. |
| `06- NHANES Regression Residuals` | Signed prediction errors versus fitted body weight and their empirical distribution, with the zero-residual reference. |
| `06- NHANES Regression Comparison` | Held-out MAE comparison between ε-SVR, directly solved linear ridge and training-mean baselines. |

Each execution writes its figures and reports to a separate run directory. Supplementary figures cover development cross-validation, sensitivity, uncertainty, solver convergence, computational cost, temporal validation and reference-estimator comparisons.

## Interpretation

Notebook 06 fits the models using the algorithm cells in notebooks 01–05. The validation index is `06- Validation Summary.json`. The final section compares predictions with scikit-learn under matching data partitions and kernel parameters. The held-out observations remain separate from parameter selection. The NHANES development tables lack participant identifiers; row-based validation cannot establish participant-level independence. The temporal evaluation uses the later 2021–2023 survey cycle. Dermatology has a small test partition and no compatible external cohort in the current study.
