# Iranian Churn Classification

Reproducible machine-learning project on the **UCI Iranian Churn** dataset: comparative evaluation of eight classifiers, class-imbalance analysis, threshold–cost analysis, and interpretability checks.

This repository is intended for **reproduction and demonstration**. It contains code, data, results, figures, and documentation required to rerun the analysis.

## Results at a glance

The dataset contains 3,150 records; after removing 300 exact duplicates and dropping the redundant `Age` column, 2,850 records and 12 features remain. The churn rate is 15.65%. A stratified 80/20 split produces 2,280 training and 570 test records.

| Model | OOF PR-AUC | Test PR-AUC | Test recall | Test precision | Test F1 |
|---|---:|---:|---:|---:|---:|
| SVM | 0.919 | 0.926 | 0.820 | 0.880 | 0.849 |
| Random forest | 0.914 | 0.917 | 0.685 | 0.924 | 0.787 |
| KNN | 0.890 | 0.875 | 0.843 | 0.862 | 0.852 |
| MLP | 0.889 | 0.873 | 0.685 | 0.910 | 0.782 |
| Decision tree | 0.808 | 0.828 | 0.787 | 0.761 | 0.773 |
| Logistic regression | 0.764 | 0.775 | 0.483 | 0.878 | 0.623 |
| Naive Bayes | 0.594 | 0.607 | 0.775 | 0.437 | 0.559 |
| Majority baseline | 0.157 | 0.156 | 0.000 | 0.000 | 0.000 |

Key findings:

- Accuracy alone is misleading under imbalance: the majority-class baseline reaches 0.844 test accuracy with zero recall.
- SVM has the strongest ranking/probability metrics (PR-AUC and Brier); KNN has higher F1/recall; random forest has higher precision but lower recall.
- SVM versus KNN and SVM versus random forest are not statistically significant after Holm correction; there is no universal winner.
- At an FN:FP cost ratio of 5:1, lowering the SVM threshold from 0.5 to 0.14 raises recall from 0.820 to 0.933 while precision drops from 0.880 to 0.741.
- Decision-tree and permutation-importance analyses identify `Complains` and `Status` as leading predictors; logistic coefficients are conditional and should not be read causally.

Representative figures:

![ROC and PR curves](figures/fig_6_2.png)

![Threshold, cost and calibration](figures/fig_6_9.png)

## Methods

- **Models**: majority baseline, KNN (self-implemented, with sklearn equivalence check), naive Bayes (quantile binning + Laplace smoothing), decision tree (CART), logistic regression, SVM, MLP, and random forest as an auxiliary ensemble.
- **Validation**: outer 5-fold stratified cross-validation with inner 3-fold grid search; PR-AUC as the selection metric. The test set is used once for final evaluation.
- **Imbalance**: class weighting and SMOTE (SMOTENC) compared inside each training fold.
- **Threshold analysis**: OOF-based threshold selection for cost ratios 1:1, 5:1, and 10:1.
- **Statistical checks**: exact McNemar on paired OOF predictions, paired t-test on fold PR-AUC, Holm correction.
- **Interpretability**: tree rules, permutation importance, logistic coefficients, and calibration checks.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python code/main.py --stage all
```

- Python 3.13 (3.10+ may work with compatible package versions).
- `--stage all` takes roughly 4–8 minutes; stages can be run separately with `core`, `extra`, or `figures`.
- The data file is included; SHA256 is recorded in `data/README.md`.
- All generated outputs are written to `results/` and `figures/`.

## Repository structure

```text
.
├── code/
│   ├── main.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── evaluate.py
│   ├── visualize.py
│   ├── methods/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── data/
│   ├── iranian_churn.csv
│   └── README.md
├── results/
├── figures/
├── .github/workflows/tests.yml
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

## Data

**UCI Machine Learning Repository — Iranian Churn** (dataset 563), licensed **CC BY 4.0**.

- DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)
- Dataset page: <https://archive.ics.uci.edu/dataset/563/iranian>
- Raw: 3,150 records, 13 candidate features plus target `Churn`; 495 churn cases (15.71%).
- Clean: 2,850 records after exact-duplicate removal; 446 churn cases (15.65%); 12 features.
- Features are aggregated over the first nine months; labels refer to month 12 with a three-month planning gap.

## Limitations

Single dataset and single observation window; no external or temporal validation; deduplication may remove genuine records; only age-group fairness is explored; cost ratios are scenario assumptions; the test set has only 89 churn cases; the exact timing of `Customer Value` and `Status` requires checking. The models are predictive, not causal, and should not be used for punitive or differential-pricing decisions.

## License

- **Code**: MIT, see `LICENSE`.
- **Data**: CC BY 4.0; attribution and citation of the original UCI dataset are required.
