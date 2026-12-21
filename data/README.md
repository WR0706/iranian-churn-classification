# Data

## Iranian Churn

- Source: UCI Machine Learning Repository, dataset ID 563
- File: `Customer Churn.csv`
- DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)
- Dataset page: <https://archive.ics.uci.edu/dataset/563/iranian>
- License: **CC BY 4.0** (attribution required)
- Donated: 2020-04-08
- Rows: 3150; columns: 13 candidate features + `Churn` (plus the raw file's naming variants)
- Raw churn: 495 / 3150 = 15.71%
- This repository's cleaning: remove 300 exact duplicate rows, drop `Age` (one-to-one with `Age Group`), leaving 2850 rows and 12 features; churn 446 / 2850 = 15.65%
- Features are aggregated over the first 9 months; labels describe month 12 with a 3-month planning gap.
- No missing values are reported by the official page; still check after download.

## Reproduce the download

```bash
python code/data_loader.py
```

The code downloads the UCI `data.csv` (or you can use the provided `iranian_churn.csv`) and verifies the SHA256 below.

```text
90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1
```

## Citation

```bibtex
@misc{iranianchurn2020,
  title        = {Iranian Churn},
  year         = {2020},
  publisher    = {UCI Machine Learning Repository},
  doi          = {10.24432/C5JW3Z},
  url          = {https://archive.ics.uci.edu/dataset/563/iranian}
}
```

## Attribution

The dataset is redistributed here for non-commercial research and reproducibility under CC BY 4.0.
The original authors retain all rights in the data; this repository's MIT license does not apply to the dataset.

