# MC6106 – Assignment 1

This repository contains Python programs and screenshots for the three assignment questions.

## Files

- `Q1.py` — Titanic dataset preprocessing with Pandas and NumPy, handling missing values, categorical encoding, scaling, and exporting a cleaned CSV.
- `Q2.py` — Linear Regression and Logistic Regression using the scikit-learn Diabetes dataset.
- `Q3.py` — Support Vector Machine (SVM) classification using the scikit-learn Breast Cancer dataset.
- `screenshots/` — screenshots of program outputs and graphs.

## Requirements

Python 3, pandas, numpy, matplotlib, and scikit-learn.

Install dependencies with:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## Run the programs

Run each file separately from this folder:

```bash
python Q1.py
python Q2.py
python Q3.py
```

`Q1.py` downloads the Titanic CSV from a public GitHub dataset URL, so an internet connection is required for that program. Q2 and Q3 use datasets included with scikit-learn.

## Notes

The programs save generated CSV/graph files in the current working directory when run. Screenshots are provided in the `screenshots` folder as assignment evidence.
