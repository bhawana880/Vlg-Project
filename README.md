# AutoML Tuning for Loan Default

**Python · LightGBM · Bayesian optimization · Scikit-learn**

A project for the VLG Open Project 2024 at IIT Roorkee.

## Problem statement

A machine learning model has settings that must be chosen before training, such as how many trees to build and how fast to learn. Choosing them by hand is slow, and it is easy to miss better ones.

I wanted to build a system that finds good settings by itself, and to see how much it improves a model that predicts loan default.

## My approach

1. **Wrote a Bayesian optimizer from scratch.** It uses a Gaussian process to guess which settings are worth trying next, based on the results so far. I tried it on a Random Forest with the small Iris dataset.
2. **Prepared the loan data.** I took a random sample of 16,000 loan applications with 104 number columns, trained on 10,000 and kept 6,000 for testing.
3. **Set a starting point.** I trained LightGBM with its default settings.
4. **Tuned six LightGBM settings.** For the loan data I used the `bayesian-optimization` library, with 20 trials. Each trial was scored with 5-fold cross-validation on the training data only.
5. **Tested once on the 6,000 unseen applications.**

## My results

AUC shows how well a model ranks risky applicants above safe ones. 0.5 is guessing and 1 is perfect.

| Model | Average of 5 folds | 6,000 unseen applications |
|---|---|---|
| LightGBM, default settings | 0.692 | 0.727 |
| **LightGBM, tuned in 20 trials** | **0.720** | **0.750** |

Tuning improved the model on both measures.

### A mistake I found later

The notebook also compares this with a second library, Hyperopt, which reached 0.665. **That comparison is not valid.** Hyperopt looks for the lowest value, and my code gave it the AUC itself instead of the negative AUC. So it searched for the worst settings, not the best. The fix is to return `-np.mean(scores)`. I have left the notebook as it was, and I do not claim that one library is better than the other.

### Limits

- The results come from one random split, so a different split would give slightly different numbers.
- Only number columns were used. Text columns, such as job type, were left out.
- The two bar charts at the end of the notebook use numbers typed in from an earlier run, so they do not match the table above.
- The CSV file here is not the exact file used in the notebook. It has 17,757 complete rows followed by empty ones, so running the notebook on it gives slightly different numbers.

## Project files

| File | What it is |
|---|---|
| `automl_tuning.ipynb` | The notebook with all code and results |
| `project_report.pdf` | The report I submitted in 2024 |
| `application_train (Sample).csv` | A sample of the loan applications |

## How to run it

The notebook was made in Google Colab.

```
pip install numpy pandas scikit-learn lightgbm bayesian-optimization hyperopt matplotlib
```

Rename the CSV file to `application_train.csv`, delete its empty rows, and upload it to Colab. The Hyperopt part took about 19 minutes.

## Data source

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk), Kaggle.
