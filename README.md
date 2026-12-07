# FraudGuard
# FraudGuard

**Credit card fraud detection with explainable machine learning.**

FraudGuard scores every card payment for fraud risk, decides whether to **approve, review or block** it, explains the decision in plain language, and counts how much money the system saves. It runs as a Streamlit app on the public Kaggle credit card fraud dataset.

Built for the *AI-3202 Machine Learning* Complex Computing Activity (Lab 14), BS Artificial Intelligence, DUET Karachi.

---

## Why this project

Fraud is rare. In this dataset only **492 of 284,807** payments (0.172%, about 1 in 580) are fraud. A system that approves everything is about **99.8% accurate and catches no fraud at all**, so accuracy is the wrong measure. FraudGuard is judged on how much fraud it catches, how many of its flags are right, and how much money it saves.

## Features

| Page | What it shows |
|---|---|
| **Overview** | The problem, the five-step pipeline and the headline results. |
| **Payment test** | Enter a card number and a password (lock 1). With the right password the AI risk check runs (lock 2). Three wrong passwords lock the card. The payment is drawn at random and the AI decides without being told if it is fraud. |
| **Guided demo** | Seven steps from the problem to the result. |
| **Live monitor** | Payments streaming through the system with alerts, running totals and money saved. |
| **Investigate** | Pick one payment, see why it was scored that way (SHAP), and move the signals to watch the risk change. |
| **Cost analysis** | Money saved, confusion matrix, and a threshold sweep. |
| **Model** | Precision-recall curves for both models and feature importance. |

## How it works

![Training pipeline and application architecture](docs/architecture.png)

1. **Training** (`train.py`, runs once): load data, build features, train two models on the first 70% of payments (by time), score the last 30%, save everything to `models/`.
2. **Application** (`main.py`): load the saved assets and build seven pages from a shared context.
3. **Decision rules:** every payment gets a risk score from 0 to 1.

| Risk score | Decision |
|---|---|
| below 0.20 | Approve |
| 0.20 to 0.50 | Send to a human reviewer |
| 0.50 or above | Block |

## Models

| | Logistic Regression (baseline) | XGBoost (final model) |
|---|---|---|
| Setup | `StandardScaler` + `LogisticRegression` | `XGBClassifier` |
| Key settings | `class_weight="balanced"`, `max_iter=3000` | 300 trees, `max_depth=5`, `learning_rate=0.08`, `subsample=0.9`, `colsample_bytree=0.8` |
| Imbalance | balanced class weights | `scale_pos_weight = sqrt(negatives / positives)` |

Explanations use **exact TreeSHAP values** from XGBoost, so an analyst can see which signals raised the risk of a payment.

## Dataset and preprocessing

- **Source:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB, Kaggle): 284,807 payments by European cardholders over two days.
- **Columns:** `Time`, `V1` to `V28`, `Amount`, `Class` (1 = fraud). V1 to V28 are PCA components of confidential bank data, so they cannot be named.
- **Features:** V1 to V28, `log(1 + Amount)`, and hour of day computed from `Time`.
- **Split:** sorted by time. First 70% trains, last 30% tests, like a real fraud team would do. A random split would leak the future.
- **Imbalance:** class weights only. The test set is never resampled.
- **No missing values**, so no imputation was needed.

## Results

Held-out test set (the most recent 30%, at the real fraud rate), block line at 0.50:

| Measure | Result |
|---|---|
| Payments tested | 85,443 (108 fraud) |
| Fraud caught (recall) | 83 of 108 (77%) |
| Fraud missed | 25 |
| Flags that were right (precision) | 88% (11 false alarms) |
| Money saved vs no system | $11,736 |

A missed fraud costs its transaction amount and a false alarm costs a fixed **$5** (an assumption). The lowest-cost threshold on the test set is 0.55, which would save $11,751.

## Lab concepts used

| Lab | Where | How |
|---|---|---|
| Lab 1: Data preprocessing | `data.py`, `train.py` | Feature engineering, scaling, time-based split, class weights |
| Lab 3: Logistic regression | `train.py`, `core.py` | Baseline model, sigmoid output as risk score, precision, recall, F1, confusion matrix |
| Lab 4: Decision tree | `train.py` | XGBoost builds shallow trees (depth 5); splitting, overfitting, depth limits |
| Lab 5: Random forest | `train.py` | Row and column sampling, similar to bagging and feature randomness |
| Lab 7 and 14 | whole project | Two models, preprocessing, visualisation, SHAP, live stream, cost analysis |

XGBoost uses boosting, which goes beyond the lab manual.

## Project structure

```
main.py         page setup and composition (run this)
views.py        one function per page
ui.py           HTML components
theme.py        design tokens and stylesheet
fonts.py        bundled fonts
charts.py       Plotly figures
core.py         model, scoring and payment logic
data.py         data loading and feature preparation
train.py        training and evaluation
requirements.txt
```

## Setup and run

**Requirements:** Python 3, any laptop (no GPU), about 4 GB of RAM.

```bash
# 1. Install the packages
pip install -r requirements.txt

# 2. Get the data: download creditcard.csv from Kaggle (link above)
#    and put it in the same folder as main.py

# 3. Run the app
streamlit run main.py
```

The first run trains the models (about 30 seconds) and opens the app in your browser. To retrain on new data, delete the `models/` folder and run again. If `creditcard.csv` is missing, the app falls back to a synthetic stand-in with the same columns so it still runs.

**Demo password:** `guard123`. Demo card numbers are listed on the Payment test page.

> On Windows, use `py -m pip install -r requirements.txt` and `py -m streamlit run main.py`.

## Limitations

- **Threshold chosen on the test set.** The "best setting" is picked on the same data it is scored on, so that figure is optimistic. A separate validation split would fix this.
- **No tuning or cross-validation.** Hyperparameters were set by hand.
- **Only two days of data**, and the signals are anonymised, so they cannot be audited for bias or explained to customers.
- **Some fraud gets through.** Fraud that looks like a normal payment passes both locks, and some good payments are blocked. The app reports both.
- **Risk score is not a calibrated probability.**
- **The payment demo is staged.** The password is a fixed demo value, not real authentication, and payments are drawn at random from the held-out test data with fraud over-represented so the demo is visible.
- **Drift.** Fraud patterns change, so a real system needs monitoring and retraining.

## Ethics and privacy

False alarms inconvenience honest customers, so uncertain payments go to a human reviewer instead of being blocked automatically. The dataset is public and anonymised, and contains no personal information.

## Possible next steps

- Validation split for choosing the threshold
- Random forest and cross-validated comparison
- Unknown-fraud detection (Isolation Forest)
- Drift monitoring and an analyst review queue with retraining

## Data credit

Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015. Dataset by the Machine Learning Group, ULB.
