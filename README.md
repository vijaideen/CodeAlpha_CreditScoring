# Task 1: Credit Scoring Model

This project was completed as part of the **CodeAlpha Machine Learning Internship**.

## Objective
Predict whether an applicant is a good or bad credit risk from financial and personal data.

## Dataset
German Credit (`credit-g`), loaded from OpenML. 1,000 applicants: 700 good, 300 bad.

## Method
- Added `monthly_amount` (credit amount / duration), an approximation that ignores interest
- Dropped `personal_status` and `foreign_worker` to reduce the risk of unfair decisions
- 80/20 stratified split, scaling for numbers, one-hot encoding for categories
- Compared Logistic Regression, Decision Tree and Random Forest with balanced class weights

## Thought process
- **The goal:** catching risky applicants matters, so I looked at recall for bad credit, not just accuracy. With 70% good cases, accuracy alone can mislead.
- **Features:** I added a rough monthly repayment amount, and removed personal status and foreign worker because they could lead to unfair decisions.
- **Models:** I started with simple, explainable models and compared them with a Random Forest.
- **Choice:** Random Forest had higher precision but missed most bad cases, so I chose Logistic Regression.

## Results
Scores are for the bad-credit class.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | 0.552 | 0.800 | 0.653 | 0.808 |
| Decision Tree | 0.411 | 0.617 | 0.493 | 0.639 |
| Random Forest | 0.697 | 0.383 | 0.495 | 0.774 |

Logistic Regression caught 48 of 60 bad-credit applicants, but also flagged 39 good applicants.

## Limitations
Small dataset and a single test split. Removing two columns does not guarantee fairness. It should support a human decision, not replace one.

## How to run
Open the notebook (`.ipynb`) in Google Colab and run the cells in order.
