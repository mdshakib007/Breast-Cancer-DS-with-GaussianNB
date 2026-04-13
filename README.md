# Breast Cancer Classification using Gaussian Naive Bayes

This project is a simple end-to-end machine learning workflow using the Breast Cancer dataset. The goal is to understand how a basic probabilistic model like Gaussian Naive Bayes performs, and more importantly, how to evaluate and improve it in a practical scenario.

Instead of focusing only on accuracy, I paid special attention to reducing **false negatives**, since in a medical context missing a malignant case is much more serious than a false alarm.

---

## What I did

The workflow is pretty straightforward but follows a proper ML pipeline:

1. **Exploratory Data Analysis (EDA)**
   - Checked dataset shape, feature types, and distributions
   - Looked at class balance (malignant vs benign)
   - Visualized feature distributions (e.g. mean radius)

2. **Data Preparation**
   - No encoding required (dataset is already numeric)
   - Split into:
     - Train
     - Validation (for threshold tuning)
     - Test (final evaluation)

3. **Model Training**
   - Used `Gaussian Naive Bayes`
   - Trained on training data only

4. **Evaluation (Baseline)**
   - Evaluated using:
     - Confusion Matrix
     - Precision, Recall, F1-score
     - Accuracy
   - Observed that some malignant cases were missed

5. **Improvement (Important Part)**
   - Instead of changing the model, I adjusted the **decision threshold**
   - Lowered threshold → model becomes more sensitive to malignant cases
   - This helped reduce **false negatives**, which is critical in medical use cases

6. **Final Evaluation**
   - Compared default vs tuned threshold
   - Verified improvement on unseen test data

---

## Why threshold tuning?

By default, models use a 0.5 cutoff to decide classes. But that’s not always ideal.

In this case:
- False Negative (missed cancer) → dangerous
- False Positive → acceptable (extra check is fine)

So I adjusted the threshold to bias the model toward catching more malignant cases.

---

## Results (Summary)

- The baseline model performed well overall
- After tuning:
  - **False negatives were reduced**
  - Slight increase in false positives (expected tradeoff)
- This is a better setup for real-world medical scenarios

---

## Tech Stack

- Python
- scikit-learn
- pandas
- numpy
- matplotlib

---

## How to run

```bash
# Clone repo
git clone <ssh-or-http-repo-link>

# Open notebook in Colab or Jupyter