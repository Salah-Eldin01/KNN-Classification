# Dry Bean Classification using K-Nearest Neighbors (KNN)

An end-to-end Machine Learning classification pipeline using **K-Nearest Neighbors (KNN)** on the **Dry Bean Dataset**. This project explores data understanding, preprocessing (outlier removal and feature scaling), stratified train-test splitting, hyperparameter tuning, distance metric comparison, and confusion matrix error analysis.

## 1. Dataset Overview

* **Total Samples:** 13,611 rows
* **Total Features:** 16 numerical geometric features (e.g., `Area`, `Perimeter`, `MajorAxisLength`, `Roundness`, `ShapeFactor1–4`)
* **Target Variable:** `Class` (**7 unique bean varieties** — Multi-class Classification)
* **Class Balance:** The dataset is **imbalanced**:
  * Largest class: `DERMASON` — 3,546 samples (**26.05%**)
  * Smallest class: `BOMBAY` — 522 samples (**3.84%**)
  * Because of this imbalance, **Stratified Splitting** (`stratify=y`) and **Weighted F1-score** were used alongside Accuracy.

![Class Distribution](images/class_distribution.png)

## 2. Data Exploration & Preprocessing

1. **Missing Values:** Verified `0` missing values across all columns.
2. **Outlier Detection & Removal (IQR Method):**
   * Applied the Interquartile Range ($IQR = Q_3 - Q_1$) rule across numerical features.
   * Removed **3,017** outlier rows, leaving **10,594** clean samples.
   * *Key Observation:* Global IQR removal eliminated the `BOMBAY` class because its beans are naturally much larger than other varieties—highlighting the importance of inspecting class distributions after outlier filtering.
3. **Feature Scaling (`StandardScaler`):**
   * Compared unscaled features vs. `StandardScaler` (fitted strictly on `X_train` and applied to `X_test` to prevent **data leakage**).
   * **Why Scaling Matters for KNN:** KNN is a distance-based algorithm. Without scaling, high-magnitude features like `Area` (tens of thousands) dominate distance calculations over small-scale features like `ShapeFactor1` (decimals).

## 3. Train-Test Strategy (Stratified Split)

Compared **70/30** and **80/20** stratified splits using a baseline KNN ($K=5$):

| Train / Test Split | Accuracy (No Scaling) | Accuracy (`StandardScaler`) | Weighted F1-Score (`StandardScaler`) |
| :--- | :---: | :---: | :---: |
| **70% Train / 30% Test** | 70.84% | 90.25% | 90.25% |
| **80% Train / 20% Test** | 71.68% | **90.70%** | **90.71%** |

* **Takeaway:** Feature scaling boosted accuracy by **~19–20%**. The **80/20** split slightly outperformed 70/30 because providing more training points gives KNN denser, more accurate neighborhoods.

## 4. Hyperparameter Tuning & Distance Metrics

Using the **80/20** scaled split:

### Tuning $K$ (1 to 25)

* **Baseline ($K = 5$):** `90.70%` Accuracy | `90.71%` Weighted F1-score
* **Optimal $K$:** **`K = 14`** achieved the highest accuracy of **`91.84%`**.
* **Justification:** Low values ($K = 1, 2$) suffered from overfitting and noise sensitivity (`~88%`), while $K = 14$ provided the best bias-variance balance before performance plateaued/declined at higher $K$ values.

![Accuracy vs K Value](images/accuracy_vs_k.png)

### Euclidean vs. Manhattan Distance (at $K = 14$)

| Distance Metric | Accuracy | Weighted F1-Score |
| :--- | :---: | :---: |
| **Euclidean ($L_2$)** | **91.84%** | **91.84%** |
| **Manhattan ($L_1$)** | 90.94% | 90.95% |

* **When Manhattan Outperforms Euclidean:** Manhattan distance is generally preferred in **high-dimensional data** (less affected by the curse of dimensionality), datasets with **outliers** (since it avoids squaring large differences), or **grid-like / sparse** feature spaces.

## 5. Confusion Matrix & Error Analysis

Evaluating the best-performing model (**KNN with $K = 14$, Euclidean distance, `StandardScaler`, 80/20 split**):

![Confusion Matrix](images/confusion_matrix.png)

* **Overall Accuracy:** `92%` (on 2,119 test samples)
* **Macro & Weighted F1-Score:** `0.92`
* **Best Performing Class:** `HOROZ` (`0.96` F1-score) due to its distinct geometric shape.
* **Most Frequently Misclassified Classes:**
  1. **`SIRA` vs. `DERMASON`:** 47 `SIRA` samples misclassified as `DERMASON`, and 37 `DERMASON` samples misclassified as `SIRA` (due to closely overlapping physical dimensions), making `SIRA` the lowest F1-score class (`0.88`).
  2. **`BARBUNYA` vs. `CALI`:** 14 `BARBUNYA` samples predicted as `CALI`, and 9 `CALI` samples predicted as `BARBUNYA`.

## 6. Tech Stack

* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## 7. How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   ```
2. Install the required libraries:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Open and run the Jupyter Notebook (`KNN_Classification.ipynb`).
