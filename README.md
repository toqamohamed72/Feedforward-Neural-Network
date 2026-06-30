# ✈️ Airline Weather Delay Classification — Feedforward Neural Network (FFNN)

A binary classification project that predicts whether a flight delay is **weather-related and severe** (`weather_delay > 100` minutes) using a Feedforward Neural Network built with TensorFlow/Keras, trained on the U.S. Bureau of Transportation Statistics **Airline Delay Cause** dataset.

---

## 📌 Overview

Flight delays are costly for airlines, airports, and passengers. While many delays are operational (carrier, NAS, late aircraft), **weather-related delays** are a distinct and often unpredictable category. This project frames the problem as a binary classification task:

> Given flight-level delay statistics, predict whether the weather delay for that record exceeds 100 minutes (`WDCase = 1`) or not (`WDCase = 0`).

A compact FFNN is trained on the engineered features and evaluated using standard classification metrics.

---

## 🧠 Idea & Approach

1. **Load** the raw `Airline_Delay_Cause.csv` dataset (extracted from a zip archive).
2. **Clean** the data — drop missing values and duplicate records.
3. **Engineer the target** — create a binary label `WDCase`:
   - `1` if `weather_delay > 100`
   - `0` otherwise
4. **Drop categorical identifier columns** (`carrier`, `carrier_name`, `airport`, `airport_name`) — only numeric delay/flight statistics are used as features.
5. **Split** into train/test sets (75% / 25%).
6. **Train** a Feedforward Neural Network to classify `WDCase`.
7. **Evaluate** using accuracy, confusion matrix, and a full classification report.

---

## 📊 Dataset

- **Source:** [Airline Delay Cause Dataset](https://www.kaggle.com/datasets) (U.S. DOT / BTS data, distributed via Kaggle)
- **Records:** 318,017 rows → 317,261 after cleaning
- **Original features:** 21 columns (year, month, carrier info, airport info, flight counts, and delay-cause breakdowns)
- **Features used for training:** 17 numeric columns (year, month, flight counts, and the different delay-cause statistics), excluding the engineered target
- **Target column:** `WDCase` (binary)
  - `0` → 215,116 samples
  - `1` → 102,152 samples

---

## 🏗️ Model Architecture

```
Input(17 features)
 → Dense(8,   activation='tanh')
 → Dense(128, activation='sigmoid')
 → Dense(64,  activation='tanh')
 → Dense(32,  activation='tanh')
 → Dropout(0.2)
 → Dense(1,   activation='sigmoid')
```

| Setting | Value |
|---|---|
| Optimizer | AdamW (`lr=0.001`, `weight_decay=0.004`) |
| Loss | Binary Crossentropy |
| Metric | Accuracy |
| Batch size | 10,000 |
| Max epochs | 200 |
| Early stopping | `patience=10`, monitored on `val_accuracy`, restores best weights |

---

## ✅ Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **99.90%** |
| **Test Loss** | 0.0038 |

**Confusion Matrix**

|              | Predicted: No | Predicted: Yes |
|--------------|:--------------:|:----------------:|
| **Actual: No**  | 53,678 | 46 |
| **Actual: Yes** | 35 | 25,558 |

**Classification Report**

| Class | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|:---:|
| 0 (No severe weather delay) | 1.00 | 1.00 | 1.00 | 53,724 |
| 1 (Severe weather delay) | 1.00 | 1.00 | 1.00 | 25,593 |
| **Accuracy** | | | **1.00** | 79,317 |

> The very high accuracy reflects that the engineered features (other delay-cause columns) are strongly correlated with the weather-delay target — this is expected since `weather_delay` is part of the same delay breakdown as the other features used.

---

## 📂 Repository Structure

```
.
├── FFNN.ipynb          # Main notebook: data loading, cleaning, training, evaluation
├── KerasModel.keras     # Saved trained model
├── README.md            # Project documentation (this file)
└── data/                 # Dataset (not included — see Dataset section)
```

---

## ⚙️ Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
tensorflow>=2.16
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```
2. Place the dataset archive (`archive.zip` containing `Airline_Delay_Cause.csv`) in the project root.
3. Open and run `FFNN.ipynb` cell by cell (Jupyter Notebook / JupyterLab / VS Code).
4. The trained model will be saved as `KerasModel.keras`, and evaluation metrics + plots (accuracy/loss curves, confusion matrix heatmap) will be generated automatically.

---

## 📈 Future Improvements

- Address class imbalance (≈68% / 32%) with techniques like class weighting or SMOTE.
- Add feature scaling/normalization (e.g., `StandardScaler`) before training.
- Experiment with regularization (L2, additional dropout) to verify the model isn't simply memorizing a near-deterministic relationship between features.
- Try cross-validation for a more robust performance estimate.

---

## 👩‍💻 Author

**Toqa Mohamed Fathy**
AI Engineering Student

---

## 📄 License

This project is open-sourced for educational purposes. Feel free to use, modify, and build upon it.
