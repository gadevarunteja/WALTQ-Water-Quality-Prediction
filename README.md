# WALTQ – Water Quality Prediction and Analysis

A complete machine learning major project built for the **VOIS AICTE Internship (Batch 2, 2026–2027)**. This project explores chemical and physical water quality measurements, compares three classification models, and provides the **WALTQ** Streamlit web application for preliminary water potability screening.

> **Important Note:** Machine learning predictions in this project support preliminary screening and analysis only. They are **not** a replacement for certified laboratory water testing and cannot establish drinking-water safety.

---

## Student & Internship Details

- **Student Name:** Gade Varunteja
- **AICTE Student ID:** STU685f70fb36c281751085307
- **Email:** gadevarunteja@mail.com
- **College:** KAKATIYA INSTITUTE OF TECHNOLOGY & SCIENCE
- **Internship:** VOIS AICTE Batch 2 (2026–2027)
- **Course Completed:** Introduction to Machine Learning
- **Certificate Date:** December 3, 2026
- **Certificate ID:** VFLMS26_170261

---

## Dataset Summary

- **File:** `water_potability.csv`
- **Total Records:** 3,276 rows
- **Duplicate Records:** 0
- **Columns:** 10 (9 input features + 1 target column `Potability`)
  - Input features: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
  - Target: `Potability` (`0` = Non-Potable, `1` = Potable)
- **Missing Values:**
  - `Sulfate`: 781 (23.84%)
  - `ph`: 491 (14.99%)
  - `Trihalomethanes`: 162 (4.95%)
- **Class Distribution:**
  - Non-Potable (`0`): 1,998 samples (60.99%)
  - Potable (`1`): 1,278 samples (39.01%)

---

## Machine Learning Workflow & Results

1. **Train-Test Split:** 80% training (2,620 samples) and 20% testing (656 samples) with stratification (`random_state=42`).
2. **Leak-Free Preprocessing:** Missing values are filled using `SimpleImputer(strategy="median")` inside Scikit-learn `Pipeline` objects. `StandardScaler()` is applied for Logistic Regression.
3. **Class Imbalance Handling:** All three models use `class_weight="balanced"` so they learn patterns for both Non-Potable and Potable water samples.
4. **Test Set Evaluation Results (`results/model_comparison.csv`):**

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.6418** | **0.5544** | 0.4180 | **0.4766** |
| Decision Tree | 0.5945 | 0.4797 | 0.4609 | 0.4701 |
| Logistic Regression | 0.5244 | 0.4146 | **0.5312** | 0.4658 |

**Best Model:** **Random Forest** (highest F1-score `0.4766`, Accuracy `64.18%`, and Precision `0.5544`), saved to `models/best_model.joblib`.

---

## Technologies Used

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

---

## Project Folder Structure

```text
VOIS_Water_Quality_Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── water_potability.csv
├── VOIS_Major_Project_PPT_Submission_Template.pptx
│
├── models/
│   └── best_model.joblib
│
├── notebooks/
│   └── Water_Quality_Analysis.ipynb
│
├── assets/
│   └── project_images/
│
└── results/
    ├── model_comparison.csv
    ├── confusion_matrices/
    └── charts/
```

---

## How to Run the Project

### 1. Install Required Libraries
```bash
pip install -r requirements.txt
```

### 2. Train and Evaluate the Models
```bash
python train_model.py
```
This script inspects the dataset, trains all three pipelines, generates charts and confusion matrices in `results/`, and saves the best model to `models/best_model.joblib`.

### 3. Run the Streamlit Web Application
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (usually `http://localhost:8501`).

### 4. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/Water_Quality_Analysis.ipynb
```

### 5. View the Presentation
The completed 14-slide presentation is saved as `VOIS_Water_Quality_Prediction_Final.pptx` in the project root folder.
