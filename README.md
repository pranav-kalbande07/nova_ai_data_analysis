# 🧠 NOVA AI – Data Intelligence Copilot

**From Raw CSV to Business Insights in a Few Clicks.**

NOVA AI is a free, locally running data intelligence platform that automates data analysis, cleaning, exploratory data analysis (EDA), machine learning, explainability, and business insights.

Upload a CSV file and let NOVA AI turn raw data into meaningful insights and actionable recommendations.

![Python](https://img.shields.io/badge/Python-3.10--3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Cost](https://img.shields.io/badge/Cost-100%25%20Free-brightgreen)

---

## ✨ Key Features

| Module | Description |
|---|---|
| 📊 Dataset Analyzer | Identifies data types, missing values, duplicates, outliers, and data-quality issues. |
| 🧹 Data Cleaning | Handles missing values, duplicates, inconsistent data, and outliers. Exports cleaned datasets. |
| 🔍 EDA Studio | Interactive visualizations, correlation analysis, distributions, trends, and feature relationships. |
| 🤖 ML Lab | Trains and compares multiple classification and regression models. |
| 🎯 Explainability | Uses permutation importance and optional SHAP to identify important features. |
| 💡 AI Insights | Generates data-driven business insights and recommendations. |
| 📄 Reports & Export | Exports PDF reports, charts, cleaned CSV files, insights, and trained models. |
| 🕘 History | Stores previous analyses locally using SQLite. |

## 🤖 Machine Learning Models

**Classification**
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Gradient Boosting

**Regression**
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC, MAE, RMSE, and R².

## 🛠 Tech Stack

- **Language:** Python
- **Interface:** Streamlit
- **Data Processing:** Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Explainability:** SHAP (optional), Permutation Importance
- **Database:** SQLite
- **PDF Generation:** ReportLab

## 🔬 How It Works

```text
Upload CSV
    ↓
Dataset Profiling
    ↓
Data Cleaning
    ↓
Exploratory Data Analysis
    ↓
Machine Learning
    ↓
Model Explainability
    ↓
Business Insights
    ↓
PDF Reports & Exports
```

## 🚀 Quick Start

**Requirements:** Python 3.10–3.12

### Windows

1. Clone the repository:

```bash
git clone https://github.com/[your-username]/nova-ai.git
```

2. Navigate to the project folder:

```bash
cd nova-ai
```

3. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Launch the application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Alternative:** Double-click `run.bat` for automatic setup and launch.

## 🧪 Try NOVA AI

- Load the built-in Sales or Churn sample dataset.
- Run the complete data analysis.
- Explore visualizations and ML model comparisons.
- Generate a business insights report in PDF format.

## 🔒 Privacy & Cost

- Completely free to use.
- No paid AI APIs or subscriptions.
- Runs locally on your computer.
- Uploaded datasets are not sent to external AI services.

## ⚠️ Limitations

- Insights identify patterns and associations, not causation.
- Models use default configurations without extensive hyperparameter tuning.
- Large datasets are sampled for certain analyses.
- Model performance depends on dataset quality and characteristics.

## 🗺 Future Enhancements

- Cross-validation and hyperparameter tuning.
- Automatic data leakage detection.
- Time-series forecasting.
- XGBoost and LightGBM integration.
- Excel, Parquet, and SQL data support.
- Predictive analysis for new records.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 👨‍💻 Author

**Pranav Kalbande**

AI/ML Engineer | Data Science Enthusiast

⭐ If you find NOVA AI useful, consider giving this repository a star!
