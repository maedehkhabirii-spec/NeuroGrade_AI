# 🧠 NeuroGrade AI: Clinical Glioma Grading System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A professional, deployment-ready machine learning system for classifying brain gliomas into **Lower-Grade Glioma (LGG)** and **Glioblastoma Multiforme (GBM)** using an optimized K-Nearest Neighbors (KNN) algorithm. 

This project features a modern, bilingual (English/Persian) "Liquid Glass" web interface, robust data preprocessing pipelines, and a RESTful API for seamless integration.

---

## ✨ Key Features

- 🎯 **Optimized KNN Classifier:** Hyperparameter tuning via GridSearchCV with 10-Fold Stratified Cross-Validation.
- 🛡️ **Zero Data Leakage:** Strict `Pipeline` implementation ensuring scaler and feature selection are fitted *only* on training data.
- 🎨 **Premium UI/UX:** Modern, responsive "Liquid Glass" design with smooth animations and dark mode aesthetics.
- 🌍 **Bilingual Support:** Seamless switching between English (EN) and Persian (FA) interfaces.
- 🔌 **RESTful API:** Dedicated endpoints (`/api/predict`, `/api/model-info`) for programmatic access and backend integration.
- 📊 **Clinical Interpretability:** Provides top contributing features and confidence scores for transparent decision support.
https://neurograde-ai.onrender.com/
---

## 🛠️ Tech Stack

- **Backend & ML:** Python, Scikit-Learn, Pandas, NumPy, Joblib
- **Web Framework:** Flask
- **Frontend:** HTML5, CSS3 (Custom Liquid Glass variables), Vanilla JavaScript
- **Data Source:** The Cancer Genome Atlas (TCGA) via UCI Machine Learning Repository

---

## 📊 Dataset Overview

- **Source:** TCGA-LGG and TCGA-GBM projects (Preprocessed)
- **Samples:** 839 patients
- **Features:** 23 total
  - *Clinical (3):* Age at diagnosis, Gender, Race
  - *Genetic (20):* Mutation status (0=Wildtype, 1=Mutated) of key genes (e.g., `IDH1`, `TP53`, `ATRX`, `PTEN`, `EGFR`)
- **Target:** `Grade` (0 = LGG, 1 = GBM)

---

## 🚀 Installation & Setup

Follow these steps to run the project locally:

### 1. Clone or Download the Repository
```bash
git clone https://github.com/maedehkhabirii-spec/NeuroGrade_AI.git
cd NeuroGrade_AI
2. Create and Activate a Virtual Environment
bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
3. Install Dependencies
bash
pip install -r requirements.txt
4. Train and Save the Model (One-time setup)
This step generates the .pkl files required by the Flask app.
bash
python train_model.py
5. Run the Flask Application
bash
python app.py
💻 Usage
Open your web browser and navigate to: http://127.0.0.1:5000
Use the interactive form to input patient demographics and select mutated genes.
Click "Predict Tumor Type" to view the clinical assessment, confidence score, and contributing factors.
Toggle the FA / EN button in the top right corner to change the language.
🔌 API Usage Example
You can also interact with the model programmatically:
bash
curl -X POST http://127.0.0.1:5000/api/predict \
-H "Content-Type: application/json" \
-d '{
  "Gender": 0,
  "Age_at_diagnosis": 55.5,
  "Race": 0,
  "IDH1": 1,
  "TP53": 1,
  "ATRX": 1,
  "PTEN": 0,
  "EGFR": 0
  // ... (include all 20 genetic features, 0 or 1)
}'
📁 Project Structure
text
NeuroGrade_AI/
├── Dataset/
│   └── TCGA_InfoWithGrade.csv       # Preprocessed clinical & genetic data
├── Models/
│   ├── best_knn_model.pkl           # Trained and optimized KNN model
│   ├── scaler.pkl                   # Fitted StandardScaler
│   └── feature_names.pkl            # Ordered list of features
├── Notebooks/
│   └── Glioma_Grading_KNN.ipynb     # Full EDA, training, and evaluation pipeline
├── static/
│   └── style.css                    # Premium Liquid Glass styling
├── templates/
│   ├── index.html                   # Main prediction form
│   └── result.html                  # Bilingual results dashboard
├── app.py                           # Flask web server and routing
├── train_model.py                   # Standalone script for model training
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
⚠️ Medical Disclaimer / سلب مسئولیت پزشکی
EN: This system is a research-grade predictive tool developed for academic and portfolio purposes only. It is NOT intended for clinical diagnosis, treatment planning, or as a substitute for professional medical judgment. Final diagnosis must always be confirmed by a qualified neuropathologist.
FA: این سیستم یک ابزار پیش‌بینی پژوهشی است که صرفاً برای اهداف آکادمیک و نمونه‌کار توسعه یافته است. این ابزار برای تشخیص بالینی، برنامه‌ریزی درمانی یا جایگزینی قضاوت پزشکی حرفه‌ای نیست. تشخیص نهایی باید همواره توسط پاتولوژیست متخصص مغز و اعصاب تأیید شود.
👩‍💻 Author / نویسنده
This project was designed, developed, and documented by Maedeh Khabiri as a professional academic and portfolio project.
این پروژه به‌عنوان یک پروژه حرفه‌ای آکادمیک و نمونه‌کار توسط مائده خبیری طراحی و توسعه یافته است.
<div align="center">

Maedeh Khabiri
🔗 GitHub
📧 maedeh.khabirii@gmail.com
</div>

© 2024 NeuroGrade AI. Built for Academic Research.
