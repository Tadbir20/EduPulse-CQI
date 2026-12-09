# 🎓 EduPulse CQI — Interactive Student Career Guide

**EduPulse CQI** is a Neuro-Fuzzy and Deep Learning (MLP) career guidance web application built with **Streamlit** for **B.Sc. (Engg.) in CSE** students at **Bangladesh University of Business & Technology (BUBT)** to support **BAETE Continuous Quality Improvement (CQI)** analytics.

It evaluates a student's core course grades, major elective track performance, and overall CGPA to recommend an optimal career pathway, along with softmax class probabilities and a rule-based **Neuro-Fuzzy Readiness Index** for transparent CQI auditing.

---

## ✨ Key Features

- **MLP Career Classifier (`edupulse_mlp.h5`)** — Predicts one of three career tracks from 19 standardized academic and engineered features:
  1. 🌍 **Higher Studies Abroad (AI Research / Specialist)**
  2. 💻 **Software Developer (IT Industry)**
  3. 📊 **Other Disciplines (Govt. Job / Business / General)**
- **Neuro-Fuzzy Readiness Index (`scikit-fuzzy`)** — Computes an interpretable `0–100` readiness score from `CGPA` and `AI Major` performance using fuzzy membership functions and rules to justify borderline cases (e.g., `A` vs. `A-`) during BAETE CQI reviews.
- **Interactive Career Guidance Report** — Displays the recommended career track, model confidence, probability breakdown bar chart, readiness index, and completed elective count.

---

## 📂 Project Structure

```text
EduPulse CQI/
├── app.py                         # Streamlit web application & fuzzy/MLP inference pipeline
├── edupulse_mlp.h5                # Pretrained Keras/TensorFlow Multi-Layer Perceptron model
├── scaler.pkl                     # Fitted scikit-learn StandardScaler for feature normalization
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── DataSet- EduPulse CQI/
    ├── Academic_Results.csv       # Student course grades & CGPA records (50 students)
    └── Student_Personal_Info.csv  # Student demographic & enrollment records (50 students)
```

---

## 🧠 How It Works

### 1. Input Courses & Grade Scale
Grades are mapped to numeric GPA values (`A+ = 4.00`, `A = 3.75`, `A- = 3.50`, `B+ = 3.25`, `Not Taken = 0.0`):

| Category | Courses |
| :--- | :--- |
| **Core CSE Courses** | `C++`, `Java`, `Algorithm (Algo)`, `Artificial Intelligence (AI)` |
| **AI Major Electives** | `Neural Network (NN)`, `Pattern Recognition (PR)`, `Data Mining (DM)`, `Machine Learning (ML)` |
| **Software Major Electives** | `Software Design Pattern (SDP)`, `Software Quality Assurance (SQA)`, `Project Management (PM)` |
| **Networking Major Electives** | `Cryptography (CRP)`, `Network Security (NS)`, `Wireless Networking (WN)` |
| **Overall Standing** | `CGPA` (`A+`, `A`, `A-`, `B+`) |

### 2. Feature Engineering & Inference
From the selected grades, `app.py` computes 4 track-level aggregates (`ai_score`, `sw_score`, `net_score`, `elective_count`), combines them with the 14 course grades and `CGPA` (19 features total), scales them using `scaler.pkl`, and runs inference via `edupulse_mlp.h5`.

### 3. Fuzzy Readiness Rules
A `scikit-fuzzy` control system evaluates `cgpa` (`low`, `medium`, `high`) and `ai_score` (`none`, `high`) using three rules:
- High `ai_score` → **AI Research Readiness** (`ai_res`)
- No AI specialization + Medium/High `cgpa` → **IT Developer Readiness** (`it_dev`)
- No AI specialization + Low `cgpa` → **Other Disciplines** (`other`)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- `pip`

### Installation

1. **Clone or open the project folder:**
   ```bash
   git clone https://github.com/Tadbir20/EduPulse-CQI.git
   cd EduPulse-CQI
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Run the Application

```bash
streamlit run app.py
```

Then open your browser at **http://localhost:8501**.

> **Note:** Select at least one course from the **AI Major**, **Software Major**, or **Networking Major** tabs before clicking **Predict My Career Path**.

---

## 🛠️ Tech Stack

- **Frontend / App Framework:** [Streamlit](https://streamlit.io/)
- **Deep Learning:** [TensorFlow / Keras](https://www.tensorflow.org/) (`tensorflow-cpu`)
- **Fuzzy Logic:** [scikit-fuzzy](https://github.com/scikit-fuzzy/scikit-fuzzy) (`scipy`, `networkx`)
- **Preprocessing & Data:** `scikit-learn`, `numpy`, `pandas`, `joblib`

---

## 📊 Dataset Overview

The `DataSet- EduPulse CQI/` directory contains 50 student records (`S001`–`S050`) across two CSV files:
- **`Academic_Results.csv`**: `StudentID`, `StudentName`, `C++`, `Java`, `Algo`, `AI`, `NN`, `PR`, `DM`, `ML`, `SDP`, `SQA`, `CRP`, `NS`, `PM`, `WN`, `CGPA`
- **`Student_Personal_Info.csv`**: `StudentID`, `StudentName`, `Department`, `Age`, `Address`, `EnrollmentYear`
