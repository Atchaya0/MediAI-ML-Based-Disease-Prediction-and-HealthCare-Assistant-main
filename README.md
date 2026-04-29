# ⚕️ MediAI - AI-Powered Healthcare Assistant

## 📌 Overview
MediAI is an AI-powered healthcare assistant that predicts diseases based on user symptoms using multiple machine learning models. It also provides chatbot support and location-based hospital search.

---

## 🤖 ML Models Used
- Random Forest  
- Support Vector Machine (SVM)  
- Ensemble Model (combining predictions from multiple models)

---

## 📊 Dataset
- Symptom-based dataset used for disease prediction  
- Supports multiple diseases and symptom mappings  

---

## ⚙️ Model Details
- Multi-model prediction with confidence scores  
- Ensemble approach improves prediction reliability  

---

## 📁 Project Structure
mediapp/
├── backend/
│ ├── app.py
│ ├── models/
│ │ ├── rf_model.pkl
│ │ ├── svm_model.pkl
│ │ ├── ensemble_model.pkl
│ │ ├── label_encoder.pkl
│ │ └── metadata.json
└── frontend/
├── public/index.html
├── package.json
└── src/
├── index.js
└── App.jsx

## 📡 API Endpoints

| Method | Endpoint        | Description                    |
|--------|----------------|--------------------------------|
| POST   | /api/register  | User registration             |
| POST   | /api/login     | User login                    |
| POST   | /api/predict   | Disease prediction            |
| POST   | /api/chat      | Chatbot interaction           |
| GET    | /api/hospitals | Nearby hospital search        |
| GET    | /api/history   | User diagnosis history        |
| GET    | /api/stats     | Admin analytics               |

---

## 🏥 Features

- ML-based disease prediction using multiple models  
- Confidence scores and severity levels  
- Precautions, remedies, and lifestyle suggestions  
- AI-powered chatbot with fallback logic  
- Location-based hospital search  
- User authentication and session management  
- Diagnosis history tracking  
