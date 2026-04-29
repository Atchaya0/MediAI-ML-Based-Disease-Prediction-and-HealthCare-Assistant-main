"""
MediAI - Real ML Training using Kaggle Dataset
Dataset: Disease Symptom Prediction
Source: kaggle.com/datasets/itachi9604/disease-symptom-description-dataset
Models: Random Forest + SVM + Gradient Boosting + Voting Ensemble
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ── Step 1: Load Real Kaggle CSVs ─────────────────────────────────────────────
print("=" * 60)
print("  MediAI - Real ML Training with Kaggle Dataset")
print("=" * 60)

BASE = os.path.dirname(os.path.abspath(__file__))

# Load main dataset
print("\n📂 Loading CSV files...")
df = pd.read_csv(os.path.join(BASE, "dataset.csv"))
df.columns = df.columns.str.strip()

# Load supporting CSVs
severity_df   = pd.read_csv(os.path.join(BASE, "Symptom-severity.csv"))
precaution_df = pd.read_csv(os.path.join(BASE, "symptom_precaution.csv"))
desc_df       = pd.read_csv(os.path.join(BASE, "symptom_Description.csv"))

print(f"  ✅ dataset.csv          → {df.shape[0]} rows, {df.shape[1]} columns")
print(f"  ✅ Symptom-severity.csv → {severity_df.shape[0]} symptoms")
print(f"  ✅ symptom_precaution   → {precaution_df.shape[0]} diseases")
print(f"  ✅ symptom_Description  → {desc_df.shape[0]} descriptions")

# ── Step 2: Preprocess Dataset ────────────────────────────────────────────────
print("\n🔧 Preprocessing data...")

# Clean column names and values
df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

# Get all unique symptoms from dataset
symptom_cols = [c for c in df.columns if c != "Disease"]
all_symptoms = []
for col in symptom_cols:
    unique_vals = df[col].dropna().unique()
    for val in unique_vals:
        val = str(val).strip()
        if val and val != "nan" and val not in all_symptoms:
            all_symptoms.append(val)

all_symptoms = sorted(list(set(all_symptoms)))
print(f"  ✅ Unique symptoms found: {len(all_symptoms)}")

# Build symptom index
symptom_index = {s: i for i, s in enumerate(all_symptoms)}

# Build feature matrix X and label vector y
def encode_row(row):
    features = np.zeros(len(all_symptoms))
    for col in symptom_cols:
        val = str(row[col]).strip()
        if val in symptom_index:
            features[symptom_index[val]] = 1
    return features

print("  🔄 Building feature matrix (this may take a moment)...")
X = np.array([encode_row(row) for _, row in df.iterrows()])
y = df["Disease"].str.strip().values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"  ✅ Feature matrix shape: {X.shape}")
print(f"  ✅ Total diseases: {len(le.classes_)}")
print(f"  ✅ Diseases: {list(le.classes_)}")

# ── Step 3: Train/Test Split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\n📊 Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# ── Step 4: Train Models ──────────────────────────────────────────────────────
print("\n🌳 Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))
print(f"  ✅ Random Forest Accuracy: {rf_acc * 100:.2f}%")

print("\n🎯 Training SVM...")
svm = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    probability=True,
    random_state=42,
    class_weight="balanced"
)
svm.fit(X_train, y_train)
svm_acc = accuracy_score(y_test, svm.predict(X_test))
print(f"  ✅ SVM Accuracy: {svm_acc * 100:.2f}%")

print("\n🚀 Training Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
gb.fit(X_train, y_train)
gb_acc = accuracy_score(y_test, gb.predict(X_test))
print(f"  ✅ Gradient Boosting Accuracy: {gb_acc * 100:.2f}%")

print("\n🧠 Training Naive Bayes...")
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_acc = accuracy_score(y_test, nb.predict(X_test))
print(f"  ✅ Naive Bayes Accuracy: {nb_acc * 100:.2f}%")

print("\n🗳️  Building Voting Ensemble (RF + SVM + GB + NB)...")
ensemble = VotingClassifier(
    estimators=[("rf", rf), ("svm", svm), ("gb", gb), ("nb", nb)],
    voting="soft",
    weights=[4, 3, 2, 1]
)
ensemble.fit(X_train, y_train)
ens_acc = accuracy_score(y_test, ensemble.predict(X_test))
print(f"  ✅ Ensemble Accuracy: {ens_acc * 100:.2f}%")

# Cross Validation
print("\n📈 Running 5-Fold Cross Validation on Random Forest...")
cv = cross_val_score(rf, X, y_encoded, cv=5, scoring="accuracy")
print(f"  ✅ CV Score: {cv.mean() * 100:.2f}% ± {cv.std() * 100:.2f}%")

# ── Step 5: Build Metadata from Real CSVs ────────────────────────────────────
print("\n📋 Building metadata from real CSVs...")

# Severity map
severity_map = {}
for _, row in severity_df.iterrows():
    s = str(row.iloc[0]).strip()
    w = row.iloc[1] if len(row) > 1 else 3
    severity_map[s] = int(w) if str(w).isdigit() else 3

# Precautions map
precaution_map = {}
for _, row in precaution_df.iterrows():
    disease = str(row.iloc[0]).strip()
    precs = [str(row.iloc[i]).strip() for i in range(1, min(5, len(row)))
             if str(row.iloc[i]).strip() not in ["nan", ""]]
    if disease:
        precaution_map[disease] = precs

# Description map
description_map = {}
for _, row in desc_df.iterrows():
    disease = str(row.iloc[0]).strip()
    desc = str(row.iloc[1]).strip() if len(row) > 1 else ""
    if disease and desc != "nan":
        description_map[disease] = desc

# Disease severity level
def get_severity_level(disease):
    precs = precaution_map.get(disease, [])
    high_keywords = ["emergency", "immediate", "hospital", "doctor", "isolate", "surgery"]
    low_keywords  = ["rest", "hydrate", "wash", "avoid", "diet"]
    text = " ".join(precs).lower()
    if any(k in text for k in high_keywords):
        return "High"
    elif any(k in text for k in low_keywords):
        return "Low"
    return "Moderate"

# Disease icons
ICONS = {
    "Fungal infection": "🍄", "Allergy": "🌿", "GERD": "🫁",
    "Chronic cholestasis": "🫀", "Drug Reaction": "💊",
    "Peptic ulcer diseae": "🫃", "AIDS": "🔴", "Diabetes": "🩺",
    "Gastroenteritis": "🤢", "Bronchial Asthma": "🫁",
    "Hypertension ": "❤️", "Migraine": "🧠",
    "Cervical spondylosis": "🦴",
    "Paralysis (brain hemorrhage)": "🧠", "Jaundice": "🟡",
    "Malaria": "🦟", "Chicken pox": "🐣", "Dengue": "🦟",
    "Typhoid": "🌡️", "hepatitis A": "🫀", "Hepatitis B": "🫀",
    "Hepatitis C": "🫀", "Hepatitis D": "🫀", "Hepatitis E": "🫀",
    "Alcoholic hepatitis": "🍺", "Tuberculosis": "🫁",
    "Common Cold": "🤧", "Pneumonia": "🫁",
    "Dimorphic hemmorhoids(piles)": "🩹", "Heart attack": "💔",
    "Varicose veins": "🦵", "Hypothyroidism": "🦋",
    "Hyperthyroidism": "🦋", "Hypoglycemia": "🍬",
    "Osteoarthristis": "🦴", "Arthritis": "🦴",
    "(vertigo) Paroymsal  Positional Vertigo": "😵",
    "Acne": "😤", "Urinary tract infection": "💧",
    "Psoriasis": "🔴", "Impetigo": "🩹"
}

COLORS = {
    "High": "#E74C3C", "Moderate": "#F39C12", "Low": "#27AE60"
}

# Build disease info
disease_info = {}
for disease in le.classes_:
    sev = get_severity_level(disease)
    disease_info[disease] = {
        "severity": sev,
        "icon": ICONS.get(disease, "🏥"),
        "color": COLORS[sev],
        "description": description_map.get(disease, "Please consult a doctor for more information.")
    }

# Build disease→symptoms map from real dataset
disease_symptoms_map = {}
for disease in le.classes_:
    rows = df[df["Disease"].str.strip() == disease]
    syms = set()
    for _, row in rows.iterrows():
        for col in symptom_cols:
            val = str(row[col]).strip()
            if val and val != "nan":
                syms.add(val)
    disease_symptoms_map[disease] = list(syms)

# Default remedies (general)
REMEDIES = {
    "Common Cold": ["Honey and lemon in warm water", "Steam inhalation", "Ginger tea", "Vitamin C"],
    "Influenza": ["Elderberry syrup", "Warm bone broth", "Zinc lozenges", "Rest completely"],
    "Diabetes": ["Bitter gourd juice", "Fenugreek seeds", "Cinnamon water", "Low sugar diet"],
    "Hypertension ": ["Hibiscus tea", "Garlic supplements", "Beetroot juice", "Reduce salt"],
    "Migraine": ["Peppermint oil on temples", "Ginger tea", "Cold compress", "Dark room rest"],
    "Malaria": ["Papaya leaf juice", "Neem extract", "Electrolyte fluids", "Medical treatment"],
    "Dengue": ["Papaya leaf juice", "Pomegranate juice", "Coconut water", "Platelet monitoring"],
    "Typhoid": ["ORS solution", "Banana and yogurt", "Boiled water only", "Antibiotic course"],
    "Tuberculosis": ["Garlic milk", "Amla juice", "High protein diet", "Complete medication"],
    "Jaundice": ["Sugarcane juice", "Turmeric milk", "Tomato juice", "Rest completely"],
    "Gastroenteritis": ["ORS solution", "BRAT diet", "Ginger tea", "Probiotic yogurt"],
    "Heart attack": ["Omega-3 foods", "Garlic and olive oil", "Green tea", "Cardiac rehab"],
    "Arthritis": ["Turmeric golden milk", "Ginger compress", "Fish oil", "Gentle yoga"],
    "Acne": ["Tea tree oil", "Aloe vera gel", "Green tea toner", "Honey mask"],
    "Urinary tract infection": ["Cranberry juice", "Plenty of water", "D-mannose", "No holding urine"],
    "Psoriasis": ["Aloe vera", "Dead Sea salt bath", "Omega-3", "Avoid triggers"],
    "Chicken pox": ["Calamine lotion", "Oatmeal bath", "Neem bath", "Avoid scratching"],
}

LIFESTYLE = {
    "Diabetes": ["Low glycemic diet", "30 min daily walk", "Monitor blood sugar", "Yoga for stress"],
    "Hypertension ": ["DASH diet", "Reduce sodium", "Daily exercise", "Meditation"],
    "Common Cold": ["8 hours sleep", "Vitamin C foods", "Stay warm", "Hand hygiene"],
    "Tuberculosis": ["High protein diet", "Fresh air", "No smoking/alcohol", "Complete medication"],
    "Malaria": ["Use mosquito nets", "Repellents", "Long sleeves", "Drain standing water"],
    "Heart attack": ["Mediterranean diet", "Quit smoking", "Weight management", "Cardiac rehab"],
    "Arthritis": ["Anti-inflammatory diet", "Gentle yoga", "Hot/cold therapy", "Weight control"],
    "Dengue": ["Prevent mosquito breeding", "Indoor rest", "Platelet monitoring", "High fluid intake"],
}

# ── Step 6: Save Everything ───────────────────────────────────────────────────
print("\n💾 Saving models and metadata...")
os.makedirs(os.path.join(BASE, "models"), exist_ok=True)

pickle.dump(rf,       open(os.path.join(BASE, "models/rf_model.pkl"), "wb"))
pickle.dump(svm,      open(os.path.join(BASE, "models/svm_model.pkl"), "wb"))
pickle.dump(gb,       open(os.path.join(BASE, "models/gb_model.pkl"), "wb"))
pickle.dump(nb,       open(os.path.join(BASE, "models/nb_model.pkl"), "wb"))
pickle.dump(ensemble, open(os.path.join(BASE, "models/ensemble_model.pkl"), "wb"))
pickle.dump(le,       open(os.path.join(BASE, "models/label_encoder.pkl"), "wb"))

metadata = {
    "symptoms":         all_symptoms,
    "symptom_index":    symptom_index,
    "diseases":         list(le.classes_),
    "disease_info":     disease_info,
    "precautions":      precaution_map,
    "remedies":         REMEDIES,
    "lifestyle":        LIFESTYLE,
    "disease_symptoms": disease_symptoms_map,
    "descriptions":     description_map,
    "severity_weights": severity_map,
    "accuracy": {
        "random_forest":      round(rf_acc,  4),
        "svm":                round(svm_acc, 4),
        "gradient_boosting":  round(gb_acc,  4),
        "naive_bayes":        round(nb_acc,  4),
        "ensemble":           round(ens_acc, 4),
        "cross_validation":   round(float(cv.mean()), 4)
    }
}

with open(os.path.join(BASE, "models/metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

# ── Step 7: Final Summary ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ✅ TRAINING COMPLETE — REAL KAGGLE DATASET")
print("=" * 60)
print(f"  Dataset rows:       {len(df)}")
print(f"  Unique symptoms:    {len(all_symptoms)}")
print(f"  Diseases:           {len(le.classes_)}")
print(f"  Random Forest:      {rf_acc  * 100:.2f}%")
print(f"  SVM:                {svm_acc * 100:.2f}%")
print(f"  Gradient Boosting:  {gb_acc  * 100:.2f}%")
print(f"  Naive Bayes:        {nb_acc  * 100:.2f}%")
print(f"  Ensemble:           {ens_acc * 100:.2f}%")
print(f"  Cross-Val (RF):     {cv.mean() * 100:.2f}% ± {cv.std() * 100:.2f}%")
print("=" * 60)
print("\n🎉 Now run: python app.py")