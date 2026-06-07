# Diabetic Retinopathy Diagnosis System
### SQLite Edition — works on Windows with zero database setup

CNN-based Healthcare IT diagnostic tool for automated 5-stage diabetic retinopathy
detection from retinal fundus images, with real-time IoT vitals monitoring.

---

## Run in 4 Commands (Windows / VS Code Terminal)

```powershell
# 1. Install dependencies
pip install flask flask-cors flask-sqlalchemy python-dotenv requests pillow

# 2. Start the API (creates dr_diagnosis.db automatically)
cd api
python app.py

# 3. Open the frontend (new terminal)
cd frontend
python -m http.server 5500

# 4. Open browser → http://localhost:5500
```

That's it. No database install needed.

---

## Project Structure

```
diabetic_retinopathy_sqlite/
├── api/
│   ├── app.py              ← Flask app (SQLite, auto-creates DB)
│   ├── models/schema.py    ← SQLAlchemy ORM models
│   └── routes/
│       ├── diagnosis.py    ← POST /api/diagnose (image upload)
│       ├── patients.py     ← CRUD /api/patients
│       ├── iot.py          ← POST /api/iot/reading
│       └── stats.py        ← GET /api/stats
├── database/
│   ├── schema_sqlite.sql   ← SQLite schema (reference)
│   └── init_sqlite.py      ← Optional manual DB init
├── frontend/
│   ├── index.html          ← Dashboard (patients, charts)
│   ├── upload.html         ← Drag-drop image diagnosis
│   └── assets/style.css
├── iot/
│   └── simulator.py        ← Real-time vitals simulator
├── ml/
│   ├── model.py            ← EfficientNetB3 CNN architecture
│   ├── train.py            ← Training pipeline
│   ├── preprocess.py       ← CLAHE + augmentation pipeline
│   └── evaluate.py         ← QWK metric + confusion matrix
├── requirements.txt
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | API status check |
| POST | /api/diagnose | Upload retinal image → DR prediction |
| GET | /api/patients | List all patients |
| POST | /api/patients | Register new patient |
| GET | /api/patients/:id | Patient + diagnosis history |
| POST | /api/iot/reading | Ingest IoT vitals |
| GET | /api/iot/readings/:id | IoT history for patient |
| GET | /api/stats | Dashboard statistics |

---

## DR Severity Stages

| Stage | Label | Risk |
|-------|-------|------|
| 0 | No DR | Low |
| 1 | Mild DR | Low-Moderate |
| 2 | Moderate DR | Moderate |
| 3 | Severe DR | High |
| 4 | Proliferative DR | Critical |

---

## Tech Stack
- **ML**: TensorFlow, Keras, EfficientNetB3, CLAHE preprocessing
- **API**: Python, Flask, SQLAlchemy
- **Database**: SQLite (built into Python)
- **Frontend**: HTML5, CSS3, Chart.js
- **IoT**: Python real-time vitals simulator

## Optional — Run IoT Simulator
```powershell
# New terminal
python iot/simulator.py
```
Streams live patient vitals with alert detection to the API.

## Push to GitHub
```powershell
git init
git add .
git commit -m "Diabetic Retinopathy Diagnosis System — CNN + Flask + SQLite"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/diabetic-retinopathy-diagnosis.git
git push -u origin main
```
