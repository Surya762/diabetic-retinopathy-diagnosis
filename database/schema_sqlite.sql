-- =============================================================
-- Diabetic Retinopathy Diagnosis System — SQLite Schema
-- Author  : Bairedla Jaya Surya
-- Zero setup — runs inside Python with no extra install
-- Usage   : python database/init_sqlite.py
-- =============================================================

CREATE TABLE IF NOT EXISTS patients (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL,
    age             INTEGER NOT NULL,
    gender          TEXT    NOT NULL CHECK (gender IN ('Male','Female','Other')),
    phone           TEXT,
    email           TEXT,
    diabetes_years  REAL,
    hba1c           REAL,
    created_at      TEXT    DEFAULT (datetime('now')),
    updated_at      TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS retinal_images (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER REFERENCES patients(id) ON DELETE CASCADE,
    filename     TEXT NOT NULL,
    file_path    TEXT NOT NULL,
    eye_side     TEXT CHECK (eye_side IN ('L','R')),
    image_width  INTEGER,
    image_height INTEGER,
    file_size_kb INTEGER,
    uploaded_at  TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS diagnoses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id          INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    image_path          TEXT    NOT NULL,
    eye_side            TEXT    CHECK (eye_side IN ('L','R')),
    predicted_stage     INTEGER NOT NULL CHECK (predicted_stage BETWEEN 0 AND 4),
    stage_label         TEXT,
    confidence          REAL,
    risk_level          TEXT,
    prob_no_dr          REAL,
    prob_mild           REAL,
    prob_moderate       REAL,
    prob_severe         REAL,
    prob_proliferative  REAL,
    diagnosed_at        TEXT DEFAULT (datetime('now')),
    reviewed_by         TEXT,
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS iot_readings (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id          INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    device_id           TEXT    NOT NULL,
    blood_glucose       REAL,
    blood_pressure_sys  INTEGER,
    blood_pressure_dia  INTEGER,
    heart_rate          INTEGER,
    temperature         REAL,
    alert_flags         TEXT,
    recorded_at         TEXT DEFAULT (datetime('now'))
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_diagnoses_patient ON diagnoses(patient_id);
CREATE INDEX IF NOT EXISTS idx_diagnoses_stage   ON diagnoses(predicted_stage);
CREATE INDEX IF NOT EXISTS idx_iot_patient       ON iot_readings(patient_id);
CREATE INDEX IF NOT EXISTS idx_patients_name     ON patients(name);

-- Seed data
INSERT OR IGNORE INTO patients (id, name, age, gender, diabetes_years, hba1c) VALUES
    (1, 'Ravi Kumar',    54, 'Male',   12.0, 8.2),
    (2, 'Lakshmi Devi',  61, 'Female',  7.5, 7.9),
    (3, 'Srinivas Rao',  47, 'Male',   15.0, 9.1),
    (4, 'Padma Reddy',   58, 'Female',  5.0, 7.2),
    (5, 'Venkat Naidu',  65, 'Male',   20.0, 10.3);
