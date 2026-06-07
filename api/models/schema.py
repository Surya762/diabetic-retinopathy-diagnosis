from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class Patient(db.Model):
    __tablename__ = "patients"
    id             = db.Column(db.Integer, primary_key=True)
    name           = db.Column(db.String(120), nullable=False)
    age            = db.Column(db.Integer, nullable=False)
    gender         = db.Column(db.String(10), nullable=False)
    phone          = db.Column(db.String(20))
    email          = db.Column(db.String(120))
    diabetes_years = db.Column(db.Float)
    hba1c          = db.Column(db.Float)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)
    diagnoses      = db.relationship("Diagnosis",  back_populates="patient", cascade="all, delete-orphan")
    iot_readings   = db.relationship("IoTReading", back_populates="patient", cascade="all, delete-orphan")
    def to_dict(self):
        return {"id":self.id,"name":self.name,"age":self.age,"gender":self.gender,"phone":self.phone,"email":self.email,"diabetes_years":self.diabetes_years,"hba1c":self.hba1c,"created_at":self.created_at.isoformat()}

class Diagnosis(db.Model):
    __tablename__ = "diagnoses"
    id                 = db.Column(db.Integer, primary_key=True)
    patient_id         = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)
    image_path         = db.Column(db.String(300), nullable=False)
    eye_side           = db.Column(db.String(5))
    predicted_stage    = db.Column(db.Integer, nullable=False)
    stage_label        = db.Column(db.String(50))
    confidence         = db.Column(db.Float)
    risk_level         = db.Column(db.String(20))
    diagnosed_at       = db.Column(db.DateTime, default=datetime.utcnow)
    patient            = db.relationship("Patient", back_populates="diagnoses")
    def to_dict(self):
        return {"id":self.id,"patient_id":self.patient_id,"eye_side":self.eye_side,"predicted_stage":self.predicted_stage,"stage_label":self.stage_label,"confidence":self.confidence,"risk_level":self.risk_level,"diagnosed_at":self.diagnosed_at.isoformat()}

class IoTReading(db.Model):
    __tablename__ = "iot_readings"
    id                 = db.Column(db.Integer, primary_key=True)
    patient_id         = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)
    device_id          = db.Column(db.String(60), nullable=False)
    blood_glucose      = db.Column(db.Float)
    blood_pressure_sys = db.Column(db.Integer)
    blood_pressure_dia = db.Column(db.Integer)
    heart_rate         = db.Column(db.Integer)
    temperature        = db.Column(db.Float)
    recorded_at        = db.Column(db.DateTime, default=datetime.utcnow)
    patient            = db.relationship("Patient", back_populates="iot_readings")
    def to_dict(self):
        return {"id":self.id,"patient_id":self.patient_id,"device_id":self.device_id,"blood_glucose":self.blood_glucose,"blood_pressure":f"{self.blood_pressure_sys}/{self.blood_pressure_dia}","heart_rate":self.heart_rate,"temperature":self.temperature,"recorded_at":self.recorded_at.isoformat()}
