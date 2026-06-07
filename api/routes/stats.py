from flask import Blueprint, jsonify
stats_bp = Blueprint("stats", __name__)

@stats_bp.route("/stats", methods=["GET"])
def get_stats():
    from models.schema import db, Patient, Diagnosis, IoTReading
    from sqlalchemy import func
    stage_counts = db.session.query(Diagnosis.predicted_stage, func.count(Diagnosis.id)).group_by(Diagnosis.predicted_stage).all()
    labels = ["No DR","Mild","Moderate","Severe","Proliferative"]
    return jsonify({"total_patients":Patient.query.count(),"total_diagnoses":Diagnosis.query.count(),"high_risk_cases":Diagnosis.query.filter(Diagnosis.predicted_stage >= 3).count(),"avg_confidence":round(float(db.session.query(func.avg(Diagnosis.confidence)).scalar() or 0),1),"stage_distribution":{labels[s]:c for s,c in stage_counts if 0<=s<=4},"total_iot_readings":IoTReading.query.count()}), 200
