from flask import Blueprint, request, jsonify
iot_bp = Blueprint("iot", __name__)

@iot_bp.route("/iot/reading", methods=["POST"])
def ingest():
    from models.schema import db, IoTReading, Patient
    data = request.get_json()
    if not data or not data.get("device_id") or not data.get("patient_id"):
        return jsonify({"error":"device_id and patient_id required"}), 400
    p = db.session.get(Patient, int(data["patient_id"]))
    if not p: return jsonify({"error":"Patient not found"}), 404
    r = IoTReading(patient_id=int(data["patient_id"]),device_id=data["device_id"],blood_glucose=data.get("blood_glucose"),blood_pressure_sys=data.get("blood_pressure_sys"),blood_pressure_dia=data.get("blood_pressure_dia"),heart_rate=data.get("heart_rate"),temperature=data.get("temperature"))
    db.session.add(r); db.session.commit()
    alerts = []
    if r.blood_glucose and r.blood_glucose > 180: alerts.append("High blood glucose")
    if r.blood_pressure_sys and r.blood_pressure_sys > 140: alerts.append("High BP")
    res = r.to_dict(); res["alerts"] = alerts; res["status"] = "warning" if alerts else "normal"
    return jsonify(res), 201

@iot_bp.route("/iot/readings/<int:pid>", methods=["GET"])
def get_readings(pid):
    from models.schema import IoTReading
    rows = IoTReading.query.filter_by(patient_id=pid).order_by(IoTReading.recorded_at.desc()).limit(50).all()
    return jsonify({"patient_id":pid,"count":len(rows),"readings":[r.to_dict() for r in rows]}), 200
