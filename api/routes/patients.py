from flask import Blueprint, request, jsonify
patients_bp = Blueprint("patients", __name__)

@patients_bp.route("/patients", methods=["GET"])
def list_patients():
    from models.schema import Patient
    search   = request.args.get("search","")
    page     = int(request.args.get("page",1))
    per_page = int(request.args.get("per_page",20))
    query = Patient.query
    if search:
        query = query.filter(Patient.name.ilike(f"%{search}%"))
    paged = query.order_by(Patient.created_at.desc()).paginate(page=page,per_page=per_page,error_out=False)
    return jsonify({"patients":[p.to_dict() for p in paged.items],"total":paged.total,"page":page,"pages":paged.pages}), 200

@patients_bp.route("/patients", methods=["POST"])
def create_patient():
    from models.schema import db, Patient
    data = request.get_json()
    if not data or not data.get("name") or not data.get("age") or not data.get("gender"):
        return jsonify({"error":"name, age, gender required"}), 400
    p = Patient(name=data["name"],age=int(data["age"]),gender=data["gender"],phone=data.get("phone"),email=data.get("email"),diabetes_years=data.get("diabetes_years"),hba1c=data.get("hba1c"))
    db.session.add(p); db.session.commit()
    return jsonify(p.to_dict()), 201

@patients_bp.route("/patients/<int:pid>", methods=["GET"])
def get_patient(pid):
    from models.schema import db, Patient, Diagnosis
    p = db.session.get(Patient, pid)
    if not p: return jsonify({"error":"Not found"}), 404
    data = p.to_dict()
    data["diagnoses"] = [d.to_dict() for d in Diagnosis.query.filter_by(patient_id=pid).all()]
    return jsonify(data), 200
