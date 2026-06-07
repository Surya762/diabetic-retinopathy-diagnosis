import os, uuid
from datetime import datetime
import numpy as np
from flask import Blueprint, request, jsonify

diagnosis_bp = Blueprint("diagnosis", __name__)
ALLOWED = {"png","jpg","jpeg","tiff","bmp"}

def allowed(f): return "." in f and f.rsplit(".",1)[1].lower() in ALLOWED

def mock_prediction():
    probs = np.random.dirichlet(np.ones(5)*0.5).tolist()
    stage = int(np.argmax(probs))
    labels = ["No DR","Mild DR","Moderate DR","Severe DR","Proliferative DR"]
    risks  = ["Low","Low-Moderate","Moderate","High","Critical"]
    return {"predicted_class":stage,"label":labels[stage],"confidence":round(max(probs)*100,2),"risk_level":risks[stage],"demo_mode":True,"all_stages":[{"stage":i,"label":labels[i],"probability":round(p*100,2)} for i,p in enumerate(probs)]}

@diagnosis_bp.route("/diagnose", methods=["POST"])
def diagnose():
    if "image" not in request.files: return jsonify({"error":"No image"}), 400
    file = request.files["image"]
    if not file.filename or not allowed(file.filename): return jsonify({"error":"Invalid file"}), 400
    os.makedirs("./uploads", exist_ok=True)
    ext = file.filename.rsplit(".",1)[1].lower()
    fname = f"{uuid.uuid4().hex}.{ext}"
    file.save(f"./uploads/{fname}")
    result = mock_prediction()
    result["image_filename"] = fname
    result["eye_side"]       = request.form.get("eye_side","Unknown")
    result["timestamp"]      = datetime.utcnow().isoformat()
    return jsonify(result), 200
