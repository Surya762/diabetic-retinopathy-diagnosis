import os
from flask import Flask, jsonify
from flask_cors import CORS

def create_app():
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path  = os.path.join(base_dir, "dr_diagnosis.db")
    app.config["SQLALCHEMY_DATABASE_URI"]        = f"sqlite:///{db_path}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["MAX_CONTENT_LENGTH"]             = 16 * 1024 * 1024
    from models.schema import db
    db.init_app(app)
    with app.app_context():
        from models.schema import Patient, Diagnosis, IoTReading
        db.create_all()
        if Patient.query.count() == 0:
            db.session.add_all([
                Patient(name="Ravi Kumar",   age=54, gender="Male",   diabetes_years=12.0, hba1c=8.2),
                Patient(name="Lakshmi Devi", age=61, gender="Female", diabetes_years=7.5,  hba1c=7.9),
                Patient(name="Srinivas Rao", age=47, gender="Male",   diabetes_years=15.0, hba1c=9.1),
                Patient(name="Padma Reddy",  age=58, gender="Female", diabetes_years=5.0,  hba1c=7.2),
                Patient(name="Venkat Naidu", age=65, gender="Male",   diabetes_years=20.0, hba1c=10.3),
            ])
            db.session.commit()
            print("Seeded 5 demo patients.")
        from routes.diagnosis import diagnosis_bp
        from routes.patients  import patients_bp
        from routes.iot       import iot_bp
        from routes.stats     import stats_bp
        app.register_blueprint(diagnosis_bp, url_prefix="/api")
        app.register_blueprint(patients_bp,  url_prefix="/api")
        app.register_blueprint(iot_bp,       url_prefix="/api")
        app.register_blueprint(stats_bp,     url_prefix="/api")
    @app.route("/health")
    def health():
        return jsonify({"status":"ok","db":"sqlite","service":"DR Diagnosis API"})
    @app.errorhandler(404)
    def not_found(e): return jsonify({"error":"Not found"}), 404
    @app.errorhandler(500)
    def server_error(e): return jsonify({"error":str(e)}), 500
    return app

app = create_app()

if __name__ == "__main__":
    print("DR Diagnosis API -> http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
