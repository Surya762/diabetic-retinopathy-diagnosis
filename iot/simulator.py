"""
iot/simulator.py
IoT device simulator — sends realistic patient vitals to the Flask API
at configurable intervals, mimicking real-time remote monitoring hardware.

Usage:
    python iot/simulator.py --api_url http://localhost:5000 --interval 5
"""

import time
import random
import argparse
import requests
from datetime import datetime


API_URL = "http://localhost:5000"
INTERVAL_SECONDS = 5


# Simulated patient profiles with baseline vitals
PATIENTS = [
    {"id": 1, "name": "Ravi Kumar",   "device": "DEV-001",
     "glucose_base": 160, "bp_base": (130, 85), "hr_base": 78},
    {"id": 2, "name": "Lakshmi Devi", "device": "DEV-002",
     "glucose_base": 145, "bp_base": (125, 80), "hr_base": 72},
    {"id": 3, "name": "Srinivas Rao", "device": "DEV-003",
     "glucose_base": 195, "bp_base": (145, 92), "hr_base": 85},
    {"id": 4, "name": "Padma Reddy",  "device": "DEV-004",
     "glucose_base": 130, "bp_base": (118, 76), "hr_base": 70},
    {"id": 5, "name": "Venkat Naidu", "device": "DEV-005",
     "glucose_base": 220, "bp_base": (155, 98), "hr_base": 90},
]


def generate_reading(patient: dict) -> dict:
    """
    Generate a realistic vitals reading with natural variation
    around the patient's baseline values.
    """
    glucose = patient["glucose_base"] + random.gauss(0, 15)
    sys_bp  = patient["bp_base"][0]  + random.gauss(0, 6)
    dia_bp  = patient["bp_base"][1]  + random.gauss(0, 4)
    hr      = patient["hr_base"]     + random.gauss(0, 5)
    temp    = 36.8 + random.gauss(0, 0.3)

    # Occasional spike to simulate post-meal glucose
    if random.random() < 0.1:
        glucose += random.uniform(30, 60)

    return {
        "patient_id":        patient["id"],
        "device_id":         patient["device"],
        "blood_glucose":     round(max(60, glucose), 1),
        "blood_pressure_sys": int(max(80, min(200, sys_bp))),
        "blood_pressure_dia": int(max(50, min(120, dia_bp))),
        "heart_rate":        int(max(40, min(150, hr))),
        "temperature":       round(max(35.0, min(40.0, temp)), 1)
    }


def send_reading(reading: dict, api_url: str) -> bool:
    """POST a vitals reading to the API and print result."""
    try:
        response = requests.post(
            f"{api_url}/api/iot/reading",
            json=reading,
            timeout=5
        )
        data = response.json()
        ts = datetime.now().strftime("%H:%M:%S")
        status = data.get("status", "ok")
        alerts = data.get("alerts", [])
        alert_str = f"  ⚠ ALERT: {', '.join(alerts)}" if alerts else ""
        print(
            f"[{ts}] Patient {reading['patient_id']} ({reading['device_id']}) "
            f"Glucose: {reading['blood_glucose']} mg/dL | "
            f"BP: {reading['blood_pressure_sys']}/{reading['blood_pressure_dia']} | "
            f"HR: {reading['heart_rate']} bpm | "
            f"Status: {status}{alert_str}"
        )
        return True
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Cannot connect to {api_url}. Is the Flask API running?")
        return False
    except Exception as e:
        print(f"ERROR sending reading: {e}")
        return False


def run_simulator(api_url: str = API_URL, interval: int = INTERVAL_SECONDS,
                  max_readings: int = None):
    """
    Main simulator loop.

    Args:
        api_url:      Flask API base URL
        interval:     Seconds between each reading batch
        max_readings: Stop after N total readings (None = run forever)
    """
    print(f"IoT Simulator started — sending to {api_url} every {interval}s")
    print(f"Monitoring {len(PATIENTS)} patients\n")

    count = 0
    try:
        while True:
            for patient in PATIENTS:
                reading = generate_reading(patient)
                send_reading(reading, api_url)
                count += 1
                if max_readings and count >= max_readings:
                    print(f"\nSimulator stopped after {count} readings.")
                    return
            print()
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\nSimulator stopped by user. Total readings sent: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DR IoT Device Simulator")
    parser.add_argument("--api_url",  type=str, default=API_URL)
    parser.add_argument("--interval", type=int, default=INTERVAL_SECONDS,
                        help="Seconds between readings")
    parser.add_argument("--max",      type=int, default=None,
                        help="Stop after N readings")
    args = parser.parse_args()

    run_simulator(api_url=args.api_url, interval=args.interval,
                  max_readings=args.max)
