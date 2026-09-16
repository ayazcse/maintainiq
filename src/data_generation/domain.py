"""
Domain reference data for the Nova Manufacturing Group simulation.

Every machine type carries physically-motivated parameters that drive the
simulation in `simulate.py`:

  - sensor baselines / noise (what a healthy machine reads)
  - wear sensitivity per sensor (how much each sensor drifts as the machine
    degrades — e.g. CNC spindles show vibration drift before hydraulic
    presses show pressure drift)
  - wear accumulation rate (how fast load/usage degrades the machine)
  - plausible failure modes for that machine class
  - rated production capacity (units/hour) for production-relevant types

These numbers are illustrative engineering assumptions used to produce a
*coherent, correlated* synthetic dataset — not measurements of any real
factory. See docs/data_generation.md for the full rationale.
"""
from __future__ import annotations

PLANTS = [
    {"plant_id": "P01", "plant_name": "Plant A - Pune",      "city": "Pune",      "state": "Maharashtra",  "climate": "moderate"},
    {"plant_id": "P02", "plant_name": "Plant B - Chennai",    "city": "Chennai",   "state": "Tamil Nadu",   "climate": "hot_humid"},
    {"plant_id": "P03", "plant_name": "Plant C - Ludhiana",   "city": "Ludhiana",  "state": "Punjab",       "climate": "dry_variable"},
    {"plant_id": "P04", "plant_name": "Plant D - Pantnagar",  "city": "Pantnagar", "state": "Uttarakhand",  "climate": "humid_cool"},
]

CLIMATE_PARAMS = {
    # (ambient_temp_mean_C, ambient_temp_std, humidity_mean_pct, humidity_std, seasonal_amplitude_C)
    "moderate":      dict(temp_mean=27.0, temp_std=4.0, hum_mean=55.0, hum_std=10.0, seasonal_amp=6.0),
    "hot_humid":     dict(temp_mean=31.0, temp_std=3.0, hum_mean=72.0, hum_std=8.0,  seasonal_amp=4.0),
    "dry_variable":  dict(temp_mean=26.0, temp_std=6.5, hum_mean=38.0, hum_std=12.0, seasonal_amp=11.0),
    "humid_cool":    dict(temp_mean=23.0, temp_std=5.0, hum_mean=65.0, hum_std=11.0, seasonal_amp=8.0),
}

MANUFACTURERS = ["Siemens", "Bosch Rexroth", "Kirloskar", "Mitsubishi Electric", "ABB", "L&T MHI", "Grundfos", "Atlas Copco"]

# --- Machine types -----------------------------------------------------
# wear_rate_base: mean fractional wear accumulated per operating hour at 100% load
# sensor "wear_effect": how many units the sensor drifts per unit of wear (0..1)
MACHINE_TYPES = {
    "CNC_Machine": {
        "category": "Precision Machining",
        "capacity_units_per_hour": 45,
        "wear_rate_base": 0.000060,
        "maintenance_interval_days": 45,
        "sensors": {
            "vibration_mm_s":       dict(base=2.2, noise=0.25, load_effect=0.9,  wear_effect=9.0),
            "temperature_c":        dict(base=48.0, noise=2.0, load_effect=10.0, wear_effect=14.0),
            "pressure_bar":         dict(base=6.0, noise=0.3,  load_effect=0.4,  wear_effect=-0.6),
            "rotational_speed_rpm": dict(base=3200, noise=40,  load_effect=-80,  wear_effect=-260),
            "acoustic_db":          dict(base=68.0, noise=2.0, load_effect=4.0,  wear_effect=13.0),
            "power_kw":             dict(base=7.5, noise=0.4,  load_effect=5.5,  wear_effect=2.8),
        },
        "failure_modes": [("Spindle_Bearing_Failure", 0.42), ("Tool_Wear_Fault", 0.28),
                           ("Electrical_Fault", 0.16), ("Coolant_System_Fault", 0.14)],
    },
    "Hydraulic_Press": {
        "category": "Forming",
        "capacity_units_per_hour": 30,
        "wear_rate_base": 0.000075,
        "maintenance_interval_days": 35,
        "sensors": {
            "vibration_mm_s":       dict(base=3.0, noise=0.3, load_effect=1.4,  wear_effect=6.0),
            "temperature_c":        dict(base=55.0, noise=2.5, load_effect=13.0, wear_effect=10.0),
            "pressure_bar":         dict(base=180.0, noise=5.0, load_effect=15.0, wear_effect=-38.0),
            "rotational_speed_rpm": dict(base=0, noise=0, load_effect=0, wear_effect=0),  # not applicable
            "acoustic_db":          dict(base=74.0, noise=2.5, load_effect=5.0,  wear_effect=9.0),
            "power_kw":             dict(base=18.0, noise=1.0, load_effect=9.0,  wear_effect=4.5),
        },
        "failure_modes": [("Hydraulic_Seal_Failure", 0.48), ("Pressure_Loss_Fault", 0.26),
                           ("Structural_Fatigue", 0.14), ("Electrical_Fault", 0.12)],
    },
    "Compressor": {
        "category": "Utilities",
        "capacity_units_per_hour": 0,   # not a production-unit machine
        "wear_rate_base": 0.000055,
        "maintenance_interval_days": 50,
        "sensors": {
            "vibration_mm_s":       dict(base=2.6, noise=0.25, load_effect=0.7, wear_effect=7.5),
            "temperature_c":        dict(base=62.0, noise=3.0, load_effect=16.0, wear_effect=16.0),
            "pressure_bar":         dict(base=9.5, noise=0.4, load_effect=1.6, wear_effect=-1.8),
            "rotational_speed_rpm": dict(base=2900, noise=35, load_effect=-40, wear_effect=-190),
            "acoustic_db":          dict(base=76.0, noise=2.2, load_effect=4.5, wear_effect=11.0),
            "power_kw":             dict(base=22.0, noise=1.2, load_effect=11.0, wear_effect=5.5),
        },
        "failure_modes": [("Overheating", 0.36), ("Motor_Burnout", 0.24),
                           ("Belt_Failure", 0.22), ("Sensor_Fault", 0.18)],
    },
    "Industrial_Pump": {
        "category": "Fluid Transfer",
        "capacity_units_per_hour": 0,
        "wear_rate_base": 0.000050,
        "maintenance_interval_days": 55,
        "sensors": {
            "vibration_mm_s":       dict(base=2.0, noise=0.2, load_effect=0.6, wear_effect=10.5),
            "temperature_c":        dict(base=45.0, noise=2.0, load_effect=8.0, wear_effect=9.0),
            "pressure_bar":         dict(base=5.5, noise=0.3, load_effect=1.1, wear_effect=-1.4),
            "rotational_speed_rpm": dict(base=1750, noise=25, load_effect=-25, wear_effect=-95),
            "acoustic_db":          dict(base=70.0, noise=2.0, load_effect=3.5, wear_effect=12.0),
            "power_kw":             dict(base=11.0, noise=0.6, load_effect=6.0, wear_effect=3.2),
        },
        "failure_modes": [("Cavitation_Damage", 0.30), ("Seal_Failure", 0.30),
                           ("Bearing_Failure", 0.26), ("Blockage", 0.14)],
    },
    "Conveyor_System": {
        "category": "Material Handling",
        "capacity_units_per_hour": 90,
        "wear_rate_base": 0.000040,
        "maintenance_interval_days": 60,
        "sensors": {
            "vibration_mm_s":       dict(base=1.6, noise=0.2, load_effect=0.5, wear_effect=6.5),
            "temperature_c":        dict(base=38.0, noise=1.8, load_effect=6.0, wear_effect=7.0),
            "pressure_bar":         dict(base=1.0, noise=0.1, load_effect=0.05, wear_effect=-0.1),
            "rotational_speed_rpm": dict(base=850, noise=15, load_effect=-15, wear_effect=-60),
            "acoustic_db":          dict(base=64.0, noise=2.0, load_effect=3.0, wear_effect=10.0),
            "power_kw":             dict(base=5.5, noise=0.3, load_effect=3.2, wear_effect=2.0),
        },
        "failure_modes": [("Belt_Failure", 0.44), ("Motor_Burnout", 0.22),
                           ("Blockage", 0.20), ("Sensor_Fault", 0.14)],
    },
    "Industrial_Motor": {
        "category": "Drive Systems",
        "capacity_units_per_hour": 0,
        "wear_rate_base": 0.000058,
        "maintenance_interval_days": 40,
        "sensors": {
            "vibration_mm_s":       dict(base=2.4, noise=0.22, load_effect=0.8, wear_effect=8.5),
            "temperature_c":        dict(base=58.0, noise=2.6, load_effect=14.0, wear_effect=15.0),
            "pressure_bar":         dict(base=0.0, noise=0.0, load_effect=0.0, wear_effect=0.0),
            "rotational_speed_rpm": dict(base=1480, noise=20, load_effect=-20, wear_effect=-140),
            "acoustic_db":          dict(base=71.0, noise=2.1, load_effect=4.0, wear_effect=11.5),
            "power_kw":             dict(base=15.0, noise=0.8, load_effect=8.5, wear_effect=4.8),
        },
        "failure_modes": [("Motor_Burnout", 0.34), ("Bearing_Failure", 0.30),
                           ("Electrical_Fault", 0.22), ("Overheating", 0.14)],
    },
}

CRITICALITY_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
CRITICALITY_WEIGHTS = [0.20, 0.35, 0.30, 0.15]

MAINTENANCE_TYPES = ["PREVENTIVE", "PREDICTIVE_INSPECTION", "CORRECTIVE", "EMERGENCY", "OVERHAUL"]

SEVERITY_LEVELS = ["MINOR", "MODERATE", "MAJOR", "CRITICAL"]

PRODUCTS = [
    {"product_id": "PRD-01", "product_name": "Precision Shaft Assembly"},
    {"product_id": "PRD-02", "product_name": "Hydraulic Manifold Block"},
    {"product_id": "PRD-03", "product_name": "Gearbox Housing"},
    {"product_id": "PRD-04", "product_name": "Sheet Metal Bracket"},
    {"product_id": "PRD-05", "product_name": "Bearing Sleeve"},
    {"product_id": "PRD-06", "product_name": "Motor Mount Plate"},
]

TECHNICIANS = [f"TECH-{i:03d}" for i in range(1, 41)]
