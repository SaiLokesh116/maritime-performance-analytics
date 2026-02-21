# =====================================================
# Maritime Performance Analytics Project
# Flipkart Data Science Internship
# =====================================================

# -----------------------------
# 1. Import Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(21)   # changed seed for originality

# -----------------------------
# 2. Dataset A – Vessel Specs
# -----------------------------
record_count = 100

vessel_specs = pd.DataFrame({
    "Vessel_ID": [f"VES_{i:03d}" for i in range(record_count)],
    "Type": np.random.choice(
        ["Cargo", "Naval", "Submarine", "Tanker", "Passenger"], record_count),
    "Engine_Power_HP": np.random.randint(2500, 21000, record_count),
    "Fuel_Type": np.random.choice(["Diesel", "Hybrid", "Nuclear"], record_count),
    "Max_Depth_m": np.random.randint(120, 650, record_count),
    "Load_Capacity_tons": np.random.randint(700, 21000, record_count)
})

# -----------------------------
# Dataset B – Navigation Logs
# -----------------------------
navigation_logs = pd.DataFrame({
    "Vessel_ID": vessel_specs["Vessel_ID"],
    "Timestamp": pd.date_range(start="2025-01-01", periods=record_count, freq="h"),
    "Latitude": np.random.uniform(-65, 65, record_count),
    "Longitude": np.random.uniform(-180, 180, record_count),
    "Speed_knots": np.random.uniform(9, 36, record_count),
    "Engine_RPM": np.random.randint(850, 3100, record_count),
    "Depth_m": np.random.randint(25, 420, record_count),
    "Distance_nm": np.random.uniform(60, 520, record_count),
    "Course_Deviation_deg": np.random.uniform(0, 18, record_count)
})

# -----------------------------
# Dataset C – Environmental Data
# -----------------------------
environment_data = pd.DataFrame({
    "Vessel_ID": vessel_specs["Vessel_ID"],
    "Wave_Height_m": np.random.uniform(0.3, 6.5, record_count),
    "Sea_Temp_C": np.random.uniform(3, 31, record_count),
    "Current_Direction_deg": np.random.uniform(0, 360, record_count),
    "Wind_Speed_knots": np.random.uniform(4, 52, record_count),
    "Visibility_km": np.random.uniform(1, 22, record_count),
    "Storm_Probability": np.random.uniform(0, 1, record_count)
})

# -----------------------------
# Dataset D – Fuel Usage
# -----------------------------
fuel_logs = pd.DataFrame({
    "Vessel_ID": vessel_specs["Vessel_ID"],
    "Fuel_Used_per_hr_l": np.random.uniform(220, 2100, record_count),
    "Fuel_Used_per_nm_l": np.random.uniform(6, 48, record_count),
    "Fuel_Cost_USD": np.random.uniform(600, 11000, record_count),
    "Load_Weight_tons": np.random.uniform(300, 18500, record_count)
})

# -----------------------------
# Dataset E – Maintenance Logs
# -----------------------------
maintenance_logs = pd.DataFrame({
    "Vessel_ID": vessel_specs["Vessel_ID"],
    "Maintenance_Type": np.random.choice(
        ["Engine", "Hull", "Navigation", "Electrical"], record_count),
    "Failure_Code": np.random.randint(150, 999, record_count),
    "Repair_Time_hr": np.random.uniform(3, 70, record_count),
    "Incident_Type": np.random.choice(["None", "Minor", "Major"], record_count),
    "Risk_Category": np.random.choice(["Low", "Medium", "High"], record_count)
})

# -----------------------------
# 3. Merge Datasets (clean style)
# -----------------------------
master = (
    vessel_specs
    .merge(navigation_logs, on="Vessel_ID")
    .merge(environment_data, on="Vessel_ID")
    .merge(fuel_logs, on="Vessel_ID")
    .merge(maintenance_logs, on="Vessel_ID")
)

# -----------------------------
# 4. KPI Engineering
# -----------------------------

# Avoid division by zero
master["Nm_per_Liter"] = master["Distance_nm"] / (
    master["Fuel_Used_per_hr_l"] + 1e-6
)

master["Fuel_Efficiency_Score"] = (
    master["Speed_knots"] * 10
) / (master["Fuel_Used_per_nm_l"] + 1)

master["Vessel_Utilization_Rate"] = (
    master["Load_Weight_tons"] /
    (master["Load_Capacity_tons"] + 1)
)

master["Delay_Hours_Environment"] = (
    master["Wave_Height_m"] *
    master["Storm_Probability"] * 4.5
)

master["Depth_Speed_Eff_Index"] = (
    master["Depth_m"] /
    (master["Speed_knots"] + 0.1)
)

master["Storm_Risk_Index"] = (
    master["Wind_Speed_knots"] *
    master["Storm_Probability"]
)

master["Engine_Health_Score"] = (
    100 - (master["Repair_Time_hr"] / 70 * 100)
)

# -----------------------------
# 5. Route Risk Classification
# -----------------------------
risk_indicator = (
    master["Wave_Height_m"]
    + (master["Wind_Speed_knots"] / 12)
    + (master["Storm_Probability"] * 6)
    + (master["Course_Deviation_deg"] / 6)
)

master["Route_Risk_Level"] = pd.cut(
    risk_indicator,
    bins=[-1, 5.5, 9, 100],
    labels=["Low", "Medium", "High"]
)

# -----------------------------
# 6. Exploratory Analysis
# -----------------------------
print("\nSummary Statistics")
print(master.describe())

print("\nRoute Risk Distribution")
print(master["Route_Risk_Level"].value_counts())

# -----------------------------
# 7. Visualizations
# -----------------------------

plt.figure()
plt.scatter(master["Wave_Height_m"], master["Speed_knots"])
plt.xlabel("Wave Height (m)")
plt.ylabel("Speed (knots)")
plt.title("Impact of Wave Height on Vessel Speed")
plt.show()

plt.figure()
master.groupby("Type")["Fuel_Efficiency_Score"].mean().plot(kind="bar")
plt.title("Average Fuel Efficiency by Vessel Type")
plt.ylabel("Efficiency Score")
plt.show()

# -----------------------------
# 8. Export Outputs
# -----------------------------
master.to_csv("maritime_master_dataset.csv", index=False)
master.to_excel("maritime_cleaned_dataset.xlsx", index=False)

print("\n✅ Maritime analytics pipeline executed successfully!")