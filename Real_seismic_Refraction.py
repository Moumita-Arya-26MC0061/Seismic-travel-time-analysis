import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Automatically find the folder where this script is saved
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "koenigsee.sgt")

# Download the dataset automatically if it is not in the folder
if not os.path.exists(file_path):
    url = "https://raw.githubusercontent.com/gimli-org/example-data/master/traveltime/koenigsee.sgt"
    print("Downloading koenigsee.sgt...")
    urllib.request.urlretrieve(url, file_path)
    print("Download complete!")

with open(file_path, "r") as f:
    lines = [line.strip() for line in f if line.strip()]
# Top section: Sensor coordinates (x, z)
n_sensors = int(lines[0].split()[0])
sensor_lines = lines[2 : 2 + n_sensors]
sensors = np.array([[float(val) for val in row.split()[:2]] for row in sensor_lines])

# Bottom section: Travel-time picks (shot s, geophone g, travel time t)
data_start = 2 + n_sensors
n_data = int(lines[data_start].split()[0])
pick_lines = lines[data_start + 2 : data_start + 2 + n_data]

picks = []
for row in pick_lines:
    parts = row.split()
    s_idx = int(parts[0]) - 1  # Convert 1-based index to Python 0-based index
    g_idx = int(parts[1]) - 1
    t_val = float(parts[2])    # Travel time in seconds
    picks.append((s_idx, g_idx, t_val))

# Put into a Pandas DataFrame
df = pd.DataFrame(picks, columns=["Shot_ID", "Geophone_ID", "Time_s"])

# Attach real x-positions (in meters) and calculate source-receiver Offset
df["Shot_x"] = sensors[df["Shot_ID"], 0]
df["Geo_x"] = sensors[df["Geophone_ID"], 0]
df["Offset_m"] = np.abs(df["Geo_x"] - df["Shot_x"])

print(f"Loaded {len(df)} real field picks from {df['Shot_ID'].nunique()} shots.")

# ---------------------------------------------------------
# 2. Pick One Shot (the first shot at the start of the line)
# ---------------------------------------------------------
first_shot_id = df["Shot_ID"].min()
shot_df = df[df["Shot_ID"] == first_shot_id].sort_values("Offset_m")

# Separate Direct Wave (near offsets) and Refracted Wave (far offsets)
# Tip: Look at the plotted curve first; adjust split_offset if the bend is elsewhere
split_offset = 15.0  # meters
direct = shot_df[shot_df["Offset_m"] <= split_offset]
refracted = shot_df[shot_df["Offset_m"] > split_offset]

# Fit straight lines (t = slope * x + intercept)
m1, c1 = np.polyfit(direct["Offset_m"], direct["Time_s"], 1)
m2, t_i = np.polyfit(refracted["Offset_m"], refracted["Time_s"], 1)

# Calculate velocities (inverse of slope), depth (h), and crossover distance (x_c)
v1 = 1 / m1
v2 = 1 / m2
depth = (t_i * v1 * v2) / (2 * np.sqrt(v2**2 - v1**2))
x_c = 2 * depth * np.sqrt((v2 + v1) / (v2 - v1))

print("\n--- 2-Layer Refraction Results (Shot 1) ---")
print(f"Layer 1 Velocity (V1): {v1:.1f} m/s")
print(f"Layer 2 Velocity (V2): {v2:.1f} m/s")
print(f"Intercept Time (t_i):  {t_i:.4f} s")
print(f"Crossover Distance:    {x_c:.2f} m")
print(f"Estimated Depth (h):   {depth:.2f} m")

# ---------------------------------------------------------
# 3. Plot: Full Multi-Shot Field Survey + Shot 1 Analysis
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left Plot: All shots in the real field survey
for sid, group in df.groupby("Shot_ID"):
    group = group.sort_values("Geo_x")
    axes[0].plot(group["Geo_x"], group["Time_s"], marker=".", markersize=3, linewidth=0.8)

axes[0].set_title("Königsee Field Survey: All Shot Travel-Time Curves")
axes[0].set_xlabel("Geophone Position along Profile (m)")
axes[0].set_ylabel("First-Arrival Travel Time (s)")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Right Plot: 2-Layer Velocity & Depth Fit on Shot 1
axes[1].scatter(direct["Offset_m"], direct["Time_s"], color="blue", s=25, label="Direct Wave Picks")
axes[1].scatter(refracted["Offset_m"], refracted["Time_s"], color="red", s=25, label="Refracted Wave Picks")

x_line = np.linspace(0, shot_df["Offset_m"].max(), 100)
axes[1].plot(x_line, m1 * x_line + c1, "b--", label=f"Direct Fit ($V_1$ = {v1:.0f} m/s)")
axes[1].plot(x_line, m2 * x_line + t_i, "r-", label=f"Refracted Fit ($V_2$ = {v2:.0f} m/s)")
axes[1].axvline(x_c, color="green", linestyle=":", label=f"Crossover ($x_c$ = {x_c:.1f} m)")

axes[1].set_title(f"2-Layer Refraction Analysis (Shot 1, Depth ≈ {depth:.1f} m)")
axes[1].set_xlabel("Source-Receiver Offset, x (m)")
axes[1].set_ylabel("First-Arrival Travel Time, t (s)")
axes[1].set_xlim(left=0)
axes[1].set_ylim(bottom=0)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("koenigsee_refraction_analysis.png", dpi=300, bbox_inches="tight")
plt.show()