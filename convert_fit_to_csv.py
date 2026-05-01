from fitparse import FitFile
import csv

# Input and Output paths
fit_path = "/home/haris/COGSCI/Soundbr/Data/BearAthens_2025-07-14_14-05-20_RR 1.fit"
output_csv = "/home/haris/COGSCI/Soundbr/Data/newRR_intervals.csv"

# Load FIT file
fitfile = FitFile(fit_path)

rr_intervals = []

# Loop through all messages
for msg in fitfile.get_messages():
    # Case 1: record message with rr_interval field
    if msg.name == "record":
        values = msg.get_values()
        if "rr_interval" in values:
            rrs = values["rr_interval"]
            if isinstance(rrs, list):
                rr_intervals.extend([round(rr * 1000, 2) for rr in rrs])  # sec → ms
            else:
                rr_intervals.append(round(rrs * 1000, 2))

    # Case 2: hrv message (time_offset contains RR intervals in ms)
    elif msg.name == "hrv":
        values = msg.get_values()
        if "time_offset" in values:
            rr_intervals.extend(values["time_offset"])  # already in ms

# Check if we extracted any RR data
if not rr_intervals:
    raise RuntimeError("❌ No RR data found in FIT file.")

# Save to CSV
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["RR_interval_ms"])
    for rr in rr_intervals:
        writer.writerow([rr])

print(f"✅ Extracted {len(rr_intervals)} RR intervals.")
print(f"📂 Saved to {output_csv}")
