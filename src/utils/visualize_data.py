import os
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# CONFIG
# ----------------------------
CLASS_NAME = "NO"
DATA_DIR = f"data/processed/{CLASS_NAME}"

# Index fingertip
FEATURE = 87   # x coordinate
# Use 88 for y coordinate later


# ----------------------------
# Get all .npy files
# ----------------------------
files = [
    f for f in os.listdir(DATA_DIR)
    if f.endswith(".npy")
]

print(f"Found {len(files)} samples")


# ----------------------------
# Plot all trajectories
# ----------------------------
plt.figure(figsize=(12,6))

all_feature = []

for file in files:

    path = os.path.join(DATA_DIR, file)

    data = np.load(path)

    # sanity check
    if data.shape != (30,189):
        print("Skipping bad file:", file)
        continue

    # Extract fingertip trajectory
    traj = data[:, FEATURE]

    all_feature.append(traj)

    # Plot every sample
    plt.plot(
        traj,
        alpha=0.4,
        linewidth=1
    )


# ----------------------------
# Plot mean trajectory
# ----------------------------
if len(all_feature) > 0:

    mean_traj = np.mean(
        np.array(all_feature),
        axis=0
    )

    plt.plot(
        mean_traj,
        linewidth=4,
        label="Mean trajectory"
    )


# ----------------------------
# Labels
# ----------------------------
plt.title(
    f"{CLASS_NAME} - Index Fingertip X Movement (All Samples)"
)

plt.xlabel("Frame")

plt.ylabel("Normalized X Position")

plt.legend()

plt.show()