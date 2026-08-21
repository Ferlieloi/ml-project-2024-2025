import matplotlib.pyplot as plt
import pandas as pd

iterations = []
rewards = []
stage_transitions = []  # Stores tuple: (index, message)

pending_message = None

# Read and parse log file
with open("temp.txt", "r") as file:
    for line in file:
        stripped = line.strip()
        if not stripped:
            continue

        # Check if the line is a message (e.g., starts with '--' or doesn't contain 'iter=')
        if stripped.startswith("--") or "iter=" not in stripped:
            # Clean up '--' markers if present
            pending_message = stripped.strip("- ").strip()
            continue

        # Parse iter and reward values
        parts = stripped.split()
        iter_val = int(parts[0].split("=")[1])
        reward_val = float(parts[1].split("=")[1])

        # Detect stage boundary on iter=0 (excluding the initial file start)
        if iter_val == 0 and len(rewards) > 0:
            msg = pending_message if pending_message else f"Stage {len(stage_transitions) + 2}"
            stage_transitions.append((len(rewards), msg))
            pending_message = None  # Reset message buffer

        iterations.append(iter_val)
        rewards.append(reward_val)

# Use continuous index for x-axis across stage resets
x_axis = list(range(len(rewards)))

# Calculate rolling average (window size of 15)
window_size = 15
smoothed_rewards = (
    pd.Series(rewards).rolling(window=window_size, min_periods=1).mean()
)

# Create plot
plt.figure(figsize=(12, 6))

plt.plot(
    x_axis,
    rewards,
    color="blue",
    alpha=0.3,
    linewidth=1,
    label="Raw Mean Reward",
)

plt.plot(
    x_axis,
    smoothed_rewards,
    color="red",
    linewidth=2.5,
    label=f"Trend ({window_size}-iter Moving Avg)",
)

# Draw vertical lines and annotations parsed from the txt file
for idx, (reset_idx, msg) in enumerate(stage_transitions):
    plt.axvline(
        x=reset_idx,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="New Stage" if idx == 0 else "",
    )

    # Display text from file vertically along the line
    plt.text(
        x=reset_idx + 1,
        y=0.95,
        s=msg,
        transform=plt.gca().get_xaxis_transform(),
        rotation=90,
        verticalalignment="top",
        horizontalalignment="left",
        fontsize=10,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            alpha=0.85,
            edgecolor="none",
        ),
    )

plt.title("Reward Mean vs. Iterations (With Custom Stage Labels)")
plt.xlabel("Total Iterations Across Stages")
plt.ylabel("Reward Mean")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper left")
plt.tight_layout()

plt.savefig("temp.png")
plt.show()