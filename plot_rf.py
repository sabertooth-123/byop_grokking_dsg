import numpy as np
import matplotlib.pyplot as plt

# Load experimental results
path = "optimization_data/rf/"

train_loss = np.loadtxt(
    path + "losses.csv",
    delimiter=","
)

test_loss = np.loadtxt(
    path + "losses_test.csv",
    delimiter=","
)

t1 = int(np.loadtxt(path + "t1.csv"))
t2 = int(np.loadtxt(path + "t2.csv"))

threshold = 0.01

# Remove unused iterations after early stopping
train_loss = train_loss[:t2 + 1]
test_loss = test_loss[:t2 + 1]

iterations = np.arange(t2 + 1)

# Create figure
plt.figure(figsize=(12, 6))

plt.plot(
    iterations,
    train_loss,
    color="blue",
    label="Training Loss"
)

plt.plot(
    iterations,
    test_loss,
    color="red",
    label="Test Loss"
)

# Threshold
plt.axhline(
    y=threshold,
    color="black",
    linestyle="--",
    label="Threshold = 0.01"
)

# Memorization time
plt.axvline(
    x=t1,
    color="green",
    linestyle="--",
    label=f"Memorization t1 = {t1}"
)

# Generalization time
plt.axvline(
    x=t2,
    color="purple",
    linestyle="--",
    label=f"Generalization t2 = {t2}"
)

# Highlight grokking delay
plt.axvspan(
    t1,
    t2,
    color="orange",
    alpha=0.12,
    label=f"Grokking Delay = {t2 - t1}"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")

plt.title("Grokking in Random Features Neural Network")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig("rf_grokking.png", dpi=300)

plt.show()