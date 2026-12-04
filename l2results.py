import os
from pathlib import Path

import torch
import matplotlib.pyplot as plt

lr = 0.01
eig_freq = 100  # Matches --eig_freq 100


# directory = (
#     Path(os.environ["RESULTS"])
#     / "cifar10-5k/fc-tanh/seed_0/mse/gd/lr_0.01"
# )

directory = (
    Path("results_l2_0.001")
    / "cifar10-5k/fc-tanh/seed_0/mse/gd/lr_0.01"
)
# train_loss = torch.load(directory / "train_loss_final", map_location="cpu")
# train_acc = torch.load(directory / "train_acc_final", map_location="cpu")
# eigs = torch.load(directory / "eigs_final", map_location="cpu")

train_loss = torch.load(directory / "train_loss_final", map_location="cpu", weights_only=True)
train_acc = torch.load(directory / "train_acc_final", map_location="cpu", weights_only=True)
eigs = torch.load(directory / "eigs_final", map_location="cpu", weights_only=True)

# Training code measures the data-loss Hessian
# Adding lambda for L2 regularization
# l2_lambda = 0.001
# sharpness = eigs[:, 0] + l2_lambda

# Calculate the first sharpness threshold crossing
l2_lambda = 0.01  # Use 0 for the baseline run
sharpness = eigs[:, 0] + l2_lambda

crossings = torch.where(sharpness >= 2 / lr)[0]

if len(crossings):
    print("First measured crossing:", crossings[0].item() * eig_freq)
else:
    print("Threshold not reached in saved measurements")

# fig, axes = plt.subplots(3, 1, figsize=(8, 9))

# axes[0].plot(train_loss.numpy())
# axes[0].set_ylabel("Training data loss")

# axes[1].plot(train_acc.numpy())
# axes[1].set_ylabel("Training accuracy")

# steps = torch.arange(len(sharpness)) * eig_freq
# axes[2].plot(steps.numpy(), sharpness.numpy())
# axes[2].axhline(2 / lr, linestyle="--", color="red", label="2 / learning rate")
# # axes[2].set_ylabel("Regularized sharpness")
# axes[2].set_ylabel("Sharpness")
# axes[2].set_xlabel("Training iteration")
# axes[2].legend()

# # fig.suptitle(f"fc-tanh with L2, lambda = {l2_lambda}")
# fig.suptitle("fc-tanh without L2")
# fig.tight_layout()

# output = directory / "training_plot.png"
# output = directory / "fc-tanh_without_l2_lr_0.01.png"
# fig.savefig(output, dpi=150)
# print(f"Saved graph to: {output}")

# plt.show()