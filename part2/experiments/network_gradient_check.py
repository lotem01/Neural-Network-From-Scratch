"""Check the scalar loss gradient of complete standard and residual networks."""

import csv

import numpy as np

from part2 import RESULTS_DIR
from part2.experiments.jacobian_check import K, STEPS
from part2.network import Network


def gradient_errors(network, theta, features, targets, direction):
    """Measure the change in loss before and after subtracting the linear term."""
    loss, gradient = network.loss_and_gradient(theta, features, targets)
    slope = gradient @ direction
    changes = []
    for step in STEPS:
        new_loss, _ = network.loss_and_gradient(theta + step * direction, features, targets)
        changes.append(new_loss - loss)
    changes = np.asarray(changes)
    return np.abs(changes), np.abs(changes - STEPS * slope)


def network_checks(seed=42):
    """Use one batch and one normalized direction per architecture and depth."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(2, 8))
    targets = np.eye(2)[:, rng.integers(2, size=8)]
    networks = {
        "2 dense layers": Network(2, (4, 4), 2),
        "4 dense layers": Network(2, (4, 4, 4, 4), 2),
        "1 dense + 1 residual block": Network(2, (4,), 2, residual_widths=(4,)),
        "1 dense + 3 residual blocks": Network(2, (4,), 2, residual_widths=(4, 4, 4)),
    }
    results = {}
    for name, network in networks.items():
        theta = network.initialize(seed)
        direction = rng.normal(size=theta.shape)
        direction /= np.linalg.norm(direction)
        zero, first = gradient_errors(network, theta, features, targets, direction)
        results[name] = (theta.size, zero, first)
    return results


def main():
    import matplotlib.pyplot as plt

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = network_checks()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True)
    with (RESULTS_DIR / "network_gradient_check.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["hidden_layers", "parameters", "k", "epsilon", "zero_order", "first_order"])
        for ax, (name, (count, zero, first)) in zip(axes.flat, results.items(), strict=True):
            for k, step, e0, e1 in zip(K, STEPS, zero, first):
                writer.writerow([name, count, k, step, e0, e1])
            print(f"{name} ({count} parameters)   final errors {zero[-1]:.4e}, {first[-1]:.4e}")
            ax.semilogy(K, zero, "o-", color="#22619c", label="Zero-order error")
            ax.semilogy(K, first, "s-", color="#bc501a", label="First-order error")
            ax.set(title=f"{name} · {count} parameters", xticks=K)
            ax.grid(axis="y", alpha=0.3)

    for ax in axes[:, 0]:
        ax.set_ylabel("Absolute error")
    for ax in axes[1]:
        ax.set_xlabel("k")
    fig.suptitle(r"Full-network gradient tests    $\epsilon_k = 0.1\cdot 2^{-k}$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.055, 1, 0.98))
    fig.savefig(RESULTS_DIR / "network_gradient_check.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
