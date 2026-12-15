"""Verify Adam or plain SGD on the same synthetic least-squares problem."""

import argparse

import numpy as np

from part1 import RESULTS_DIR
from shared.optimizer import ADAM_EPSILON, minimize


def least_squares(weights, features, targets):
    """Return mean half-squared error and its gradient."""
    residual = weights.T @ features - targets
    loss = np.sum(residual**2) / (2 * features.shape[1])
    gradient = features @ residual.T / features.shape[1]
    return loss, gradient


def run_fit(features, targets, reference, method, rate, batch_size, epochs):
    distances = []

    def record(epoch, weights, loss):
        distances.append(np.linalg.norm(weights - reference))
        return False

    _, losses = minimize(least_squares, np.zeros_like(reference), features, targets,
                         method=method, learning_rate=rate, batch_size=batch_size,
                         epochs=epochs, seed=42, on_epoch=record)
    return np.asarray(distances), losses


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    args = parser.parse_args()
    method_name = "SGD" if args.optimizer == "sgd" else f"Adam (ε = {ADAM_EPSILON:g})"

    rng = np.random.default_rng(42)
    features = rng.standard_normal((5, 200))
    true_weights = rng.standard_normal((5, 1))
    targets = true_weights.T @ features + 0.1 * rng.standard_normal((1, 200))
    reference_weights = np.linalg.lstsq(features.T, targets.T, rcond=None)[0]
    reference_loss, _ = least_squares(reference_weights, features, targets)

    print(f"Least-squares minimum loss (direct solution): {reference_loss:.10f}")
    sample_count = features.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, batch_size in zip(axes, (20, sample_count)):
        # Record every epoch, but compare the two batch sizes after equal numbers of updates.
        updates_per_epoch = sample_count // batch_size
        epochs = 800 // updates_per_epoch
        updates = np.arange(epochs + 1) * updates_per_epoch
        for rate in (0.01, 0.05, 0.1):
            distance, loss = run_fit(features, targets, reference_weights, args.optimizer,
                                     rate, batch_size, epochs)
            ax.semilogy(updates, distance, label=f"Learning rate {rate:g}", nonpositive="mask")
            print(f"Batch {batch_size}, rate {rate:g}: final loss={loss[-1]:.8f}, "
                  f"distance to fitted weights={distance[-1]:.3e}")
        ax.axhline(1e-15, linestyle="--", color="black", linewidth=1, label=r"Distance $10^{-15}$")
        batch_name = "Full batch" if batch_size == sample_count else "Mini-batch"
        ax.set_title(f"{batch_name} · {batch_size} samples per update")
        ax.set_xlabel("Weight updates")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Distance to best-fit weights (log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"{method_name} · least squares on {sample_count} noisy samples · constant learning rates")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    output = RESULTS_DIR / "least_squares" / f"{args.optimizer}_least_squares.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Plot saved to {output}")


if __name__ == "__main__":
    main()
