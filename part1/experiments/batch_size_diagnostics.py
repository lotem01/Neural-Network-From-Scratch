"""Compare batch sizes and inspect SwissRoll and GMM."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize as scipy_minimize
from scipy.spatial import cKDTree

from part1 import RESULTS_DIR
from part1.experiments.softmax_classification import accuracy
from shared import DATA_DIR
from shared.optimizer import BASELINE_EPSILON, minimize
from shared.softmax import add_bias, loss_and_gradient


DATASETS = {"SwissRoll": "SwissRollData.mat", "GMM": "GMMData.mat"}
BATCH_SIZES = (32, 128, 1024)
LEARNING_RATES = (0.001, 0.01)
EPOCHS = 30
SEED = 42


def reference_solution(train_x, train_y):
    """Fit the same linear softmax objective using a full-data solver."""
    shape = (train_x.shape[0], train_y.shape[0])

    def objective(flat_weights):
        loss, gradient = loss_and_gradient(flat_weights.reshape(shape), train_x, train_y)
        return loss, gradient.ravel()

    result = scipy_minimize(objective, np.zeros(np.prod(shape)), jac=True,
                            method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-9})
    return result.x.reshape(shape), result


def plot_data(data, name, output):
    """Show two-dimensional validation samples; GMM has five dimensions."""
    features, targets = data["Yv"], data["Cv"]
    rng = np.random.default_rng(SEED)
    indices = rng.choice(features.shape[1], min(3000, features.shape[1]), replace=False)
    labels = np.argmax(targets[:, indices], axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label in range(targets.shape[0]):
        subset = indices[labels == label]
        ax.scatter(features[0, subset], features[1, subset], s=5, alpha=0.5, label=f"Class {label}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(f"{name}: validation samples (first two features)")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    output = RESULTS_DIR / "batch_size_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    gradient_rows = []
    for name, filename in DATASETS.items():
        data = loadmat(DATA_DIR / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        reference, result = reference_solution(train_x, train_y)
        reference_train_loss, _ = loss_and_gradient(reference, train_x, train_y)
        reference_val_loss, _ = loss_and_gradient(reference, val_x, val_y)
        reference_accuracy = accuracy(reference, val_x, val_y)
        print(f"\n{name}: reference success={result.success}, "
              f"train loss={reference_train_loss:.6f}, validation loss={reference_val_loss:.6f}, "
              f"validation accuracy={100*reference_accuracy:.2f}%", flush=True)
        # A separate, nonlinear sanity check: predict from three nearby training samples.
        distances, neighbors = cKDTree(data["Yt"].T).query(data["Yv"].T, k=3)
        neighbor_votes = data["Ct"][:, neighbors].sum(axis=2)
        neighbor_accuracy = np.mean(np.argmax(neighbor_votes, axis=0) == np.argmax(data["Cv"], axis=0))
        print(f"  3-nearest-neighbor validation accuracy={100*neighbor_accuracy:.2f}%; "
              f"exact train/validation feature matches={np.sum(distances[:, 0] == 0)}", flush=True)
        _, full_gradient = loss_and_gradient(reference, train_x, train_y)
        rng = np.random.default_rng(SEED)
        for batch_size in BATCH_SIZES:
            squared_errors = []
            for _ in range(100):
                sample = rng.choice(train_x.shape[1], batch_size, replace=False)
                _, batch_gradient = loss_and_gradient(reference, train_x[:, sample], train_y[:, sample])
                squared_errors.append(np.sum((batch_gradient - full_gradient)**2))
            rms_error = np.sqrt(np.mean(squared_errors))
            gradient_rows.append((name, batch_size, rms_error))
            print(f"  batch={batch_size}: gradient RMS distance from full-data gradient "
                  f"at reference={rms_error:.6f}", flush=True)
        if name == "SwissRoll":
            scores = reference.T @ val_x
            probabilities = 1 / (1 + np.exp(-np.clip(scores[0] - scores[1], -700, 700)))
            near_boundary = np.mean(np.abs(probabilities - 0.5) < 0.01)
            print(f"  reference: {100*near_boundary:.2f}% of validation samples "
                  "have class probability between 0.49 and 0.51", flush=True)
        plot_data(data, name, output / f"{name}_data.png")

        for learning_rate in LEARNING_RATES:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for batch_size in BATCH_SIZES:
                history = []

                def record(epoch, weights, train_loss):
                    val_loss, _ = loss_and_gradient(weights, val_x, val_y)
                    history.append((epoch, train_loss, val_loss,
                                    accuracy(weights, train_x, train_y),
                                    accuracy(weights, val_x, val_y)))
                    return False

                initial = np.zeros((train_x.shape[0], train_y.shape[0]))
                weights, _ = minimize(loss_and_gradient, initial, train_x, train_y,
                                      learning_rate=learning_rate, batch_size=batch_size, epsilon=BASELINE_EPSILON,
                                      epochs=EPOCHS, seed=SEED, on_epoch=record)
                history = np.asarray(history)
                updates_per_epoch = (train_x.shape[1] + batch_size - 1) // batch_size
                # Exclude epoch zero and compare post-warmup fluctuations across all runs.
                tail = history[11:, 4]
                mean_change = np.mean(np.abs(np.diff(tail)))
                axes[0].plot(history[:, 0], 100 * history[:, 4], label=f"Batch {batch_size}")
                axes[1].plot(history[:, 0], history[:, 2], label=f"Batch {batch_size}")
                np.savez(output / f"{name}_lr{learning_rate:g}_batch{batch_size}.npz",
                         history=history, weights=weights, seed=SEED)
                rows.append((name, learning_rate, batch_size, updates_per_epoch,
                             history[-1, 4], history[-1, 2], mean_change,
                             reference_train_loss, reference_val_loss, reference_accuracy,
                             bool(result.success)))
                print(f"  lr={learning_rate:g}, batch={batch_size}, updates/epoch={updates_per_epoch}: "
                      f"final val={100*history[-1, 4]:.2f}%, loss={history[-1, 2]:.4f}, "
                      f"mean accuracy change epochs 11-30={100*mean_change:.2f} pp", flush=True)
            axes[0].axhline(100 * reference_accuracy, color="black", linestyle="--", label="Full-data reference")
            axes[1].axhline(reference_val_loss, color="black", linestyle="--", label="Full-data reference")
            axes[0].set_ylabel("Validation accuracy (%)")
            axes[1].set_ylabel("Validation cross-entropy")
            for ax in axes:
                ax.set_xlabel("Epoch")
                ax.grid(True, alpha=0.3)
                ax.legend()
            fig.suptitle(f"{name}: batch-size comparison, learning rate {learning_rate:g}")
            fig.tight_layout()
            fig.savefig(output / f"{name}_lr{learning_rate:g}_batches.png", dpi=150)
            plt.close(fig)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "learning_rate", "batch_size", "updates_per_epoch",
                         "final_validation_accuracy", "final_validation_loss",
                         "mean_abs_accuracy_change_epochs_11_30", "reference_train_loss",
                         "reference_validation_loss", "reference_validation_accuracy", "reference_success"])
        writer.writerows(rows)
    with (output / "gradient_noise.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "batch_size", "rms_gradient_error_at_reference"])
        writer.writerows(gradient_rows)
    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()
