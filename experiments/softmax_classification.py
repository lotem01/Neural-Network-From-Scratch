"""Compare Adam settings for softmax classification on the course datasets."""

import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from optimizer import halving_rate, minimize
from softmax import add_bias, loss_and_gradient


DATASETS = {"SwissRoll": "SwissRollData.mat", "GMM": "GMMData.mat"}
LEARNING_RATES = (0.001, 0.01, 0.05)
BATCH_SIZES = (128, 512)
MAX_EPOCHS = 120
MIN_EPOCHS = 30
PATIENCE = 20
SEED = 42


def accuracy(weights, features, targets):
    """Fraction of columns for which the highest-scoring class is correct."""
    predictions = np.argmax(weights.T @ features, axis=0)
    return np.mean(predictions == np.argmax(targets, axis=0))


def run_trial(train_x, train_y, val_x, val_y, learning_rate, batch_size):
    """Record each epoch and retain the weights with the best validation accuracy."""
    history = []
    best_weights = None
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    last_improvement = 0

    def record(epoch, weights, train_loss):
        nonlocal best_weights, best_accuracy, best_loss, best_epoch, last_improvement
        val_loss, _ = loss_and_gradient(weights, val_x, val_y)
        train_accuracy = accuracy(weights, train_x, train_y)
        val_accuracy = accuracy(weights, val_x, val_y)
        history.append((epoch, train_loss, val_loss, train_accuracy, val_accuracy))

        if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_loss):
            last_improvement = epoch
            best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch
            best_weights = weights.copy()
        return epoch >= MIN_EPOCHS and epoch - last_improvement >= PATIENCE

    initial_weights = np.zeros((train_x.shape[0], train_y.shape[0]))
    minimize(loss_and_gradient, initial_weights, train_x, train_y,
             learning_rate=learning_rate, batch_size=batch_size, epochs=MAX_EPOCHS,
             seed=SEED, on_epoch=record,
             learning_rate_schedule=lambda epoch: halving_rate(learning_rate, epoch))
    return np.asarray(history), best_weights, best_epoch


def write_plot(name, history, best_epoch, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history[:, 0], 100 * history[:, 3], label="Training")
    axes[0].plot(history[:, 0], 100 * history[:, 4], label="Validation")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].plot(history[:, 0], history[:, 1], label="Training")
    axes[1].plot(history[:, 0], history[:, 2], label="Validation")
    axes[1].set_ylabel("Mean cross-entropy loss")
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"{name}: softmax regression")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    output = Path("results/softmax_classification_halving")
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, filename in DATASETS.items():
        data = loadmat(Path("data") / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        best_trial = None
        print(f"\n{name}", flush=True)
        for learning_rate in LEARNING_RATES:
            for batch_size in BATCH_SIZES:
                history, weights, best_epoch = run_trial(
                    train_x, train_y, val_x, val_y, learning_rate, batch_size
                )
                best_row = history[best_epoch]
                row = [name, learning_rate, batch_size, int(history[-1, 0]), best_epoch,
                       *best_row[1:]]
                summary.append(row)
                print(f"  lr={learning_rate:g}, batch={batch_size}: "
                      f"best epoch={best_epoch}, train={100*best_row[3]:.2f}%, "
                      f"validation={100*best_row[4]:.2f}% (ran {int(history[-1, 0])} epochs)", flush=True)
                key = (best_row[4], -best_row[2])
                if best_trial is None or key > best_trial[0]:
                    best_trial = (key, history, weights, best_epoch, learning_rate, batch_size)
        _, history, weights, best_epoch, learning_rate, batch_size = best_trial
        write_plot(name, history, best_epoch, output / f"{name}_best.png")
        np.savez(output / f"{name}_best.npz", weights=weights, history=history,
                 best_epoch=best_epoch, learning_rate=learning_rate, batch_size=batch_size, seed=SEED)
        print(f"  selected: lr={learning_rate:g}, batch={batch_size}, epoch={best_epoch}", flush=True)
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "learning_rate", "batch_size", "epochs_run", "best_epoch",
                         "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"])
        writer.writerows(summary)
    print(f"\nSaved trial results and best-run plots to {output}")


if __name__ == "__main__":
    main()
