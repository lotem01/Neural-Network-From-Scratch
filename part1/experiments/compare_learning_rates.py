"""Compare initial learning rates using the selected halving schedule."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from part1 import RESULTS_DIR
from part1.experiments.softmax_classification import BATCH_SIZES, DATASETS, SEED, run_trial, write_plot
from shared import DATA_DIR
from shared.optimizer import BASELINE_EPSILON
from shared.softmax import add_bias


LEARNING_RATES = (0.05, 0.1, 0.3, 0.5)
COMPARISON_EPOCHS = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=float, nargs="+", default=LEARNING_RATES,
                        help="Learning rates to compare")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "learning_rate_comparison_halving",
                        help="Directory for plots and trial results")
    args = parser.parse_args()
    if any(rate <= 0 or not np.isfinite(rate) for rate in args.rates):
        parser.error("learning rates must be positive and finite")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, filename in DATASETS.items():
        data = loadmat(DATA_DIR / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        print(f"\n{name}", flush=True)
        for batch_size in BATCH_SIZES:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for learning_rate in args.rates:
                history, weights, best_epoch = run_trial(
                    train_x, train_y, val_x, val_y, learning_rate, batch_size, epsilon=BASELINE_EPSILON
                )
                # Compare the same first 30 training epochs for every run.
                comparison = history[1:COMPARISON_EPOCHS + 1]
                best = history[best_epoch]
                mean_accuracy = np.mean(comparison[:, 4])
                mean_loss = np.mean(comparison[:, 2])
                accuracy_std = np.std(comparison[:, 4])
                mean_change = np.mean(np.abs(np.diff(comparison[:, 4])))
                rows.append((name, batch_size, learning_rate, int(history[-1, 0]), best_epoch,
                             best[3], best[4], best[2], mean_accuracy, accuracy_std,
                             mean_change, mean_loss))
                label = f"lr={learning_rate:g}"
                axes[0].plot(comparison[:, 0], 100 * comparison[:, 4], label=label)
                axes[1].plot(comparison[:, 0], comparison[:, 2], label=label)
                stem = f"{name}_batch{batch_size}_lr{learning_rate:g}"
                write_plot(name, history, best_epoch, output / f"{stem}.png",
                           method="adam", learning_rate=learning_rate, batch_size=batch_size,
                           epsilon=BASELINE_EPSILON)
                np.savez(output / f"{stem}.npz", history=history, weights=weights,
                         best_epoch=best_epoch, learning_rate=learning_rate,
                         batch_size=batch_size, seed=SEED)
                print(f"  batch={batch_size}, lr={learning_rate:g}: "
                      f"best={100*best[4]:.2f}%, first-30 mean={100*mean_accuracy:.2f}%, "
                      f"mean loss={mean_loss:.4f}", flush=True)
            axes[0].set_ylabel("Validation accuracy (%)")
            axes[1].set_ylabel("Validation cross-entropy")
            for ax in axes:
                ax.set_xlabel("Epoch")
                ax.grid(True, alpha=0.3)
                ax.legend()
            fig.suptitle(f"{name}: learning-rate comparison, batch size {batch_size}")
            fig.tight_layout()
            fig.savefig(output / f"{name}_batch{batch_size}_comparison.png", dpi=160)
            plt.close(fig)
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "batch_size", "learning_rate", "epochs_run", "best_epoch",
                         "best_train_accuracy", "best_validation_accuracy", "best_validation_loss",
                         "first30_mean_validation_accuracy", "first30_validation_accuracy_std",
                         "first30_mean_abs_accuracy_change", "first30_mean_validation_loss"])
        writer.writerows(rows)
    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()
