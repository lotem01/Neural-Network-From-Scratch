"""Compare plain SGD and Adam epsilon settings with paired batch orders."""

import argparse
import csv
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from part1 import RESULTS_DIR
from part1.experiments.softmax_classification import DATASETS, run_trial
from shared import DATA_DIR
from shared.optimizer import ADAM_EPSILON, BASELINE_EPSILON
from shared.softmax import add_bias


# Method, starting learning rate, Adam epsilon.
SETTINGS = [
    ("adam", 0.05, ADAM_EPSILON),
    ("sgd", 0.05, None),
    ("sgd", 0.5, None),
]
SEEDS = (42, 43, 44, 45, 46)
EPOCHS = 30
BATCH_SIZE = 128


def plot_comparison(name, title, curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (label, mean), style in zip(curves, cycle(("-", "--", "-.", ":"))):
        axes[0].plot(mean[:, 0], 100 * mean[:, 4], style, label=label)
        axes[1].plot(mean[:, 0], mean[:, 2], style)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].set_ylabel("Validation cross-entropy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    fig.suptitle(f"{name} · {title}\nBatch size = {BATCH_SIZE} · learning rate halves every 10 epochs · mean of {len(SEEDS)} seeds")
    fig.legend(loc="lower center", ncol=len(curves), frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-epsilons", action="store_true",
                        help="Also reproduce the historical Adam epsilon sweep")
    args = parser.parse_args()
    settings = SETTINGS
    if args.compare_epsilons:
        earlier = [("adam", 0.05, eps) for eps in (BASELINE_EPSILON, 0.0001, 0.01)]
        settings = earlier + SETTINGS

    output = RESULTS_DIR / "optimizer_comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, filename in DATASETS.items():
        data = loadmat(DATA_DIR / filename)
        train_x, train_y = add_bias(data["Yt"]), data["Ct"]
        val_x, val_y = add_bias(data["Yv"]), data["Cv"]
        epsilon_curves = []
        optimizer_curves = []
        for method, rate, epsilon in settings:
            label = f"SGD, rate {rate}" if method == "sgd" else f"Adam, ε={epsilon:g}"
            histories = []
            for seed in SEEDS:
                history, _, best = run_trial(train_x, train_y, val_x, val_y, rate, BATCH_SIZE,
                                             method=method, epsilon=epsilon, seed=seed,
                                             max_epochs=EPOCHS)
                histories.append(history)
                # History columns: epoch, training loss, validation loss, training and validation accuracy.
                tail = history[-10:]
                mean_change = np.mean(np.abs(np.diff(tail[:, 4])))
                rows.append([name, method, rate, epsilon, seed, BATCH_SIZE, best,
                             history[best, 4], history[best, 2], tail[:, 4].mean(),
                             tail[:, 2].mean(), tail[:, 1].mean(), mean_change])

            # Start at epoch 1 so the uniform initial prediction does not dominate the loss axis.
            mean = np.mean(histories, axis=0)[1:]
            if method == "adam":
                epsilon_curves.append((f"ε = {epsilon:g}", mean))
                if epsilon == ADAM_EPSILON:
                    optimizer_curves.append((f"Adam · initial learning rate {rate:g}", mean))
            else:
                optimizer_curves.append((f"SGD · initial learning rate {rate:g}", mean))
            print(f"{name}, {label}: last-10 validation accuracy "
                  f"{100 * mean[-10:, 4].mean():.2f}%, loss {mean[-10:, 2].mean():.6f}", flush=True)

        if args.compare_epsilons:
            plot_comparison(name, "Adam epsilon · starting rate 0.05", epsilon_curves,
                            output / f"{name}_epsilon.png")
        plot_comparison(name, f"Adam (ε = {ADAM_EPSILON:g}) vs SGD", optimizer_curves,
                        output / f"{name}.png")

    filename = "trials.csv" if args.compare_epsilons else "optimizer_trials.csv"
    with (output / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "optimizer", "learning_rate", "epsilon", "seed", "batch_size",
                         "best_epoch", "best_validation_accuracy", "loss_at_best_accuracy",
                         "last10_validation_accuracy", "last10_validation_loss",
                         "last10_train_loss", "last10_mean_absolute_accuracy_change"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
