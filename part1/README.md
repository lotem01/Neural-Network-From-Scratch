# Part 1 | Softmax regression and optimization

Run all commands from the [repository root](../README.md) after setup. The experiments read the original datasets in [data](../data/) and write to [part1/results](results/). Each result folder keeps the figures with the corresponding trial tables and saved weights or histories when available.

## Find an experiment

| Experiment | Code | Saved figures and data |
| --- | --- | --- |
| Softmax gradient test | [Gradient check](experiments/gradient_check.py) | [Taylor errors](results/gradient_check/softmax_gradient_check.png) |
| Least squares | [Optimizer check](experiments/least_squares_adam.py) | [Adam](results/least_squares/adam_least_squares.png) and [SGD](results/least_squares/sgd_least_squares.png) |
| SwissRoll and GMM classification | [Softmax trials](experiments/softmax_classification.py) | [Adam](results/softmax_adam_epsilon_0.1_halving/) and [SGD](results/softmax_sgd_halving/) |
| Adam versus SGD | [Optimizer comparison](experiments/compare_optimizers.py) | [Comparison plots and trials](results/optimizer_comparison/) |
| Learning rates | [Rate sweep](experiments/compare_learning_rates.py) | [Larger rates](results/learning_rate_comparison/) and [smaller rates](results/small_learning_rates/) |
| Batch sizes | [Batch diagnostics](experiments/batch_size_diagnostics.py) | [Data geometry and gradient noise](results/batch_size_diagnostics/) |
| Constant versus halved learning rate | [Decay experiment](experiments/learning_rate_decay.py) | [Training histories](results/learning_rate_decay/) |
| Halving versus inverse time | [Schedule comparison](experiments/compare_decay_schedules.py) | [Schedule plots and trials](results/decay_schedule_comparison/) |

The original Adam runs are available with [constant rates](results/softmax_classification/) and [halving](results/softmax_classification_halving/). The [project notes](context.md) record why the team changed the settings.

## Study guides

- [English guide](guides/frontal-check-guide.pdf)
- [Hebrew guide](guides/frontal-check-guide-he.pdf)

The guides describe the original Part 1 layout. Use the commands below for the current repository.

## Softmax regression

[shared/softmax.py](../shared/softmax.py) implements the mean cross-entropy loss and its analytical gradient. Samples are columns. `add_bias` appends a row of ones to the features. The last row of the weight matrix then holds the class biases. Targets are one-hot columns (or probability columns that sum to one). The implementation subtracts the largest score for each sample before computing log probabilities, avoiding exponential overflow.

Run the checks and create the assignment's gradient-test plot from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s part1/tests
.\.venv\Scripts\python.exe -m part1.experiments.gradient_check
```

The second command saves `part1/results/gradient_check/softmax_gradient_check.png` and prints, for each k with ε = 0.1·0.5^k, the zero-order error |F(W + εd) − F(W)| and the first-order error |F(W + εd) − F(W) − ε⟨d, ∇F⟩|. As in the course notes (section 2.10.1), both are plotted on a semilogarithmic scale against k. The current results are tracked in Git. Rerunning an experiment may update them.

## Mini-batch optimizers

[shared/optimizer.py](../shared/optimizer.py) implements Adam and plain SGD in the same training loop. The loop accepts any function with the same `(weights, features, targets) -> (loss, gradient)` interface as the softmax function. Each epoch shuffles the sample columns, updates on each mini-batch, and records the full training loss. The returned history starts with the loss before training. A seed makes the shuffle reproducible.

Run the synthetic least-squares demonstration:

```powershell
.\.venv\Scripts\python.exe -m part1.experiments.least_squares_adam
.\.venv\Scripts\python.exe -m part1.experiments.least_squares_adam --optimizer sgd
```

Each command produces one figure with two panels. Both show how far the learned weights are from NumPy's best fit to the same 200 noisy examples. Lower is closer. The dashed line marks a weight distance of 1e-15. The three colors show constant learning rates 0.01, 0.05 and 0.1. See `part1/results/least_squares/adam_least_squares.png` and `part1/results/least_squares/sgd_least_squares.png`.

The left panel uses 20 examples per update (10 updates per epoch). The right panel uses all 200 examples per update (one update per epoch). The horizontal axis counts weight updates. Both panels end at 800 updates, so the full-batch run processes ten times as many examples for its updates. Measurements are taken after each epoch. The printed minimum loss is about 0.00469 because noise was added to the targets.

In Python, pass `method="sgd"` to `minimize` for plain SGD. Adam uses β₁ 0.9, β₂ 0.999 and `epsilon=0.1` for least squares, classification and the optimizer comparison. Only Adam uses epsilon.

## Softmax classification experiments

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m part1.experiments.softmax_classification
```

The script runs SwissRoll and GMM with Adam epsilon 0.1, initial rates 0.001, 0.01 and 0.05, batch sizes 128 and 512, and seed 42. The rate halves every ten epochs. The script starts with zero weights and uses the original feature values. It evaluates both full splits at epoch 0 and after every epoch. Training ends after at least 30 epochs if the best checkpoint has not improved for 20 epochs, or after 120 epochs. Validation accuracy determines the best checkpoint, with lower validation loss breaking ties. The script saves plots, checkpoints and trial results under `part1/results/softmax_adam_epsilon_0.1_halving/`.

The validation split is used for checkpoint and hyperparameter selection. Its score is therefore not an independent test estimate. The assignment supplies no separate test split.

Each best-run plot names the dataset, optimizer (including epsilon for Adam), batch size, initial learning rate and halving schedule. The legend identifies the selected epoch and the learning rate used during that epoch. The initial rate applies to epochs 1–10 and halves at epochs 11, 21, and so on.

### Compare Adam with SGD

```powershell
.\.venv\Scripts\python.exe -m part1.experiments.softmax_classification --optimizer sgd
.\.venv\Scripts\python.exe -m part1.experiments.compare_optimizers
```

The first command runs the classification grid with SGD and saves results under `part1/results/softmax_sgd_halving/`.

The second command compares Adam (starting rate 0.05, epsilon 0.1) with SGD starting at 0.05 or 0.5. Each run uses batch size 128, 30 epochs and halving every ten epochs. The plots average five paired seeds (42–46). See `SwissRoll.png`, `GMM.png` and `optimizer_trials.csv` under `part1/results/optimizer_comparison/`.

The CSV records each run's peak and averages over epochs 21–30, including the mean absolute change in validation accuracy between consecutive epochs. Multiply CSV accuracy values by 100 for percentages and changes by 100 for percentage points.

### Earlier learning-rate and batch experiments

To reproduce the historical four-epsilon sweep, add `--compare-epsilons` to the optimizer comparison command. This also generates the two `*_epsilon.png` figures and the combined `trials.csv`. The earlier learning-rate, batch and decay experiments below use Adam epsilon 1e-8.

Use this command to compare larger learning rates against the previous 0.05 baseline.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m part1.experiments.compare_learning_rates
```

The script compares initial rates 0.05, 0.1, 0.3 and 0.5 at batch sizes 128 and 512, using the selected halving schedule. It saves the first-30-epoch comparison plots, full per-run plots and histories, and summary statistics under `part1/results/learning_rate_comparison_halving/`. The earlier constant-rate results remain in `part1/results/learning_rate_comparison/`.

This command saves the smaller-rate comparison separately.

```powershell
.\.venv\Scripts\python.exe -m part1.experiments.compare_learning_rates --rates 0.0001 0.001 0.01 --output part1/results/small_learning_rates_halving
```

Compare batch sizes 32, 128 and 1024 on SwissRoll and GMM and inspect their geometry.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m part1.experiments.batch_size_diagnostics
```

The script records 30 epochs at learning rates 0.001 and 0.01, measures batch-gradient variation at the same full-data solution, and compares the linear classifier with a separate three-nearest-neighbor sanity check. The three-nearest-neighbor model helps check the dataset geometry. Plots, histories, and summary tables are saved to `part1/results/batch_size_diagnostics/`.

Compare a constant learning rate against halving it every 10 epochs and check sensitivity to small changes in the weights.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m part1.experiments.learning_rate_decay
```

The experiment uses batch size 128, 80 epochs, and seeds 42–44 on SwissRoll and GMM. It saves graphs, histories, and tables to `part1/results/learning_rate_decay/`. The optional `learning_rate_schedule(epoch)` argument to `minimize` sets the rate at the beginning of each epoch without resetting Adam's state. Omitting it keeps the original constant-rate behavior.

Compare halving every 10 epochs with inverse-time decay using the same data and seeds.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m part1.experiments.compare_decay_schedules
```

The plots show all three seeds faintly and their average as a solid line. Results are saved to `part1/results/decay_schedule_comparison/`. This is a historical comparison. The classification experiment uses the selected halving schedule.
