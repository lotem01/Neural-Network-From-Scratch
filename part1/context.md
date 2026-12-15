# Part 1 project context

These are historical notes. For current paths and commands see the [experiment index](README.md).

## Goal and assignment

Build a neural network classifier from scratch to learn the mathematics, optimization, and engineering behind deep learning frameworks. The supplied brief currently specifies Part I: implement stable softmax regression and its weight/bias gradients, demonstrate the gradient test, implement and verify SGD or a variant on synthetic least squares, and run softmax experiments on GMM plus either SwissRoll or Peaks. Report training and validation accuracy and loss by epoch, experiments with learning rates and batch sizes, and the requested plots and optimizer code. Part I is worth 30%; its stated deadline is December 10, without a year explicitly attached to that date.

## 2026-11-20: project setup and data inspection

### Decisions and reasons

- Use Python 3.13 in a local `.venv`, with NumPy, SciPy, and Matplotlib: these support vectorized numerical work, MATLAB data files, and the required plots. Isolation avoids altering system packages, at the cost of a separate installation.
- Keep the original archive in Downloads and extract its three named `.mat` files to `data/`. Compare extracted bytes with the archive to verify the inputs were preserved. At the user's request, include the three files in Git so collaborators can run the project immediately. This adds approximately 1 MB to the repository and shares the supplied course data with repository collaborators.
- Keep samples in columns: features have shape `features × samples` and targets have shape `classes × samples`. This matches the supplied data and course notes; Python examples that use samples in rows will need their formulas adapted.
- Simplified the inspection script to check the chosen column layout directly: feature and label column counts must match, and each label column must be one-hot. This is easier to explain than trying both orientations; the script does not automatically detect or convert transposed input.
- Start with the original feature values, without normalization. This keeps the baseline simple and close to the supplied data, although different feature scales may make SGD more sensitive to its learning rate. If needed later, evaluate normalization using training-set statistics only and apply the same transformation to validation data.
- Use plain scripts and a small dependency list. This is easier to understand for a course project, though it provides less automation than a larger project framework.
- Pin the installed direct and transitive package versions in `requirements.txt` for repeatability on Python 3.13 and Windows. This may require updating versions for other platforms or future security fixes.
- The user requested connecting the project to their GitHub repository. Ignore the virtual environment and generated files, while tracking the course datasets at the user's request.
- Keep code precise, purposeful, and easy to explain in a frontal review. Prefer simple, readable implementations and document meaningful decisions and trade-offs as the project develops.

### Environment and obstacles

See `README.md` for setup and inspection commands. Creating the virtual environment initially failed because Python could not write to its temporary directory under the sandbox; rerunning with approved elevated access succeeded. Package installation also required approved network access.

### Verification

The three extracted files were compared byte-for-byte with their entries in `HW1_Data.zip`; all matched. The inspection script found all four expected arrays in each file. All arrays are `float32`, with samples in columns and features or classes in rows. All labels are one-hot, and training and validation feature and class dimensions match.

| Dataset | Features | Classes | Training samples | Validation samples |
| --- | ---: | ---: | ---: | ---: |
| SwissRoll | 2 | 2 | 20,000 | 5,000 |
| Peaks | 2 | 5 | 25,000 | 6,250 |
| GMM | 5 | 5 | 25,000 | 6,250 |

Class counts are approximately balanced; exact counts and every array shape are printed by `../shared/inspect_data.py`. Inspection only reads the files.

Two fresh inspection runs both exited successfully and produced identical output. `pip check` reported no broken dependencies. NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2 imported successfully. Matplotlib reported a cache-directory permissions warning in the restricted sandbox; future plotting commands may need `MPLCONFIGDIR` set to a writable project directory. No plotting was required for this step.

## 2026-11-20: softmax loss and gradient

- Added `../shared/softmax.py` with an `add_bias` helper and `loss_and_gradient`. Features (including the bias row) have shape `(features + 1, samples)`, weights have shape `(features + 1, classes)`, and targets have shape `(classes, samples)`. Biases are the final weight row. This follows the course notation and avoids separate bias derivatives; the trade-off is explicitly adding a row of ones.
- For scores `W.T @ X`, subtract the largest score per sample before computing log probabilities. Compute the loss directly from log probabilities, which avoids both exponential overflow and taking the logarithm of an underflowed probability. The gradient is `X @ (P - C).T / samples`; it applies to targets whose columns sum to one. The functions do not normalize inputs or loop over samples.
- Added a reproducible directional gradient test with seed 42 and a generated plot in `results/gradient_check/softmax_gradient_check.png`. The direction includes the bias weights. Halving the step approximately halves the loss change and quarters the first-order Taylor remainder, as expected. The plot is generated locally and ignored by Git; its script is tracked.
- Three unit checks passed: a hand-computed loss and gradient including bias, finite results with extreme logits, and central-difference checks of every weight. A smoke check on the first 100 training samples of each supplied dataset produced the expected uniform-class loss `log(number of classes)` at zero weights.

- Changed the gradient-test plot to the notes' format (section 2.10.1): ε_k = 0.1·0.5^k for k = 1..8, both errors on a semilogy plot against k. The zero-order error halves and the first-order error quarters at each step. The direction is still normalized and includes the bias row; the inner product with the gradient is trace(dᵀG) (section 2.10.5).

## 2026-11-22: Adam optimizer

- Pulled the user's gradient-test graph changes from `origin/main` before starting; retained the updated plot and its notes format.
- Added `../shared/optimizer.py`: `Adam.step` maintains exponential averages of the gradient and squared gradient, applies bias correction, and updates one weight array. `minimize` shuffles column-oriented samples each epoch, uses every mini-batch including a smaller final batch, and evaluates full-data loss before training and after each epoch. It accepts the existing softmax objective interface and creates fresh optimizer state on each call.
- Adam was chosen as requested. Its coordinate-specific adaptive updates can make tuning easier, but it stores two extra arrays and its learning rate still needs tuning. The default learning rate is 0.01; beta1=0.9, beta2=0.999, epsilon=1e-8. Full-data loss each epoch makes progress easy to inspect but adds computation; it is not used in the update. The optimizer operates on one weight array; multi-layer models can later extend this interface if needed.
- Added a seeded synthetic least-squares experiment and compared against `numpy.linalg.lstsq`. With 200 samples, batch size 20, and 150 epochs, loss fell from 0.57937783 to 0.00471653; the direct solution's loss was 0.00469126. The gap is expected because mini-batch gradients remain noisy with a constant learning rate. The plot is generated at `results/least_squares/adam_least_squares.png` and is not tracked.
- Verification covers hand-calculated bias-corrected Adam steps, convergence and seeded reproducibility, complete mini-batch coverage, compatibility with softmax, existing softmax checks, and the pulled gradient-test script.

## 2026-11-28: classification experiments and Adam plot

- Ran Adam softmax regression on SwissRoll and GMM without normalization. Used full training and validation splits for evaluation, zero initial weights, seed 42, learning rates 0.001/0.01/0.05 and batch sizes 128/512. Each trial runs at least 30 epochs and stops after 20 epochs without a new validation-accuracy best, with a 120-epoch cap. Accuracy determines checkpoint and trial selection; validation loss breaks ties. This simple criterion can select a noisy peak, and using validation for selection makes its reported score optimistic as an estimate of unseen performance. No separate test set was supplied.
- Added an optional epoch callback to `minimize` so experiments can measure accuracy, record validation loss, retain a copy of the best weights, and stop training without resetting Adam state. The existing return values and behavior remain unchanged when no callback is supplied. Evaluating complete datasets gives exact metrics for each supplied split at extra computational cost.
- Best results for the single seed: SwissRoll, learning rate 0.05, batch 128, epoch 12: training 57.27%, validation 58.44%, validation loss 0.69328. GMM, learning rate 0.05, batch 128, epoch 13: training 51.72%, validation 51.92%, validation loss 1.22569. These are validation-selected peaks, not independent test scores. SwissRoll's selected loss is slightly above its uniform-prediction baseline of log(2), despite its higher accuracy; accuracy and cross-entropy measure different things.
- Validation accuracy (%) by `(learning rate, batch size)` for SwissRoll: (0.001,128) 56.64; (0.001,512) 56.86; (0.01,128) 56.24; (0.01,512) 57.04; (0.05,128) 58.44; (0.05,512) 57.80. For GMM in the same order: 49.63, 49.55, 50.80, 50.14, 51.92, 51.65. Curves fluctuate, particularly for SwissRoll, so a different seed or selection rule may change the ranking. A linear classifier's limited decision boundaries may contribute to low accuracy, but these runs alone do not establish the cause.
- Replaced the original least-squares loss plot after user feedback: it now plots both distance to the direct solution and objective gap on logarithmic axes. With 150 epochs and identical data and shuffle seed, learning rate 0.01 ended at weight distance 0.00711177 and gap 2.5278e-5; learning rate 0.003 ended at 0.00076509 and gap 2.8533e-7. The smaller rate converges more slowly initially but reaches a smaller observed fluctuation range in this run. This demonstrates a trade-off, not a guarantee for all problems.
- Classification scripts save per-trial results, selected weights and histories, and best-run plots under ignored `results/softmax_classification/`; the least-squares plot is under ignored `results/`. The README contains reproducible commands. Ten unit tests passed, and reloading both selected checkpoints reproduced their recorded validation metrics.

## 2026-11-28: larger learning-rate comparison

- At the user's request, compared rates 0.1, 0.3 and 0.5 with the prior 0.05 baseline on SwissRoll and GMM, for batch sizes 128 and 512. Used the existing training code, full-data metrics, no normalization, zero initialization, and seed 42. Comparison plots use epochs 1–30, which every run completed, while separate plots and histories retain the full runs. Selecting a validation peak and averaging over the first 30 epochs answer different questions; the latter is not the accuracy of a single deployed checkpoint.
- With batch 128, SwissRoll's first-30 mean validation accuracy for rates 0.05/0.1/0.3/0.5 was 49.92/50.59/49.62/50.14%; mean validation loss was 0.6952/0.6967/0.7029/0.7129. GMM's mean accuracy was 48.49/48.53/47.56/46.61% and mean loss 1.2236/1.2311/1.2593/1.2854. Rates 0.3 and 0.5 produced higher mean loss than 0.05 for both datasets and batch sizes. GMM accuracy varied more with the larger rates, although the size of accuracy fluctuations is not monotonic in every SwissRoll run.
- Individual best validation peaks can appear better even when average behavior worsens: for GMM with batch 128, 0.5 reached 55.28% at one checkpoint but averaged 46.61% across epochs 1–30. These are observations from one seed, not a general proof about learning rates or a separate test-set result. Full trial metrics and plots are generated under ignored `results/learning_rate_comparison/`; reproducible code is `experiments/compare_learning_rates.py`. All 10 existing unit tests passed.

## 2026-11-28: smaller learning-rate comparison

- At the user's request, compared learning rates 0.0001, 0.001 and 0.01 for both datasets and batch sizes, reusing the same initial weights, seed 42, full-dataset evaluation and stopping rules. Made the comparison script accept rates and an output directory so these results do not overwrite the larger-rate experiment. The shared comparison charts show epochs 1–30; per-run plots show each full run and its selected checkpoint.
- For batch 128, first-30 mean validation accuracies for SwissRoll at rates 0.0001/0.001/0.01 were 53.52/52.21/50.08%, with mean absolute changes between successive epochs of 1.61/3.02/4.98 percentage points. For GMM, the corresponding mean accuracies were 44.60/48.77/49.16%, and mean losses were 1.4353/1.2481/1.2181. Smaller rates reduced observed epoch-to-epoch changes in these runs but learned more slowly; these results do not establish that this holds for every seed or batch size.
- GMM at 0.0001 reached the 120-epoch cap for both batch sizes, with validation loss still decreasing over the last ten epochs (about 0.00166 for batch 128 and 0.01218 for batch 512). The cap, rather than convergence, ended those runs; comparing only the first 30 epochs disadvantages slow rates. Batch 512 performs only about one quarter as many updates per epoch as batch 128, which also affects progress per epoch.
- Results, histories, and plots are in ignored `results/small_learning_rates/`. All 10 existing tests passed. As before, reported best checkpoints are validation-selected and do not constitute independent test results.

## 2026-11-28: sharing the completed work

- At the user's request to commit and push all work, include the current generated plots, trial tables, and saved checkpoints in Git along with the code and documentation. This makes the exact results available to collaborators but adds approximately 6 MB and means future reruns can change tracked output files. Earlier entries describing results as ignored reflect the previous setup.
- The current classification stopping rule resets patience on a higher validation accuracy or an accuracy tie with lower validation loss. This corrects the earlier simplified description that mentioned only accuracy improvements.
- Re-ran the complete unit suite before committing; all 10 tests passed.

## 2026-11-28: batch sizes and dataset diagnostics

- Compared batch sizes 32, 128 and 1024 on SwissRoll, Peaks and GMM, at learning rates 0.001 and 0.01, for a fixed 30 epochs and seed 42. No normalization was used. Full-data validation loss and accuracy were evaluated once per epoch. Fixed epochs make samples seen comparable, but updates differ: SwissRoll uses 625/157/20 per epoch; Peaks and GMM use 782/196/25. These plots do not isolate smoothness at equal numbers of updates or computation.
- To isolate batch-gradient variability, sampled 100 random training batches per size at the same full-training-data softmax solution and measured RMS Euclidean distance to the full-data gradient. SwissRoll values for batch 32/128/1024 were 0.148821/0.079276/0.025945; Peaks 0.344892/0.166859/0.056866; GMM 0.244167/0.126595/0.042990. Larger batches reduced measured gradient noise at these fixed weights. Because Adam changes its state and weights after each update, epoch accuracy curves do not have to become smoother monotonically.
- The independent full-data L-BFGS-B solver converged on the same training softmax loss for each dataset. SwissRoll achieved train loss 0.693143, validation loss 0.693167 and validation accuracy 52.96%; all SwissRoll validation probabilities at that solution were between 0.49 and 0.51. Tiny parameter changes can flip many predicted labels while barely changing cross-entropy. Peaks' reference validation accuracy was 56.61% and GMM's was 49.30%. These are loss-minimizing linear softmax solutions, not maximum possible accuracy over all linear models.
- SwissRoll and Peaks validation scatter plots show different, nonlinear geometries: SwissRoll classes wind around each other and cannot be separated by a single straight line. A separate 3-nearest-neighbor diagnostic trained on the provided training split achieved 97.08% validation accuracy on SwissRoll, 92.40% on Peaks and 97.01% on GMM; no validation feature vector exactly matched a training feature vector. This supports that the data contain learnable structure and that linear softmax is a limitation, but it does not prove the data have no errors or establish an unbiased independent test score. The nearest-neighbor diagnostic is not part of the assigned softmax model.
- At learning rate 0.01, mean absolute epoch-to-epoch validation accuracy changes across epochs 11–30 for batch 32/128/1024 were 4.04/5.63/3.68 percentage points on SwissRoll, 2.11/1.22/0.31 on Peaks and 1.36/1.06/0.25 on GMM. The non-monotonic SwissRoll result illustrates that one seed and one metric do not guarantee smoother epoch curves. Results and scripts are in `results/batch_size_diagnostics/` and `experiments/batch_size_diagnostics.py`; the existing 10 tests passed.

## 2026-11-28: feedback verification and learning-rate decay

- The user asked to focus subsequent work on SwissRoll and GMM. The batch diagnostic now runs only those datasets; earlier Peaks results remain recorded as historical comparison.
- Recomputed full-training-data softmax references with L-BFGS-B. SwissRoll train loss 0.693143 vs uniform log(2) 0.693147, validation accuracy 52.96%; GMM train loss 1.222638 vs uniform log(5) 1.609438, validation accuracy 49.30%. The norms after subtracting each weight row's mean across classes were 0.008219 and 4.474114 respectively. Centering matters because adding the same vector to all class weights does not change softmax probabilities.
- With 200 seeded random weight-matrix perturbations of Frobenius norm 0.02, SwissRoll validation accuracy ranged 41.14–57.32% and validation loss 0.692908–0.693532; GMM accuracy ranged 49.01–49.49% and validation loss 1.215945–1.216105. These are sampled directions, not worst-case bounds. The small gap in loss supports weak linear probabilistic signal at the loss optimum, but does not prove that every possible linear boundary has the same accuracy or that all accuracy is random. The provided validation set was examined repeatedly and is not an independent test set.
- Added optional epoch-based `learning_rate_schedule` to `minimize`; it changes Adam's learning rate without resetting moment estimates. Existing callers retain a constant rate. Compared rate 0.01 with halving every 10 epochs, starting at epoch 11, over 80 epochs, batch size 128, seeds 42/43/44. Both schedules used identical initialization and batch order per seed, with no early stopping.
- SwissRoll mean absolute validation-accuracy change between successive epochs over the final 20 epochs was 2.60/3.89/3.95 percentage points for the constant rate and 0.98/1.53/1.05 with decay. GMM was 1.08/0.78/0.95 with constant rate and about 0.01 with decay. The decay reduced observed late fluctuation in these runs, but does not turn a linear classifier into a nonlinear one or guarantee better generalization.
- The notes discuss decaying rates for SGD; the assignment allows and discusses decreasing rates but does not explicitly require this particular schedule. Halving forever every 10 epochs has a finite total step-size sum and therefore does not meet the non-summability condition described in the notes for classical SGD convergence. It is a finite-run experiment, not a general convergence guarantee. Constant-rate mini-batch SGD, like Adam, can also keep fluctuating near an optimum due to batch-gradient noise.
- Results and reproducible scripts are in `results/learning_rate_decay/` and `experiments/learning_rate_decay.py`. Eleven tests passed, including a check that the schedule is applied each epoch.

## 2026-11-28: comparing decay schedules before choosing

- At the user's request, compared halving every 10 epochs with inverse-time decay `0.01 / (1 + (epoch - 1) / 10)` before choosing one method. Both use batch size 128, 80 epochs, the same zero initialization and paired seeds 42/43/44 on SwissRoll and GMM. No early stopping. Plots show each seed and the mean; saved histories and weights allow inspection. Results are in `results/decay_schedule_comparison/`, reproducible via `experiments/compare_decay_schedules.py`.
- For SwissRoll, the average across three seeds of the mean absolute validation-accuracy change between consecutive epochs over the final 20 epochs was 1.18 percentage points for halving and 4.19 for inverse-time. The corresponding last-20 mean accuracies were 53.65% and 50.07%; individual final inverse-time accuracies varied from 41.56% to 56.36%. For GMM, the corresponding changes were 0.007 and 0.131 percentage points, and last-20 mean accuracies were 49.28% and 49.24%. These are validation observations across three seeds, not guarantees or an independent test result.
- Halving produced less observed late fluctuation in this finite comparison; inverse-time retains larger late steps and satisfies the classical SGD non-summability condition when continued indefinitely, without guaranteeing Adam convergence. Keep both only in the comparison experiment while awaiting the user's decision; do not declare either as the selected decay method yet. All 11 existing tests passed.

## 2026-11-28: selected halving for classification

- The user selected halving every 10 epochs after reviewing the comparison. Classification now uses the initial rate for epochs 1–10, half for 11–20, a quarter for 21–30, and so on. `halving_rate` in `../shared/optimizer.py` is the single implementation of this schedule; the classification trial and historical decay experiment both use it. Adam's moment estimates are preserved across rate changes.
- Decision history for the report: initial experiments used a constant learning rate and showed large epoch-to-epoch fluctuations, especially on SwissRoll. Halving reduced late fluctuations in three-seed comparisons. Inverse-time decay was evaluated as an alternative with a classical SGD step-size property, but had larger observed late fluctuations under the tested settings. The user chose halving for this finite project. The alternative is retained only in the historical comparison experiment so its graphs can be reproduced; it is not used by classification training.
- Re-ran the classification grid with halving and stored its results separately at `results/softmax_classification_halving/`, preserving constant-rate results. The selected validation-accuracy peaks were SwissRoll 57.62% (initial rate 0.05, batch 128, epoch 12) and GMM 51.46% (initial rate 0.05, batch 128, epoch 13). These are validation-selected peaks from one seed, not independent test scores. GMM's smallest-rate batch-512 run hit the 120-epoch cap, so it should not be assumed converged.
- The comparison script now compares initial rates with halving and writes to a separate default output directory, so previous constant-rate reports are not overwritten. Existing constant-rate Adam behavior remains available to the least-squares and historical diagnostic experiments; the chosen classification path uses halving.
- Verified all 13 unit tests and reloaded both selected checkpoints to reproduce their validation accuracy. The finite halving schedule reduces late movement but does not guarantee generalization or meet the notes' infinite non-summability condition for classical SGD.

## 2026-12-02 · Frontal-check preparation

- Created [the ten-page Part I study guide](guides/frontal-check-guide.pdf) for the oral check. It follows a training batch through the code, uses one two-class prediction to explain loss and gradients, and uses two Adam updates to explain why bias correction continues after the first batch.
- Used the saved gradient-test, least-squares, classification and SwissRoll figures so the team can rehearse against the actual experiments. The ten-page limit favors worked examples and explanations of the design trade-offs over algebraic derivations. The guide distinguishes checkpoint selection from stopping and compares the linear model's limits with the effect of the learning-rate schedule.
- Verified the worked example with `loss_and_gradient`, recomputed the selected training and validation metrics from both saved checkpoints, and checked the decay comparison against the recorded trials. Confirmed the PDF has ten searchable, bookmarked pages and visually reviewed each rendered page.
- Added a [Hebrew edition of the frontal-check guide](guides/frontal-check-guide-he.pdf). The explanations, tables, chart axes and legends are in Hebrew. Code identifiers retain their spelling so the team can find each function during rehearsal. The figures use the original experiment routines and saved classification histories. Checked right-to-left layout, signs and decimals, searchable Hebrew text, and navigation across all ten pages.

## 2026-12-05 · Lecture follow-up on SGD and Adam epsilon

- Added plain mini-batch SGD alongside Adam in `../shared/optimizer.py`. SGD subtracts the learning rate times the current batch gradient and stores no moments. Adam rescales each coordinate using its gradient history. Sharing the batch loop, halving schedule and epoch callback keeps the comparison focused on how the weights are updated.
- The classification command accepts `--optimizer sgd` or `--epsilon 0.1` for Adam. The latter changes the positive offset in Adam's denominator. It reduces a step most when that coordinate's typical gradient magnitude is small, which can damp fluctuations or slow useful progress. The gradient-check perturbation is a separate parameter.
- Repeated the original six-setting grid for each new option, with seed 42 and the existing validation selection and stopping rules. Stored the selected weights, full training/validation histories and plots in `results/softmax_sgd_halving/` and `results/softmax_adam_epsilon_0.1_halving/`. Earlier Adam results use epsilon 1e-8.

| Best validation accuracy in the original grid | SwissRoll | GMM |
| --- | ---: | ---: |
| Adam, epsilon 1e-8 | 57.62% | 51.46% |
| Adam, epsilon 0.1 | 56.74% | 50.94% |
| Plain SGD | 56.50% | 50.29% |

- To distinguish a high checkpoint from sustained performance, `experiments/compare_optimizers.py` uses batch 128, raw column-oriented inputs, zero weights, five paired shuffle seeds (42–46) and 30 epochs. All settings halve the starting rate every ten epochs. Adam starts at 0.05 with epsilon 1e-8, 0.0001, 0.01 or 0.1. SGD starts at 0.05 or 0.5 because the same rate gives different update sizes with and without Adam's rescaling. Per-seed checkpoint and late-window statistics and plots of epoch means are in `results/optimizer_comparison/`.
- Verified SGD against the same direct least-squares solution as Adam. After 150 epochs at constant rate 0.01, SGD's distance to the solution was 0.0000922 and its loss gap was 4.26e-9. At 0.003 the distance was 0.01518. The smaller rate was slower on this problem. See `results/least_squares/sgd_least_squares.png`. All 15 tests passed, including hand-calculated scheduled SGD and increased-epsilon Adam updates.

### Average validation performance over epochs 21–30 and five seeds

| Method | Starting rate | SwissRoll accuracy | SwissRoll loss | GMM accuracy | GMM loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adam, epsilon 1e-8 | 0.05 | 49.70% | 0.693572 | 49.09% | 1.217340 |
| Adam, epsilon 0.0001 | 0.05 | 49.71% | 0.693571 | 49.08% | 1.217333 |
| Adam, epsilon 0.01 | 0.05 | 50.04% | 0.693461 | 49.10% | 1.216880 |
| Adam, epsilon 0.1 | 0.05 | 50.59% | 0.693204 | 49.25% | 1.216116 |
| SGD | 0.05 | 52.89% | 0.693154 | 49.46% | 1.216969 |
| SGD | 0.5 | 50.62% | 0.693198 | 49.18% | 1.216212 |

- At starting rate 0.05, SGD beat baseline Adam on late accuracy for all five paired seeds on both datasets. Its mean absolute change between successive epochs fell to 2.60 percentage points on SwissRoll and 0.030 on GMM, versus 4.11 and 0.947 for baseline Adam. SGD approached the GMM loss minimum more slowly.
- Raising Adam's epsilon to 0.1 lowered late validation loss on both datasets for all five seeds. It gave the lowest mean GMM loss of the six settings. Its late accuracy movement was 3.43 and 0.336 percentage points respectively. Epsilon 0.0001 nearly overlapped the original curves.
- Retained the original Adam default for reproducibility and because it still won the original grid on peak validation accuracy. SGD at 0.05 is the strongest of the six settings for sustained accuracy in this window. Window averages describe a training trajectory. The seeds reuse the same validation samples, so they measure sensitivity to shuffling and provide no independent test score. The linear boundary still limits SwissRoll.
- Reloaded all six selected checkpoints across the original and two new grids and reproduced their recorded training and validation metrics. Replaying both original Adam trials reproduced their saved weights and full histories.

## 2026-12-05 · Higher least-squares rates and separate comparison figures

- Replotted Adam and SGD at constant rates 0.01, 0.05 and 0.1 with the same features, initial weights and shuffle seed 42. The original noisy targets have a fitted minimum loss of 0.0046912562. The upper panels show weight distance and loss above this minimum with batches of 20. Higher rates sped up early progress but increased late fluctuations in this setting.
- The lower panels mark 1e-15 and vary one feature of the problem at a time. With all 200 noisy samples per update, batch disagreement disappears and the weights can approach the direct solution to floating-point precision. With noise-free targets and batches of 20, every batch shares a zero-loss solution. Full-batch runs use 800 epochs and mini-batch runs 150 epochs, so their horizontal axes represent different update budgets.

| Final result at rate 0.1 | Adam (epsilon 1e-8) | SGD |
| --- | ---: | ---: |
| Noisy mini-batch distance to fitted weights | 0.03854 | 0.003250 |
| Noisy full-batch distance to fitted weights | 2.625e-16 | 8.861e-16 |
| Noise-free mini-batch loss | 2.211e-22 | 1.868e-32 |

- Each dataset now has one Adam epsilon figure and one original-Adam-versus-SGD figure. Both show validation accuracy and loss averaged over the same five seeds. The regenerated 60-trial CSV matched the earlier file byte for byte.
- The local optimizer default changed to epsilon 0.1 during this work. Kept that default and made the 1e-8 baseline explicit in the least-squares and historical comparison scripts. The classifier routes each setting to its corresponding results directory. Updated the tests to distinguish the default step from an explicit epsilon override and to reproduce the original convergence test at 1e-8. All 15 tests passed. Checked all six figures visually.

## 2026-12-05 · Selected Adam epsilon 0.1

- The team selected 0.1 as the only Adam epsilon for the current least-squares demonstration and Adam-versus-SGD figures. Both now use the shared optimizer default. This supersedes the preceding plots and baseline table for the report. The earlier four-epsilon sweep is available with `--compare-epsilons` for explaining the decision.
- At learning rate 0.1, Adam's final distance to the noisy least-squares fit was 0.01457 with batches of 20 and 2.661e-16 with batches of 200. With noise-free targets and batches of 20, final loss was 3.989e-34. The noisy minimum loss was 0.0046912562. Epsilon and learning rate are separate settings even when both equal 0.1.
- Repeated the 30 paired classification trials and checked every row of `results/optimizer_comparison/optimizer_trials.csv` against the corresponding earlier trial. Mean validation accuracy over epochs 21–30 at starting rate 0.05 was 50.59% for Adam and 52.89% for SGD on SwissRoll, and 49.25% for Adam and 49.46% for SGD on GMM. Adam had the lower mean GMM loss (1.216116 vs 1.216969). All 15 tests passed. Inspected the three regenerated figures and their epsilon labels.

## Next steps

Use the study guide for the frontal check, then assemble the Part I submission report from the verified experiments and best-run figures. The later network architecture is not specified in the supplied Part I brief.
