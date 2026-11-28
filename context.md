# Project context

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

Class counts are approximately balanced; exact counts and every array shape are printed by `scripts/inspect_data.py`. Inspection only reads the files.

Two fresh inspection runs both exited successfully and produced identical output. `pip check` reported no broken dependencies. NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2 imported successfully. Matplotlib reported a cache-directory permissions warning in the restricted sandbox; future plotting commands may need `MPLCONFIGDIR` set to a writable project directory. No plotting was required for this step.

## 2026-11-20: softmax loss and gradient

- Added `softmax.py` with an `add_bias` helper and `loss_and_gradient`. Features (including the bias row) have shape `(features + 1, samples)`, weights have shape `(features + 1, classes)`, and targets have shape `(classes, samples)`. Biases are the final weight row. This follows the course notation and avoids separate bias derivatives; the trade-off is explicitly adding a row of ones.
- For scores `W.T @ X`, subtract the largest score per sample before computing log probabilities. Compute the loss directly from log probabilities, which avoids both exponential overflow and taking the logarithm of an underflowed probability. The gradient is `X @ (P - C).T / samples`; it applies to targets whose columns sum to one. The functions do not normalize inputs or loop over samples.
- Added a reproducible directional gradient test with seed 42 and a generated plot in `results/softmax_gradient_check.png`. The direction includes the bias weights. Halving the step approximately halves the loss change and quarters the first-order Taylor remainder, as expected. The plot is generated locally and ignored by Git; its script is tracked.
- Three unit checks passed: a hand-computed loss and gradient including bias, finite results with extreme logits, and central-difference checks of every weight. A smoke check on the first 100 training samples of each supplied dataset produced the expected uniform-class loss `log(number of classes)` at zero weights.

- Changed the gradient-test plot to the notes' format (section 2.10.1): ε_k = 0.1·0.5^k for k = 1..8, both errors on a semilogy plot against k. The zero-order error halves and the first-order error quarters at each step. The direction is still normalized and includes the bias row; the inner product with the gradient is trace(dᵀG) (section 2.10.5).

## 2026-11-22: Adam optimizer

- Pulled the user's gradient-test graph changes from `origin/main` before starting; retained the updated plot and its notes format.
- Added `optimizer.py`: `Adam.step` maintains exponential averages of the gradient and squared gradient, applies bias correction, and updates one weight array. `minimize` shuffles column-oriented samples each epoch, uses every mini-batch including a smaller final batch, and evaluates full-data loss before training and after each epoch. It accepts the existing softmax objective interface and creates fresh optimizer state on each call.
- Adam was chosen as requested. Its coordinate-specific adaptive updates can make tuning easier, but it stores two extra arrays and its learning rate still needs tuning. The default learning rate is 0.01; beta1=0.9, beta2=0.999, epsilon=1e-8. Full-data loss each epoch makes progress easy to inspect but adds computation; it is not used in the update. The optimizer operates on one weight array; multi-layer models can later extend this interface if needed.
- Added a seeded synthetic least-squares experiment and compared against `numpy.linalg.lstsq`. With 200 samples, batch size 20, and 150 epochs, loss fell from 0.57937783 to 0.00471653; the direct solution's loss was 0.00469126. The gap is expected because mini-batch gradients remain noisy with a constant learning rate. The plot is generated at `results/adam_least_squares.png` and is not tracked.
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

## Next steps

Review the generated plots and experiment choices for the report. Consider additional seeds and a lower learning rate for SwissRoll to assess the stability of the observed peaks. The later network architecture is not specified in the supplied Part I brief.
