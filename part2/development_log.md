# Part II development log

This log follows our work one task at a time. Each entry records the questions we discussed, the decisions we made, how we verified the work and what remains open. Earlier experiments are in [the Part I notes](../part1/context.md).

## 2026-12-15 — Project setup

### Questions and decisions

- **Is Part II a new project?** We are continuing in the same repository. The network will learn features before the Part I softmax classifier. SwissRoll and GMM give us the same training and validation splits for comparison.
- **What can we reuse?** We can keep the optimizer, data conventions and experiment methodology. In Task 3 we will extend softmax to propagate derivatives to its inputs. Packing parameters into a vector will let us reuse the optimizer's single-array interface, with the added work of mapping slices back to layer shapes.
- **Why use another branch?** A separate branch could isolate development. We chose to stay on `main` and mark the baseline with a local `part-1` tag. The tag preserves the tracked commit. It excludes the two untracked Part I study guides in `output/`.
- **Was the repository current?** The fast-forward-only pull reported that `main` was up to date with `origin/main` at `7d86eac`. All 15 existing tests passed. We verified the local tag points to that commit. The sandbox initially blocked Git metadata writes, so the pull and tag creation were retried with permission.
- **How will we work?** Focus on code, tests and experiments. Keep the report and presentation for a later phase. Explain each task, implement it, verify it, update this log and pause for review before moving on.

## 2026-12-15 — Task 1, standard fully connected layer

### Forward pass

In [layers.py](layers.py), `dense_forward(x, weights, bias)` computes

$$
Z = WX+b, \qquad Y = \tanh(Z).
$$

Each column contains one sample. With $m$ samples, $p$ input features and $q$ output features, the arrays have these shapes.

| Array | Shape | Role |
| --- | --- | --- |
| $X$ | $p \times m$ | Input batch |
| $W$ | $q \times p$ | One row per output feature |
| $b$ | $q \times 1$ | Bias shared across all samples |
| $Y$ | $q \times m$ | Layer output |

The bias stays separate so we can test its derivative independently. A flat bias of length $q$ could accidentally add one value per sample when $m=q$. We require a column and test that the ambiguous shape is rejected.

### Backward pass

Given the output gradient $G=\partial L/\partial Y$, the chain rule first gives $D=G\odot(1-Y^2)$, where the square and product are elementwise. Then `dense_backward(x, weights, output, output_gradient)` returns the following derivatives in order.

$$
\frac{\partial L}{\partial X}=W^T D, \qquad
\frac{\partial L}{\partial W}=DX^T, \qquad
\frac{\partial L}{\partial b}=\sum_{i=1}^{m}D_{:,i}.
$$

Every sample uses the same bias, so its contributions add up. The bias gradient keeps its column shape. For a mean loss, the loss derivative already contains the factor $1/m$. Dividing again here would shrink the gradients at every layer.

### Design choices and trade-offs

- The layer uses two NumPy functions. Reusing the forward output saves recomputing tanh and keeps the formulas visible. The caller must retain the matching inputs, weights and output until backpropagation.
- We use tanh because it is smooth. ReLU has a kink at zero and is linear on either side, which can make Taylor error plots hard to interpret.
- The direct Jacobian transpose check uses only the backward operation needed for training. Each plot covers one direction, so we also test every coordinate on small examples.

### Verification

The [Jacobian experiment](experiments/jacobian_check.py) uses seed 42, three inputs, four outputs and eight samples. For each argument $a$ in $X,W,b$, hold the other two fixed. Choose a unit direction $d$ and project the output change onto a fixed output gradient $G$ using the sum of elementwise products.

$$
\Delta = \langle G, f(a+\epsilon d)-f(a)\rangle, \qquad
E_0=|\Delta|, \qquad E_1=|\Delta-\epsilon\langle J_a^T G,d\rangle|.
$$

We use the Part I sequence $\epsilon_k=0.1\cdot 2^{-k}$ for $k=1,\ldots,8$. Each halving should leave approximately half the change and one quarter of the first-order remainder. All seven transitions passed the 5% relative tolerance for both ratios in all three plots.

| Variable | First-order error at k = 1 | First-order error at k = 8 |
| --- | ---: | ---: |
| Input | 1.0362e-4 | 6.3452e-9 |
| Weights | 2.2627e-4 | 1.3335e-8 |
| Bias | 1.7298e-3 | 1.0579e-7 |

![Jacobian transpose checks for the input, weights and bias](results/dense_jacobian_check.png)

The [five new tests](tests/test_layers.py) cover hand-calculated forward and backward examples, central differences for all entries with batch sizes 1 and 5, invalid shapes and convergence rates. The central differences use step 1e-5, relative tolerance 1e-6 and absolute tolerance 1e-9. All 20 tests passed, including the 15 Part I tests.

### Reproduce and review

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m part2.experiments.jacobian_check
```

Task 1 is ready for review. Task 2 will introduce the residual block and its skip connection. No network training has started.

## 2026-12-15 — Task 1 discussion

**What are forward propagation, tanh and backward propagation?**

- Forward propagation computes the output of each layer using its current weights and biases. Each layer passes its output to the next. In the complete classifier, softmax will turn the final scores into class probabilities.
- The activation function tanh maps each weighted sum into the interval $(-1,1)$. Its curved shape lets the network learn nonlinear relationships such as the spirals in SwissRoll. Stacking weighted sums and biases alone would still give a single affine transformation.
- Backward propagation uses the chain rule to calculate how sensitive the loss is to each weight, bias and input. Each layer passes the input derivative back to the preceding layer. The optimizer uses the parameter derivatives to update the weights and biases.

### One neuron, one sample

We ran this example through the Task 1 functions. With $x=2$, $w=0.5$ and $b=0$, the forward pass gives $z=wx+b=1$ and $y=\tanh(1)\approx0.7616$. For illustration, use target 1 and squared loss $L=(y-1)^2/2$. The project classifier uses softmax cross-entropy.

The derivative of the loss with respect to the output is $y-1\approx-0.2384$. Multiplying by the local slope $1-y^2\approx0.4200$ gives $\partial L/\partial z\approx-0.1001$. Multiplying this by $x$ gives the weight derivative $-0.2002$, multiplying by $w$ gives the input derivative $-0.0501$, and the bias derivative is $-0.1001$.

One illustrative SGD step with learning rate 0.1 increases the weight to 0.5200 and bias to 0.0100. The next forward pass gives 0.7818, closer to the target. The loss falls from 0.0284 to 0.0238.

### Where do the samples, inputs and weights come from?

We chose the scalar values above by hand to make the arithmetic easy. The Jacobian experiment generates synthetic values using NumPy seed 42. The SwissRoll training data come from the supplied MATLAB file. We inspected both the experiment arrays and the first columns of the dataset.

- One sample is one example. The first SwissRoll training point is approximately (-0.027, 0.007), with label [1, 0]. The two coordinates are features of the same point. The input array Yt has 2 rows and 20,000 columns. Each column of Ct gives the corresponding label.
- For Task 1 we chose 8 synthetic samples with 3 features each and a layer with 4 neurons. Distinct dimensions help reveal swapped axes. X has shape (3, 8), W has shape (4, 3), and b has shape (4, 1). We drew them from zero-mean normal distributions with standard deviations 1, 0.5 and 0.2, respectively.
- Each neuron has one row of weights and one bias shared across all samples. The first synthetic input is approximately [0.305, -0.017, 0.369]. The four neurons produce [0.013, -0.036, 0.070, 0.206] for this input. The complete output has shape (4, 8).
- The experiment checks derivatives at these values. In training, the first layer takes its inputs from the data, later layers take the preceding outputs, and the optimizer adjusts the weights and biases.

### How does the Jacobian test differ from the Part I gradient test?

Both tests ask whether a derivative predicts the change from a small perturbation. The [Part I gradient test](../part1/experiments/gradient_check.py) perturbs the softmax weights, including the bias row, and measures the change in one scalar loss. The [Task 1 test](experiments/jacobian_check.py) checks a layer with 32 output values (4 neurons across 8 samples). Flattening the arrays, the Jacobian with respect to the 12 weights would have 32 rows and 12 columns.

We test the transposed Jacobian directly. A fixed random matrix $G$ stands in for the derivative arriving from the next layer. The weighted sum $s=\sum_{i,j}G_{ij}Y_{ij}$ is a scalar. Its derivative with respect to any argument $a$ is $J_a^T G$ after flattening. This is precisely what the backward pass computes, so the Part I gradient test applies to this weighted sum. We test $X$, $W$ and $b$ separately and supplement the directional plots with central differences.

Both tests expect the uncorrected change to roughly halve and the first-order remainder to roughly quarter when the step halves. In Task 3 the whole network ends with one loss, so we will use a gradient test again.

### Does the Jacobian come from having multiple layers?

Even one layer with three inputs and four outputs has a 4 × 3 input Jacobian for one sample. Each row is the gradient of one output with respect to the three inputs, written as a row. Full connectivity means that each input can influence all four outputs of that same sample. Changing one sample's input leaves the other samples' outputs unchanged in this layer. Changing a shared weight can affect all samples.

For a scalar loss, backpropagation combines the four paths into each input using the chain rule. For example, $\partial L/\partial x_1 = \sum_{j=1}^4 (\partial L/\partial y_j)(\partial y_j/\partial x_1)$. The result for one sample is a single three-component input gradient. More layers mean repeating this operation.

### Did Part I use a gradient because each neuron had only one input?

Each SwissRoll class score used both coordinates and its own bias. For one point, the two scores became two probabilities. If the correct class was the first and its predicted probability was 0.8, the cross-entropy was $-\log(0.8)\approx 0.223$. We averaged these losses over the batch. The result was one scalar with six derivatives, one per entry of the 3 × 2 weight matrix including biases.

Softmax itself has a Jacobian. Combining it with cross-entropy simplifies the derivative with respect to the scores to the probabilities minus the targets, divided by the sample count. Part I used that formula directly and tested the entire scalar loss. Task 1 tests the layer on its own, before a loss has been applied.

## 2026-12-15 - Repository organization

**How can we keep the Part 1 work accessible while starting Part 2?** We grouped each assignment's experiments, tests and results under its own directory. The [Part 1 index](../part1/README.md) connects each experiment to its figures and data. The two original study guides are in [part1/guides](../part1/guides/). We kept one copy of the datasets and moved the softmax, optimizer and inspection tool into [shared](../shared/).

The trade-off is a change in module paths. Run commands from the repository root using the examples in the [README](../README.md). Default paths now resolve relative to each package, so the two assignments write to separate results folders. The explicit learning-rate comparison output option still accepts a caller-supplied path.

All 20 tests passed after the move. The inspection tool validated the three datasets, and all nine experiment modules imported successfully. We regenerated the softmax gradient plot, both least-squares plots and the dense layer Jacobian plot in a temporary directory. All four matched the stored images byte for byte. A sandbox permission error interrupted the first temporary run, which succeeded on retry. We kept the saved training runs intact.

## 2026-12-20 — Task 2.1, understanding residual blocks

**What does a skip connection do?** The input follows two paths. One passes it through unchanged. The other computes a learned correction $F(X)$. Adding the two gives $Y=X+F(X)$. A block can preserve its input exactly by learning a zero correction.

For Task 2 we chose $H=\tanh(W_1X+b_1)$ and $F(X)=W_2H+b_2$. We can reuse the Task 1 dense layer for $H$. Leaving the final sum unactivated preserves the direct path. The addition requires matching input and output shapes. For the previous example with 3 features, 8 samples and 4 hidden neurons, $W_1$ is 4 × 3 and $W_2$ is 3 × 4. The hidden layer produces 4 × 8 values and the correction returns to 3 × 8.

**Why does this help backpropagation?** For an incoming gradient $G$, the input gradient is $G+J_F(X)^T G$. The first term comes directly from the skip path. It can carry gradient through a block when the tanh derivative is small. The two terms can also partially cancel, so the skip connection does not guarantee stable gradients.

We checked a scalar example with $x=2$, $F(x)=0.1\tanh(x)$ and zero biases. The correction is 0.096403 and the output is 2.096403. The correction's derivative is 0.007065 and the full derivative is 1.007065. A centered difference with step 1e-5 agreed with the full derivative to within 1e-10.

The next step is the forward pass. Setting $W_2=0$ and $b_2=0$ should give $Y=X$ for every input, which provides an exact test of the skip path.

## 2026-12-20 — Task 2.2, residual forward pass

Added `residual_forward(x, w1, b1, w2, b2)` in [layers.py](layers.py). It reuses `dense_forward` for the hidden activation, computes the correction with `w2 @ hidden + b2`, then adds the original input. The function returns only the output, consistent with the dense layer interface. The backward pass will need the hidden activation, which we can recompute from the input and first-layer parameters.

We check that the second weight matrix maps back to the original feature count and that the second bias is a column. Otherwise NumPy could silently repeat one feature across the output or apply a different bias per sample.

The [three new tests](tests/test_layers.py) verify a hand-calculated batch, an exact identity when the correction is zero, and rejection of unintended broadcasting. The scalar example from Step 2.1 produced 2.0964027580075815. All 23 project tests passed. To rerun only the new tests from the repository root, use `python -m unittest part2.tests.test_layers.ResidualForwardTests -v` in the project environment.

Next is Step 2.3, deriving and implementing the backward pass through both paths.

## 2026-12-20 — Task 2.3–2.6, residual backpropagation and verification

### How do the two paths contribute to the gradient?

For $Y=X+W_2H+b_2$ with $H=\tanh(W_1X+b_1)$, the incoming gradient $G=\partial L/\partial Y$ goes to both terms in the addition. The identity path contributes $G$ to the input gradient. The correction path first propagates through the second weight matrix, then through tanh. Let $D=(W_2^T G)\odot(1-H^2)$.

| Returned derivative | Formula |
| --- | --- |
| Input | $G+W_1^T D$ |
| First weights | $DX^T$ |
| First bias | $\sum_i D_{:,i}$ |
| Second weights | $GH^T$ |
| Second bias | $\sum_i G_{:,i}$ |

The sums run over sample columns. The [backward pass](layers.py) returns the five derivatives in the order of the forward arguments. It recomputes the hidden activation and reuses the dense backward pass. This costs one extra matrix multiplication and tanh evaluation per backward pass, while keeping the forward interface simple. The output gradient must have the same shape as the block output to prevent accidental broadcasting.

### Tests and results

The [tests](tests/test_layers.py) include a hand calculation through both paths. With zero second weights, the input gradient equals the incoming gradient exactly and the first weight and bias gradients vanish. The second weights and bias can still receive a gradient. We also checked every coordinate against central differences for a single sample with two hidden neurons and a batch of five with four hidden neurons. The step was 1e-5 with relative tolerance 1e-6 and absolute tolerance 1e-9.

The [direct Jacobian transpose experiment](experiments/jacobian_check.py) uses seed 42, three input features, four hidden neurons and eight samples. We perturb one argument at a time using the Task 1 step sequence.

| Variable | First-order error at k = 1 | First-order error at k = 8 |
| --- | ---: | ---: |
| Input X | 2.3890e-5 | 1.4804e-9 |
| Weights W1 | 1.1192e-4 | 6.7352e-9 |
| Bias b1 | 3.7359e-4 | 2.3905e-8 |
| Weights W2 | 2.2204e-16 | 1.7545e-16 |
| Bias b2 | 6.9389e-17 | 6.1257e-17 |

**Why do the last two plots look different?** When only $W_2$ or $b_2$ changes, $H$ stays fixed. For instance, adding $\epsilon d$ to $W_2$ changes the output by exactly $\epsilon dH$. There is no quadratic term, so the first-order remainder fluctuates around zero due to rounding. Its largest observed magnitude across both variables was about 4.01e-16. The test uses an absolute limit of 1e-13 for these two remainders. For the other three variables it checks that the remainder roughly quarters. The zero-order error roughly halves for all five. Each ratio check allows 5% relative error.

![Five residual block Jacobian transpose checks](results/residual_jacobian_check.png)

Run the following commands from the repository root in the project environment.

~~~powershell
python -m unittest discover -v
python -m part2.experiments.jacobian_check
~~~

All 28 tests passed, including eight residual block tests. Regenerating both figures left the standard layer plot unchanged. Task 2 is complete. Task 3 will connect the layers to the softmax loss.

## 2026-12-20 — Naming the gradient in the backward pass

We chose `output_gradient` for the gradient of the loss with respect to a layer's output, $G=\partial L/\partial Y$. This makes the distinction between `output` (the values computed in the forward pass) and `output_gradient` (how sensitive the loss is to those values) explicit. Both backward functions, the Jacobian checks and the tests use the same name. The argument order and calculations are unchanged.

### What does the output gradient contain?

Each entry $G_{ij}=\partial L/\partial Y_{ij}$ describes the sensitivity of the scalar loss to output feature $i$ of sample $j$. In the residual check, both matrices have three rows and eight columns. With seed 42 the first sample has output approximately [0.009, -0.030, 0.353] and gradient [-0.639, 0.586, -1.133].

The isolated test draws a fixed random $G$ to stand in for a gradient from the next layer. It is exactly the derivative of the test objective $s(Y)=\sum_{i,j} G_{ij}Y_{ij}$. Increasing just the first output of the first sample by 0.01 changes this score by about -0.00639. During training, backpropagation computes $G$ from the actual loss through the later layers. For a small change to one entry, the same multiplication gives a first-order estimate of the loss change.

## 2026-12-20 — Task 3 discussion before implementation

**What remains when each layer already passes its own tests?** We need to connect a configurable sequence of layers to the Part 1 classifier, propagate the actual mean loss gradient through the sequence, and verify all parameters together. A layer can pass in isolation even if the network passes it the wrong activation or stores its gradient in the wrong position.

For example, eight SwissRoll points form a 2 × 8 batch. A dense layer produces 4 × 8 features. A second dense layer or a residual block can preserve that shape. The classifier appends one bias row and produces 2 × 8 probabilities, then the labels give one mean cross-entropy loss.

The [softmax routine](../shared/softmax.py) currently returns the loss and weight gradient. Step 3.1 will also compute the gradient with respect to the last hidden features while preserving the existing Part 1 calls. With the bias in the last weight row, the required gradient is $W_{\mathrm{out}}[:-1,:](P-C)/m$. This supplies the last hidden layer's `output_gradient`. Each layer then passes its input gradient to the previous layer.

We plan to keep the forward activations and pack all weights and biases in a fixed order for the [optimizer](../shared/optimizer.py). The gradients must use the same order. We will check both architectures at multiple depths by perturbing all parameters together and plotting the scalar loss change and first-order remainder. The training experiments belong to Task 4.

## 2026-12-20 — Task 3, complete neural networks

### 3.1 — How does softmax supply the first output gradient?

The [shared softmax module](../shared/softmax.py) now exposes stable log probabilities for prediction. Its original three-argument call still returns the loss and the gradient of the classifier weights. With `return_input_gradient=True`, a third result gives the gradient of the loss with respect to the supplied feature matrix.

Let $A$ be the final hidden activations with a row of ones appended and $W$ the classifier weights. For scores $W^T A$, the score gradient is $E=(P-C)/m$. The gradients are $AE^T$ for the weights and $WE$ for the augmented features. We drop the last row of $WE$ because the corresponding feature is constant. The other rows become the final hidden layer's `output_gradient`. This is where the random matrix from the isolated layer checks is replaced by the derivative from the labels and predictions.

### 3.2–3.5 — Architecture, initialization and propagation

The [Network class](network.py) accepts a sequence of dense widths and an optional sequence of residual inner widths. If the sequences have lengths $d$ and $r$, the network has $L=d+r+1$ layers, counting softmax. Each residual block preserves its incoming width. An empty pair of sequences lets us compare directly against Part 1.

We draw independent normal weights with mean zero and standard deviation 0.5 for the dense layers, residual blocks and classifier. All biases start at zero. The random seed defaults to 42. This matches the weight distribution used in the earlier layer checks.

We pack arrays in row-major order, following the forward pass. A dense layer contributes $(W,b)$ and a residual block contributes $(W_1,b_1,W_2,b_2)$. The classifier comes last, including its final bias row. The flat vector fits the existing Adam and SGD interface. Unpacking produces views, so modifying a view changes the vector. We check shapes and test a round trip with unique values to catch ordering errors.

The forward pass keeps each layer's input and output for that batch. Backpropagation visits the layers in reverse, passing each input gradient to the preceding layer. The gradients are stored by layer index before packing in forward order. Keeping activations uses memory proportional to the batch size and the sum of layer widths. The residual block still recomputes its internal tanh values to keep its existing interface.

### 3.6 — Does the complete gradient predict the loss change?

The [gradient experiment](experiments/network_gradient_check.py) uses eight generated two-dimensional points, two classes, width four and seed 42. Each network receives a normalized random direction over every parameter, including all biases. For $k=1,\ldots,8$, set $\epsilon=0.1\cdot 2^{-k}$ and $\Delta=L(\theta+\epsilon d)-L(\theta)$, where $L$ here denotes mean loss. Compare $|\Delta|$ with $|\Delta-\epsilon\nabla L(\theta)^T d|$.

| Hidden architecture | Parameters | Final first-order error | Last zero-order ratio | Last first-order ratio |
| --- | ---: | ---: | ---: | ---: |
| 2 dense | 42 | 1.041e-8 | 0.4999 | 0.2500 |
| 4 dense | 82 | 4.535e-9 | 0.5024 | 0.2500 |
| 1 dense and 1 residual | 62 | 7.047e-9 | 0.5001 | 0.2500 |
| 1 dense and 3 residual | 142 | 1.058e-8 | 0.5001 | 0.2500 |

![Full-network gradient checks at two depths](results/network_gradient_check.png)

The last three step halvings met the 5% relative tolerance around 0.5 and 0.25. At larger steps, higher-order terms can still affect these ratios. The [CSV](results/network_gradient_check.csv) contains all 32 measurements. We independently checked every parameter of two small three-class networks by central differences, using nonzero biases and the predicted probability of the correct class to calculate the numerical loss.

### 3.7–3.8 — Prediction and training checks

The network returns one probability column per sample. Prediction takes the class with maximum probability in each column. Accuracy is the fraction matching the target classes.

For the [optimizer integration test](tests/test_network_training.py), we used the four corners $(\pm1,\pm1)$, labeling opposite signs as class 1. We trained on all four examples per update for 150 epochs, starting each model from its seed 42 initialization. Adam used learning rate 0.05 and the shared epsilon of 0.1. SGD used learning rate 0.3.

| Model | Optimizer | Initial loss | Final loss | Correct training predictions |
| --- | --- | ---: | ---: | ---: |
| Standard | Adam | 0.735166 | 0.011131 | 4/4 |
| Standard | SGD | 0.735166 | 0.018501 | 4/4 |
| Residual | Adam | 0.695353 | 0.001228 | 4/4 |
| Residual | SGD | 0.695353 | 0.002854 | 4/4 |

These four points confirm the networks can learn XOR. They provide no estimate of validation performance. A separate run with seven samples and batch size three verified reproducibility across shuffled batches, including the final one-sample batch.

### Reproduction

Run from the repository root with the project environment active.

~~~powershell
python -m unittest discover -v
python -m part2.experiments.network_gradient_check
~~~

All 37 tests passed. We reviewed the four plots and verified the CSV against a second run. Task 4 will investigate the actual SwissRoll and GMM training and validation splits.

### 2026-12-20 — Is Xavier initialization in our notes?

We removed the original width-dependent initialization at the team's request. We found no Xavier or Glorot initialization rule in the available course materials. Backpropagation slide 26 discusses how weight size affects gradients. The Part 1 brief permits random weights for gradient tests. We chose a fixed standard deviation of 0.5 to match Tasks 1 and 2. The course does not prescribe that value. The simpler choice may need tuning for wider layers.

We regenerated the Task 3 plots and measurements above. The four-layer standard network's first-order error exceeds its zero-order error at the largest step, then falls by approximately four per halving. All small-step ratio checks passed. At 100 epochs the standard network with SGD classified all four XOR points correctly but its loss of 0.048931 exceeded the threshold of 0.036758. We used 150 epochs for all four XOR runs and retained the original threshold of 5% of initial loss. The initialization test now checks the seeded normal draws and zero biases.

### What do `__init__` and `initialize` do in `network.py`?

We traced `model = Network(2, (4,), 2, residual_widths=(4,))`. Python calls `__init__` to validate the widths and record the shapes. The dense layer maps two features to four using 8 weights and 4 biases. The residual block keeps four features and uses two sets of 16 weights and 4 biases. The classifier stores 8 weights and 2 biases in a 5 × 2 matrix. The total is 12 + 40 + 10 = 62 trainable scalars, independent of batch size.

`model.initialize(seed=42)` fills these shapes. The alternating shape entries pair each weight matrix with its bias column. The classifier keeps its last row at zero for the biases. The method returns a separate flat vector of length 62. Its first two values are approximately 0.152 and −0.520. The same model can generate another starting vector by changing the seed, which lets us test initializations while holding the architecture fixed.

### Why initialize the softmax classifier?

Softmax itself is a fixed function that converts scores into probabilities. The classifier first learns how to turn the last hidden features into one score per class. Each column of `classifier` contains that class's weights and a final bias. With four hidden features and two classes we need eight weights and two biases, even though the raw SwissRoll input has only two coordinates.

We checked one example with features [1, 2], target [1, 0] and a zero classifier. Both probabilities were 0.5. The classifier weight gradients were nonzero, but the gradient reaching the hidden features was [0, 0] because it multiplies the score gradient by the classifier weights. Starting with zero weights can still work after the first update. We use random weights to let the hidden layers receive a learning signal from the first step, and keep biases at zero.

## 2026-12-26 — Bias representation and initialization

**Why do dense and residual layers use bias columns while the classifier uses a bias row?** Both compute the same weighted sum. A hidden layer uses one row of weights per neuron and adds a column of biases across all samples. Keeping the biases separate makes their Jacobian tests straightforward. The Part 1 classifier stores each class in a column, so its last row holds one bias per class. Appending a constant one to each sample multiplies each bias by one when the classifier transposes the matrix. This preserves the Part 1 interface. We verified that both layouts produced identical scores on two samples. For the first output of the first sample, both give 1 × 1 + 2 × 3 + 0.5 = 7.5.

**Why start biases at zero?** Random weights already give neurons different starting points. Zero biases add no initial offset and remain trainable. The constant row of ones stays fixed. In a two-class example with equal probabilities and both labels in the first class, the mean bias gradient was [-0.5, 0.5]. An SGD step of size 0.1 would move the biases from [0, 0] to [0.05, -0.05]. The nonzero random biases in the isolated Jacobian tests are test inputs, separate from network initialization.

## 2026-12-26 — How do `pack` and `unpack` work?

The optimizer updates one vector. Each layer uses matrices and bias columns. We traced `Network(2, (4,), 2, residual_widths=(4,))` using the numbers 0 through 61 as position labels. The dense weights occupy `theta[0:8]` and its biases occupy `theta[8:12]`. The residual block uses slices `12:28`, `28:32`, `32:48` and `48:52`. The classifier uses `theta[52:62]`, with its two biases in the last two positions.

`pack` checks shapes, flattens each array row by row and concatenates the results. `unpack` uses the stored shapes to take and reshape successive slices. The returned arrays share memory with the vector, so editing a view also changes the vector. We verified that unpacking and repacking the initialized parameters gives exactly the original 62 values. Backpropagation computes derivatives in reverse order, but packing them in the original order keeps every derivative aligned with its parameter.

### How do `_activations` and `forward` differ?

For eight points in the 62-parameter example, `_activations` returns the input (2 × 8), dense output (4 × 8) and residual output (4 × 8) in a list. Backpropagation uses these intermediate values. `forward` unpacks the parameters, takes the last activation, appends the bias row and converts the classifier's log probabilities into a 2 × 8 probability matrix.

### What do the remaining network methods do?

`predict` chooses the most probable class per column. `_check_targets` verifies label shape, nonnegativity and column sums. `accuracy` returns the fraction of correct predictions. `loss_and_gradient` saves activations, computes mean cross-entropy and classifier derivatives, then excludes the constant bias row from the gradient passed to the hidden layers. In reverse order, each layer passes `result[0]` to its predecessor and stores its parameter derivatives from `result[1:]`. The optimizer receives one loss and a gradient vector ordered like the parameters.
