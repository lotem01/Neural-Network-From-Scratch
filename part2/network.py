"""Column-oriented tanh classifiers trained with shared.optimizer.minimize."""

import numpy as np

from part2.layers import dense_backward, dense_forward, residual_backward, residual_forward
from shared import softmax


class Network:
    """Dense layers followed by optional residual blocks and a softmax classifier.

    Each entry in dense_widths sets a layer's output size. Each entry in
    residual_widths sets a block's internal size, preserving its input size.
    Empty width sequences give Part 1 softmax regression.
    """

    def __init__(self, input_dim, dense_widths, num_classes, *, residual_widths=()):
        dense_widths = tuple(dense_widths)
        residual_widths = tuple(residual_widths)
        dimensions = (input_dim, *dense_widths, *residual_widths, num_classes)
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0
               for n in dimensions):
            raise ValueError("network dimensions must be positive integers")
        if num_classes < 2:
            raise ValueError("classification requires at least two classes")
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dense_count = len(dense_widths)

        # The layout determines the order of both parameters and derivatives.
        shapes = []
        width = input_dim
        for units in dense_widths:
            shapes.append(((units, width), (units, 1)))
            width = units
        for inner in residual_widths:
            shapes.append(((inner, width), (inner, 1), (width, inner), (width, 1)))
        self.layer_shapes = tuple(shapes)
        self.classifier_shape = (width + 1, num_classes)  # Last row holds biases.
        self.parameter_count = sum(r * c for layer in shapes for r, c in layer)
        self.parameter_count += (width + 1) * num_classes

    def initialize(self, seed=42):
        """Use the same normal weight distribution as the layer checks, with zero biases."""
        rng = np.random.default_rng(seed)
        weight_std = 0.5
        layers = []
        for shapes in self.layer_shapes:
            params = []
            for weight_shape, bias_shape in zip(shapes[::2], shapes[1::2]):
                params.append(rng.normal(scale=weight_std, size=weight_shape))
                params.append(np.zeros(bias_shape))
            layers.append(params)
        classifier = np.zeros(self.classifier_shape)
        classifier[:-1] = rng.normal(scale=weight_std, size=classifier[:-1].shape)
        return self.pack(layers, classifier)

    def pack(self, layers, classifier):
        """Flatten (W, b) or (W1, b1, W2, b2) groups, then the classifier."""
        arrays = []
        for params, shapes in zip(layers, self.layer_shapes, strict=True):
            for param, shape in zip(params, shapes, strict=True):
                if param.shape != shape:
                    raise ValueError(f"expected hidden parameter shape {shape}")
                arrays.append(param.ravel())
        if classifier.shape != self.classifier_shape:
            raise ValueError(f"expected classifier shape {self.classifier_shape}")
        return np.concatenate([*arrays, classifier.ravel()])

    def unpack(self, theta):
        """Recover layer arrays and the classifier as views into the flat vector."""
        if theta.shape != (self.parameter_count,):
            raise ValueError(f"expected a vector of length {self.parameter_count}")
        layers = []
        start = 0
        for shapes in self.layer_shapes:
            params = []
            for rows, cols in shapes:
                end = start + rows * cols
                params.append(theta[start:end].reshape(rows, cols))
                start = end
            layers.append(tuple(params))
        return layers, theta[start:].reshape(self.classifier_shape)

    def _activations(self, layers, features):
        if features.ndim != 2 or features.shape[0] != self.input_dim or features.shape[1] == 0:
            raise ValueError("expected a nonempty (input_dim, samples) feature matrix")
        activations = [features]
        for i, params in enumerate(layers):
            forwardFunc = dense_forward if i < self.dense_count else residual_forward
            activations.append(forwardFunc(activations[-1], *params))
        return activations

    def forward(self, theta, features):
        """Return probabilities with shape (classes, samples)."""
        layers, classifier = self.unpack(theta)
        hidden = self._activations(layers, features)[-1]
        return np.exp(softmax.log_probabilities(classifier, softmax.add_bias(hidden)))

    def predict(self, theta, features):
        return self.forward(theta, features).argmax(axis=0)

    def _check_targets(self, targets, samples):
        if targets.shape != (self.num_classes, samples):
            raise ValueError("targets must have shape (classes, samples)")
        if np.any(targets < 0) or not np.allclose(targets.sum(axis=0), 1.0):
            raise ValueError("each target column must be a probability distribution")

    def accuracy(self, theta, features, targets):
        predictions = self.predict(theta, features)
        self._check_targets(targets, predictions.size)
        return np.mean(predictions == targets.argmax(axis=0))

    def loss_and_gradient(self, theta, features, targets):
        """Return the scalar mean loss and its gradient in optimizer order."""
        layers, classifier = self.unpack(theta)
        activations = self._activations(layers, features)
        self._check_targets(targets, features.shape[1])
        loss, d_classifier, d_features = softmax.loss_and_gradient(
            classifier, softmax.add_bias(activations[-1]), targets, return_input_gradient=True
        )
        # The final row of ones is constant. Only hidden features propagate back.
        output_gradient = d_features[:-1]
        gradients = [None] * len(layers)
        for i in reversed(range(len(layers))):
            if i < self.dense_count:
                weights, _ = layers[i]
                result = dense_backward(activations[i], weights, activations[i + 1], output_gradient)
            else:
                result = residual_backward(activations[i], *layers[i], output_gradient)
            output_gradient = result[0]
            gradients[i] = result[1:]
        return loss, self.pack(gradients, d_classifier)
