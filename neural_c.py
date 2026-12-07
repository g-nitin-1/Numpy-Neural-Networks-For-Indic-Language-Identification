#!/usr/bin/env python3
"""Train a dense network: neural_c.py input_path output_path parameter_file."""

import ast
import os
import sys

# Small mini-batches benefit from avoiding BLAS thread startup overhead.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np


def read_parameters(path):
    """Read the eight positional settings, plus the four that select an optimizer."""
    with open(path, encoding="utf-8") as source:
        lines = source.read().strip().splitlines()
    if len(lines) not in (8, 12):
        raise ValueError("Expected an eight-line or twelve-line parameter file")
    architecture = ast.literal_eval(lines[2].strip())
    if (not isinstance(architecture, list) or len(architecture) < 2
            or any(type(width) is not int or width < 1 for width in architecture)):
        raise ValueError("Architecture must contain positive integer layer widths")
    parameters = {
        "epochs": int(lines[0]), "batch_size": int(lines[1]),
        "architecture": architecture, "schedule": int(lines[3]),
        "learning_rate": float(lines[4]), "activation": int(lines[5]),
        "loss": int(lines[6]), "seed": int(lines[7]),
        # An eight-line file is the plain update of parts (a) and (b).
        "optimizer": int(lines[8]) if len(lines) == 12 else 0,
        "beta_1": float(lines[9]) if len(lines) == 12 else 0.9,
        "beta_2": float(lines[10]) if len(lines) == 12 else 0.999,
        "epsilon": float(lines[11]) if len(lines) == 12 else 1e-8,
    }
    if parameters["epochs"] < 0 or parameters["batch_size"] < 1:
        raise ValueError("Invalid epoch count or batch size")
    if (parameters["schedule"] not in (0, 1)
            or parameters["activation"] not in (0, 1, 2)
            or parameters["loss"] not in (0, 1, 2)
            or parameters["optimizer"] not in (0, 1, 2, 3)):
        raise ValueError("Unknown schedule, activation, loss, or optimizer")
    if not np.isfinite(parameters["learning_rate"]) or parameters["learning_rate"] < 0:
        raise ValueError("Learning rate must be finite and nonnegative")
    if parameters["loss"] == 0 and architecture[-1] != 1:
        raise ValueError("Binary logistic loss requires one output unit")
    return parameters


def initialize_weights(architecture, seed):
    """Xavier initialization, including the bias in the first row."""
    np.random.seed(seed)
    weights = []
    for fan_in, fan_out in zip(architecture[:-1], architecture[1:]):
        weights.append(np.float32(
            np.random.normal(0, 1, (fan_in + 1, fan_out))
            * np.sqrt(2 / (fan_in + 1 + fan_out))
        ))
    return weights


def activate(z, kind):
    if kind == 0:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    if kind == 1:
        return np.tanh(z)
    return np.maximum(0.0, z)


def activation_derivative(output, kind):
    if kind == 0:
        return output * (1.0 - output)
    if kind == 1:
        return 1.0 - output * output
    return (output > 0.0).astype(np.float64)


def forward(weights, x, activation, loss):
    """Return activations, bias-augmented layer inputs, and final logits."""
    outputs = [np.asarray(x, dtype=np.float64)]
    inputs = []
    for layer, weight in enumerate(weights):
        augmented = np.empty((len(x), outputs[-1].shape[1] + 1), dtype=np.float64)
        augmented[:, 0] = 1.0
        augmented[:, 1:] = outputs[-1]
        inputs.append(augmented)
        logits = augmented @ weight
        if layer < len(weights) - 1:
            output = activate(logits, activation)
        elif loss == 0:
            output = activate(logits, 0)
        elif loss == 1:
            exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
            output = exponentials / exponentials.sum(axis=1, keepdims=True)
        else:
            output = activate(logits, activation)
        outputs.append(output)
    return outputs, inputs, logits


def targets(y, output_width):
    if output_width == 1:
        return np.asarray(y, dtype=np.float64).reshape(-1, 1)
    target = np.zeros((len(y), output_width), dtype=np.float64)
    target[np.arange(len(y)), y] = 1.0
    return target


def gradients(weights, x, y, activation, loss):
    """Differentiate the batch-mean loss without modifying any weights."""
    outputs, inputs, _ = forward(weights, x, activation, loss)
    delta = outputs[-1] - targets(y, weights[-1].shape[1])
    if loss == 2:
        delta *= activation_derivative(outputs[-1], activation)
    gradient_ledger = [None] * len(weights)
    for layer in range(len(weights) - 1, -1, -1):
        gradient_ledger[layer] = (inputs[layer].T @ delta) / len(x)
        if layer:
            delta = (delta @ weights[layer][1:, :].T)
            delta *= activation_derivative(outputs[layer], activation)
    return gradient_ledger


def evaluate(weights, x, y, activation, loss, batch_size=1024):
    """Compute loss and accuracy for development/reporting, without printing."""
    total_loss, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        batch_x, batch_y = x[start:start + batch_size], y[start:start + batch_size]
        outputs, _, logits = forward(weights, batch_x, activation, loss)
        output = outputs[-1]
        target = targets(batch_y, output.shape[1])
        if loss == 0:
            total_loss += np.sum(np.logaddexp(0.0, logits) - target * logits)
        elif loss == 1:
            shifted = logits - logits.max(axis=1, keepdims=True)
            total_loss += np.sum(np.log(np.exp(shifted).sum(axis=1))
                                 - shifted[np.arange(len(batch_y)), batch_y])
        else:
            total_loss += 0.5 * np.sum((output - target) ** 2)
        prediction = ((output[:, 0] >= 0.5).astype(np.int64) if output.shape[1] == 1
                      else output.argmax(axis=1))
        correct += np.count_nonzero(prediction == batch_y)
    return float(total_loss / len(x)), float(correct / len(x))


def apply_update(weights, batch_gradients, velocity, square, parameters, eta, iteration):
    """One weight update under the optimizer named on line 9.

    `velocity` holds momentum's V and Adam's M; `square` holds RMSprop's and
    Adam's S. Both are per weight matrix, float64, and never reset between
    epochs. `iteration` is Adam's t, which is 1 on the very first mini-batch.
    """
    optimizer = parameters["optimizer"]
    beta_1, beta_2 = parameters["beta_1"], parameters["beta_2"]
    epsilon = parameters["epsilon"]
    for layer, (weight, gradient) in enumerate(zip(weights, batch_gradients)):
        if optimizer == 0:
            weight -= eta * gradient
        elif optimizer == 1:
            velocity[layer] *= beta_1
            velocity[layer] += eta * gradient
            weight -= velocity[layer]
        elif optimizer == 2:
            square[layer] *= beta_1
            square[layer] += (1.0 - beta_1) * gradient * gradient
            # The statement puts epsilon inside RMSprop's square root.
            weight -= eta * gradient / np.sqrt(square[layer] + epsilon)
        else:
            velocity[layer] *= beta_1
            velocity[layer] += (1.0 - beta_1) * gradient
            square[layer] *= beta_2
            square[layer] += (1.0 - beta_2) * gradient * gradient
            corrected_velocity = velocity[layer] / (1.0 - beta_1 ** iteration)
            corrected_square = square[layer] / (1.0 - beta_2 ** iteration)
            # The statement puts epsilon outside Adam's square root.
            weight -= eta * corrected_velocity / (np.sqrt(corrected_square) + epsilon)


def train(x, y, parameters, checkpoint=None):
    """Train in fixed row order; an optional callback supports local diagnostics.

    The callback receives (event, epoch, iteration, weights). It is never enabled
    by the submitted command-line entry point.
    """
    weights = initialize_weights(parameters["architecture"], parameters["seed"])
    velocity = [np.zeros(weight.shape, dtype=np.float64) for weight in weights]
    square = [np.zeros(weight.shape, dtype=np.float64) for weight in weights]
    if checkpoint is not None:
        checkpoint("init", 0, 0, weights)
    iteration = 0
    batch_size = parameters["batch_size"]
    for epoch in range(1, parameters["epochs"] + 1):
        eta = parameters["learning_rate"]
        if parameters["schedule"] == 1:
            eta /= np.sqrt(epoch)
        for start in range(0, len(x), batch_size):
            batch_gradients = gradients(
                weights, x[start:start + batch_size], y[start:start + batch_size],
                parameters["activation"], parameters["loss"],
            )
            iteration += 1
            apply_update(weights, batch_gradients, velocity, square,
                         parameters, eta, iteration)
            if checkpoint is not None:
                checkpoint("iteration", epoch, iteration, weights)
        if checkpoint is not None:
            checkpoint("epoch", epoch, iteration, weights)
    return weights


def save_weights(weights, output_path):
    for layer, weight in enumerate(weights, start=1):
        np.save(os.path.join(output_path, "w_" + str(layer) + ".npy"), weight)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(2)
    input_path, output_path, parameter_path = sys.argv[1:]
    parameters = read_parameters(parameter_path)
    with np.load(os.path.join(input_path, "train.npz")) as data:
        x = data["x"].astype(np.float64)
        y = data["y"].astype(np.int64)
    if (x.ndim != 2 or x.shape[1] != parameters["architecture"][0]
            or y.shape != (len(x),) or len(x) == 0):
        raise ValueError("Training data does not match the specified architecture")
    weights = train(x, y, parameters)
    save_weights(weights, output_path)


if __name__ == "__main__":
    main()
