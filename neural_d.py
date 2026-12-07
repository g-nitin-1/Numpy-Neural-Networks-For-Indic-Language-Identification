#!/usr/bin/env python3
"""Part (d): drive the supplied network to the lowest training cross-entropy.

    neural_d.py input_path output_path param.txt

Only lines 3, 6 and 7 of param.txt are read; every other line is a placeholder.
The run stops and writes its own files inside the five minute budget.
"""

import ast
import os
import sys
import time

START = time.time()

import numpy as np

# Wall-clock plan, in seconds from process start. The deadline is tested inside
# the mini-batch loop, not once per epoch, so the run cannot overshoot by a whole
# epoch; SAVE_RESERVE keeps back enough time to write the files afterwards.
TRAIN_DEADLINE = 282.0
SAVE_RESERVE = 4.0
SAVE_EVERY = 25.0

BATCH = 8192
# The statement fixes the two permitted schedules for parts (a) to (d): a fixed
# rate, or eta0 / sqrt(epoch). Measured against each other on this network, the
# fixed rate wins by a wide margin (CE 0.096 against 0.396 at a matched budget),
# because eta0 / sqrt(epoch) collapses the rate roughly fortyfold inside the
# first hundred of several thousand epochs. Line 4 of my_params.txt records 0.
LEARNING_RATE = 0.002
BETA_1, BETA_2, EPSILON = 0.9, 0.999, 1e-8
SEED = 0


def read_network(path):
    """Architecture, hidden activation and loss: lines 3, 6 and 7, by position."""
    with open(path, encoding="utf-8") as source:
        lines = [line.strip() for line in source.read().splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    architecture = [int(width) for width in ast.literal_eval(lines[2])]
    return architecture, int(float(lines[5])), int(float(lines[6]))


def initialize_weights(architecture):
    """Xavier initialisation exactly as specified for parts (a) to (d)."""
    np.random.seed(SEED)
    weights = []
    for fan_in, fan_out in zip(architecture[:-1], architecture[1:]):
        weights.append(np.float32(
            np.random.normal(0, 1, (fan_in + 1, fan_out))
            * np.sqrt(2 / (fan_in + 1 + fan_out))
        ))
    return weights


def activate(z, kind):
    if kind == 1:
        return np.tanh(z)
    if kind == 2:
        return np.maximum(z, 0.0)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def activation_backward(delta, output, kind):
    if kind == 1:
        delta *= (1.0 - output * output)
    elif kind == 2:
        delta *= (output > 0.0)
    else:
        delta *= output * (1.0 - output)


class Workspace(object):
    """Preallocated buffers for the whole run.

    Every array the inner loop needs is allocated once here and written through
    with `out=`, so the training loop performs no per-batch allocation. At this
    feature width the two large matmuls are about half of a step's cost and the
    rest is elementwise work on small arrays. Benchmarked against an equivalent
    allocating implementation the difference was not measurable on this machine:
    run-to-run throughput varied by 39-60% of the median, which swamps it.
    """

    def __init__(self, weights, architecture, batch):
        widths = architecture[1:]
        self.outputs = [np.empty((batch, w), dtype=np.float32) for w in widths]
        self.deltas = [np.empty((batch, w), dtype=np.float32) for w in widths]
        self.scratch = [np.empty((batch, w), dtype=np.float32) for w in widths]
        self.gradients = [np.empty_like(w) for w in weights]
        self.adam = [np.empty_like(w) for w in weights]
        self.velocity = [np.zeros_like(w) for w in weights]
        self.square = [np.zeros_like(w) for w in weights]
        self.column = np.empty((batch, 1), dtype=np.float32)
        self.rows = np.arange(batch)


def step_gradients(weights, batch_x, batch_y, kind, space):
    """Softmax cross-entropy gradient, written into the preallocated buffers."""
    count = len(batch_x)
    last = len(weights) - 1
    source = batch_x
    for layer, weight in enumerate(weights):
        output = space.outputs[layer][:count]
        np.dot(source, weight[1:], out=output)
        output += weight[0]
        if layer < last:
            if kind == 1:
                np.tanh(output, out=output)
            elif kind == 2:
                np.maximum(output, 0.0, out=output)
            else:
                np.negative(output, out=output)
                np.exp(output, out=output)
                output += 1.0
                np.reciprocal(output, out=output)
        source = output

    delta = space.outputs[last][:count]
    column = space.column[:count]
    np.max(delta, axis=1, keepdims=True, out=column)
    delta -= column
    np.exp(delta, out=delta)
    np.sum(delta, axis=1, keepdims=True, out=column)
    delta /= column
    delta[space.rows[:count], batch_y] -= 1.0
    delta /= count

    gradient_ledger = space.gradients
    for layer in range(last, -1, -1):
        source = batch_x if layer == 0 else space.outputs[layer - 1][:count]
        np.sum(delta, axis=0, out=gradient_ledger[layer][0])
        np.dot(source.T, delta, out=gradient_ledger[layer][1:])
        if layer:
            previous = space.deltas[layer - 1][:count]
            np.dot(delta, weights[layer][1:].T, out=previous)
            derivative = space.scratch[layer - 1][:count]
            if kind == 1:
                np.multiply(source, source, out=derivative)
                np.subtract(1.0, derivative, out=derivative)
            elif kind == 2:
                # `source` is the relu output, so it is already non-negative and
                # its sign is exactly the derivative.
                np.sign(source, out=derivative)
            else:
                np.subtract(1.0, source, out=derivative)
                derivative *= source
            previous *= derivative
            delta = previous
    return gradient_ledger


def adam_step(weights, space, eta, step):
    """In-place Adam, exactly the part (c) form, with no temporaries."""
    first = 1.0 - BETA_1 ** step
    second = 1.0 - BETA_2 ** step
    for weight, velocity, square, gradient, scratch in zip(
            weights, space.velocity, space.square, space.gradients, space.adam):
        velocity *= BETA_1
        np.multiply(gradient, 1.0 - BETA_1, out=scratch)
        velocity += scratch
        square *= BETA_2
        np.multiply(gradient, gradient, out=scratch)
        scratch *= (1.0 - BETA_2)
        square += scratch
        np.divide(square, second, out=scratch)
        np.sqrt(scratch, out=scratch)
        scratch += EPSILON
        np.divide(velocity, scratch, out=scratch)
        scratch *= (eta / first)
        weight -= scratch


def save_outputs(weights, output_path, architecture, activation, loss, epochs):
    """Atomic writes, so a kill at the deadline can never leave a partial file."""
    for layer, weight in enumerate(weights, start=1):
        final = os.path.join(output_path, "w_" + str(layer) + ".npy")
        staging = final + ".writing"
        with open(staging, "wb") as handle:
            np.save(handle, weight)
        os.replace(staging, final)
    rows = [epochs, BATCH, "[" + ",".join(str(w) for w in architecture) + "]",
            0, LEARNING_RATE, activation, loss, SEED, 3, BETA_1, BETA_2, EPSILON]
    final = os.path.join(output_path, "my_params.txt")
    staging = final + ".writing"
    with open(staging, "w", encoding="utf-8") as handle:
        handle.write("\n".join(str(row) for row in rows) + "\n")
    os.replace(staging, final)


def main():
    input_path, output_path, parameter_path = sys.argv[1:4]
    architecture, activation, loss = read_network(parameter_path)
    with np.load(os.path.join(input_path, "train.npz")) as data:
        x = np.ascontiguousarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int64)

    weights = initialize_weights(architecture)
    space = Workspace(weights, architecture, BATCH)
    deadline = TRAIN_DEADLINE - SAVE_RESERVE
    step, epochs = 0, 0
    last_save = time.time()
    stopping = False

    while not stopping:
        finished = False
        for begin in range(0, len(x), BATCH):
            step_gradients(weights, x[begin:begin + BATCH], y[begin:begin + BATCH],
                           activation, space)
            step += 1
            adam_step(weights, space, LEARNING_RATE, step)
            # The epoch is finished once its last mini-batch has been applied,
            # whether or not the deadline then stops the run.
            finished = begin + BATCH >= len(x)
            if time.time() - START >= deadline:
                stopping = True
                break
        if finished:
            epochs += 1
        now = time.time()
        if not stopping and now - last_save > SAVE_EVERY:
            save_outputs(weights, output_path, architecture, activation, loss, epochs)
            last_save = now
    save_outputs(weights, output_path, architecture, activation, loss, epochs)


if __name__ == "__main__":
    main()
