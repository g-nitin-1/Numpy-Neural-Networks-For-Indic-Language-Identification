#!/usr/bin/env python3
"""Part (e): train the most accurate network we can inside ten minutes.

    neural_e.py input_path output_path

Reads only train.npz. Writes w_1.npy, w_2.npy, ... and my_params.txt, whose
lines 3 and 6 let the graders rebuild the forward pass.
"""

import os
import sys
import time

START = time.time()

import numpy as np

# Wall-clock plan in seconds from process start. The schedule is driven by
# elapsed time, not by an epoch estimate, so the cosine always anneals to zero
# exactly at the deadline however fast the machine is.
TRAIN_DEADLINE = 555.0
SAVE_RESERVE = 5.0
SAVE_EVERY = 30.0

HIDDEN = 1024
ACTIVATION = 2          # relu, recorded on line 6 of my_params.txt
BATCH = 512
LEARNING_RATE = 1e-3
BETA_1, BETA_2, EPSILON = 0.9, 0.999, 1e-8
WARMUP = 0.03
DROPOUT = 0.7           # inverted, so inference uses the trained weights unchanged
MIXUP = 1.0             # Beta(1,1) interpolation of inputs and targets
SEED = 0


def initialize_weights(architecture, rng):
    """He scaling suits relu; part (e) is free to choose its own initialisation."""
    weights = []
    for fan_in, fan_out in zip(architecture[:-1], architecture[1:]):
        weight = np.empty((fan_in + 1, fan_out), dtype=np.float32)
        weight[0] = 0.0
        weight[1:] = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
        weights.append(weight)
    return weights


def forward_train(weights, batch_x, rng):
    """Forward pass with inverted dropout; returns activations and the masks."""
    outputs = [batch_x]
    masks = []
    for weight in weights[:-1]:
        hidden = outputs[-1] @ weight[1:] + weight[0]
        np.maximum(hidden, 0.0, out=hidden)
        mask = (rng.random_sample(hidden.shape) >= DROPOUT).astype(np.float32)
        mask /= (1.0 - DROPOUT)
        hidden *= mask
        masks.append(mask)
        outputs.append(hidden)
    logits = outputs[-1] @ weights[-1][1:] + weights[-1][0]
    return outputs, masks, logits


def gradients(weights, batch_x, batch_y, rng, classes):
    """Softmax cross-entropy against a mixup-interpolated one-hot target."""
    count = len(batch_x)
    target = np.zeros((count, classes), dtype=np.float32)
    target[np.arange(count), batch_y] = 1.0
    if MIXUP:
        weight_a = rng.beta(MIXUP, MIXUP)
        order = rng.permutation(count)
        batch_x = weight_a * batch_x + (1.0 - weight_a) * batch_x[order]
        target = weight_a * target + (1.0 - weight_a) * target[order]

    outputs, masks, logits = forward_train(weights, batch_x, rng)
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    delta = logits - target
    delta /= count

    gradient_ledger = [None] * len(weights)
    for layer in range(len(weights) - 1, -1, -1):
        gradient = np.empty_like(weights[layer])
        gradient[0] = delta.sum(axis=0)
        gradient[1:] = outputs[layer].T @ delta
        gradient_ledger[layer] = gradient
        if layer:
            delta = delta @ weights[layer][1:].T
            delta *= masks[layer - 1]
            delta *= (outputs[layer] > 0.0)
    return gradient_ledger


def save_outputs(weights, output_path, architecture, epochs):
    """Atomic writes, so a kill at the deadline never leaves a partial file."""
    for layer, weight in enumerate(weights, start=1):
        final = os.path.join(output_path, "w_" + str(layer) + ".npy")
        staging = final + ".writing"
        with open(staging, "wb") as handle:
            np.save(handle, weight)
        os.replace(staging, final)
    rows = [epochs, BATCH, "[" + ",".join(str(w) for w in architecture) + "]",
            1, LEARNING_RATE, ACTIVATION, 1, SEED, 3, BETA_1, BETA_2, EPSILON]
    final = os.path.join(output_path, "my_params.txt")
    staging = final + ".writing"
    with open(staging, "w", encoding="utf-8") as handle:
        handle.write("\n".join(str(row) for row in rows) + "\n")
    os.replace(staging, final)


def main():
    input_path, output_path = sys.argv[1:3]
    with np.load(os.path.join(input_path, "train.npz")) as data:
        x = np.ascontiguousarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int64)
    classes = int(y.max()) + 1
    architecture = [x.shape[1], HIDDEN, classes]

    rng = np.random.RandomState(SEED)
    weights = initialize_weights(architecture, rng)
    velocity = [np.zeros_like(weight) for weight in weights]
    square = [np.zeros_like(weight) for weight in weights]
    order = np.arange(len(x))
    deadline = TRAIN_DEADLINE - SAVE_RESERVE
    step, epochs = 0, 0
    train_start = time.time()
    last_save = train_start
    span = deadline - (train_start - START)
    stopping = False

    while not stopping:
        finished = False
        progress = min(1.0, (time.time() - train_start) / span)
        if progress < WARMUP:
            eta = LEARNING_RATE * (progress / WARMUP)
        else:
            tail = (progress - WARMUP) / (1.0 - WARMUP)
            eta = LEARNING_RATE * 0.5 * (1.0 + np.cos(np.pi * min(1.0, tail)))
        rng.shuffle(order)
        shuffled_x, shuffled_y = x[order], y[order]
        for begin in range(0, len(x), BATCH):
            batch_gradients = gradients(weights, shuffled_x[begin:begin + BATCH],
                                        shuffled_y[begin:begin + BATCH], rng, classes)
            step += 1
            first = 1.0 - BETA_1 ** step
            second = 1.0 - BETA_2 ** step
            for weight, velocity_l, square_l, gradient in zip(
                    weights, velocity, square, batch_gradients):
                velocity_l *= BETA_1
                velocity_l += (1.0 - BETA_1) * gradient
                square_l *= BETA_2
                square_l += (1.0 - BETA_2) * gradient * gradient
                weight -= (eta * (velocity_l / first)
                           / (np.sqrt(square_l / second) + EPSILON))
            # Tested every mini-batch, so the run cannot overrun by a whole epoch.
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
            save_outputs(weights, output_path, architecture, epochs)
            last_save = now
    save_outputs(weights, output_path, architecture, epochs)


if __name__ == "__main__":
    main()
