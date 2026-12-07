# NumPy Neural Networks for Indic Language Identification

This project classifies speech-derived features with fully connected neural networks built in NumPy. It implements initialization, forward propagation, backpropagation, and weight updates directly, then compares activations, losses, schedules, and optimizers on binary and ten-language tasks.

## Code and methods

| Script | What it does |
| --- | --- |
| [`neural_a.py`](neural_a.py) and [`neural_b.py`](neural_b.py) | The same configurable mini-batch trainer used for the activation and loss experiments. |
| [`neural_c.py`](neural_c.py) | Extends that trainer with momentum, RMSProp, and Adam. |
| [`neural_d.py`](neural_d.py) | Minimizes training cross-entropy with large-batch Adam within a fixed time budget. |
| [`neural_e.py`](neural_e.py) | Uses a 1,024-unit ReLU hidden layer, dropout, and mixup to improve classification on held-out speakers. |

## Run the project

Install NumPy with `python -m pip install numpy`. Each input directory needs a compatible `train.npz` with a two-dimensional feature matrix `x` and aligned class labels `y`. Use integer labels starting at zero. The first layer width must match the input feature count.

For Parts A and B, write a parameter file with these eight values, one per line and in order.

1. Number of epochs
2. Batch size
3. Layer widths as a Python list, such as `[156, 64, 10]`
4. Learning-rate schedule, with `0` for fixed or `1` for inverse square root of epoch
5. Initial learning rate
6. Hidden activation, with `0` for sigmoid, `1` for tanh, or `2` for ReLU
7. Loss, with `0` for binary logistic, `1` for multiclass cross-entropy, or `2` for mean squared error
8. Random seed

Part C accepts four extra lines for optimizer ID (`0` plain, `1` momentum, `2` RMSProp, `3` Adam), beta 1, beta 2, and epsilon. Part D reads the architecture, activation, and loss from positions three, six, and seven, and sets the other training options in code.

~~~bash
mkdir -p outputs/a outputs/b outputs/c outputs/d outputs/e
python neural_a.py data/baseline outputs/a params.txt
python neural_b.py data/baseline outputs/b params.txt
python neural_c.py data/baseline outputs/c optimizer_params.txt
python neural_d.py data/part_d outputs/d part_d_params.txt
python neural_e.py data/part_e outputs/e
~~~

All five scripts save one `w_<layer>.npy` matrix per layer, with bias in the first row. Parts D and E also write `my_params.txt` for evaluation.

## Results

Part D reached **0.0399 training cross-entropy** and **99.6% training accuracy**. Part E reached **54.8% on the public ten-language test set**. Earlier experiments using smaller feature vectors reached roughly **34%**. The [project report](report.pdf) explains the speaker-disjoint splits and why better training metrics did not always translate to better generalization.
