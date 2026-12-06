from collections.abc import Sequence

import numpy as np
from modules.autograd import Node

def matmul(A, B):
    rows_A = len(A)
    cols_A = len(A[0])

    rows_B = len(B)
    cols_B = len(B[0])

    assert cols_A == rows_B, "Incompatible matrix dimensions"

    return [
        [
            sum(
                (A[i][k] * B[k][j] for k in range(cols_A)),
                start=Node(0)
            )
            for j in range(cols_B)
        ]
        for i in range(rows_A)
    ]

def softmax(
        x: Sequence[Node] | np.ndarray, 
        stable: bool = True) -> list[Node]:
    if len(x) == 0:
        raise ValueError("Input cannot be empty")
    if not all(isinstance(node, Node) for node in x):
        raise TypeError("All elements must be Node instances")
    if stable:
        m = max(node.data for node in x)
        exps = [(j-m).exp() for j in x]
    else:
        exps = [j.exp() for j in x]
    sums = sum(exps)
    return [i/sums for i in exps]

def log_softmax(
    x: Sequence[Node] | np.ndarray,
    stable: bool = True) -> list[Node]:
    if len(x) == 0:
        raise ValueError("Input cannot be empty")
    if not all(isinstance(node, Node) for node in x):
        raise TypeError("All elements must be Node instances")

    if stable:
        m = max(node.data for node in x)
        overall_log_sum = sum([(j-m).exp() for j in x]).log_e()
        val = [node - m - overall_log_sum for node in x]
    else:
        overall_log_sum = sum([j.exp() for j in x]).log_e()
        val = [node - overall_log_sum for node in x]
    return val