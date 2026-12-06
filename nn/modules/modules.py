import random, math
import numpy as np
from .autograd import Node

# random.seed(42)

class Neuron:

    def __init__(
            self, 
            n: int,
            fan_out: int,
            weights: list | None = None,
            bias: float | None = None,
            w_init: float | None = None,
            label: str | None = None) -> None:
        self.n_inputs = n  # fan in
        self.fan_out = fan_out
        self.label = label
        self.w_init = w_init if w_init is not None else 1.0
        self.weights = weights if weights else [
            Node(
                # data=random.uniform(-1, 1) * math.sqrt(6/(self.n_inputs+self.fan_out)), #* Xavier init
                data=random.uniform(-1, 1) * self.w_init,
                label=f"{label} | weight: {i+1}" if label else None
            ) for i in range(n)
        ]
        #TODO: Impliment static Xavier init for weights
        self.bias = bias if bias is not None else \
            Node(
                random.uniform(-1, 1), 
                label=label + f" | bias" if label else None
            )

    def _forward_linear(self, X):
        assert len(X) == self.n_inputs
        return sum(
            (xi*wi for xi, wi in zip(X, self.weights)),
            start=self.bias
        )

    def __call__(self, X):
        return self._forward_linear(X)

    def parameters(self)-> list | list[Node]:
        return self.weights + [self.bias]

class RNNCell(Neuron):

    def __init__(self, 
                 n,
                 fan_out: int,
                 weights = None, 
                 bias = None,
                 recurrent_state: float = 0.0,
                 recurrent_weight: float | None = None,
                 w_init: float | None = None,
                 label: str | None = None
                 ) -> None:
        super().__init__(n, fan_out, weights, bias, w_init, label)
        self.recurrent_state = Node(
            data=recurrent_state, 
            label=f"{label} | recurrent state" if label else None
        )
        self.recurrent_weight = Node(
            data=recurrent_weight) if recurrent_weight is not None \
                else Node(data=random.uniform(-1, 1), 
            label=f"{label} | recurrent weight" if label else None
        )
        self.label = label

    def __call__(self, X):
        activation = (
            self._forward_linear(X)
            + self.recurrent_state*self.recurrent_weight
        )
        self.recurrent_state = activation
        return activation

    def parameters(self):
        return super().parameters() + [self.recurrent_weight]

    def reset_state(self):
        self.recurrent_state = Node(
            data=0.0,
            label=f"{self.label} | recurrent state" if self.label else None
        )

class Embedding:

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        label: str | None = None
    ):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        self.weights = [
            [
                Node(
                    data=random.uniform(-1, 1),
                    label=(
                        f"{label} | token: {i} | dim: {j}"
                        if label else None
                    )
                )
                for j in range(embedding_dim)
            ]
            for i in range(vocab_size)
        ]

    def __call__(self, token_ids):
        if isinstance(token_ids, Node):
            token_ids = token_ids.data

        if isinstance(token_ids, (int, np.integer)):
            return self.weights[token_ids]

        return [self(token_id) for token_id in token_ids]

    def parameters(self) -> list[Node]:
        return [
            param
            for embedding in self.weights
            for param in embedding
        ]

    def zero_grad(self):
        for param in self.parameters():
            param.grad = 0