import random
import numpy as np
from modules.modules import Neuron, RNNCell
from .autograd import Node
from utils import matmul

# random.seed(42)

class LinearLayer:

    def __init__(self, 
                 in_features: int, 
                 out_features: int, 
                 neuron_cls = Neuron,
                 w_init: float | None = None,
                 label: str | None = None):
        self.in_features = in_features
        self.out_features = out_features
        self.label = label
        self.neurons = [
            neuron_cls(
                n=self.in_features,
                fan_out=out_features,
                w_init=w_init,
                label=None if not label else label + f' | neuron: {i+1}'
            ) for i in range(self.out_features)]

    def __repr__(self) -> str:
        return f"{type(self).__name__} (in: {self.in_features}, out: {self.out_features})"

    def __call__(self, x: list | np.ndarray):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [param for neuron in self.neurons for param in neuron.parameters()]

class LinearLayerVectorized(LinearLayer):

    def __init__(
            self, 
            in_features: int, 
            out_features: int,
            label: str | None = None):
        self.weights = np.array([
            [Node(random.uniform(-1, 1))
            for _ in range(out_features)]
            for _ in range(in_features)
        ])
        self.biases = np.array([
            Node(random.uniform(-1, 1))
            for _ in range(out_features)
        ])

    def __call__(self, x):
        # Convert input to a 2D matrix if necessary
        if not isinstance(x[0], list): x = [x]
        z = matmul(x, self.weights)

        # Add biases
        return np.array([
            [
                z[sample][neuron] + self.biases[neuron]
                for neuron in range(self.out_features)
            ]
            for sample in range(len(z))
        ])

    def parameters(self):
        return (
            [w for row in self.weights for w in row]
            + self.biases
        )

class RNNLinearLayer(LinearLayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        neuron_cls=RNNCell,
        w_init: float | None = None,
        label: str | None = None
    ):
        super().__init__(
            in_features,
            out_features,
            neuron_cls,
            w_init,
            label
        )

    def reset_state(self):
        for neuron in self.neurons: neuron.reset_state()