from typing import Any
import numpy as np
from modules.layers import LinearLayer, LinearLayerVectorized, RNNLinearLayer
from modules.autograd import Node


#TODO: remove hardocding of init weights of layers
class Network:

    def __init__(
            self, 
            layers: list, 
            layer_cls = LinearLayer,
            w_init: float | None = None,
            labels: bool = False) -> None:
        self.layers = [layer_cls(
            in_features=layers[i],
            out_features=layers[i+1],
            w_init=w_init,
            label=f'{layer_cls.__name__} {i+1}' if labels else None
            ) for i in range(len(layers) - 1)]

    def __repr__(self) -> str:
            return f"Net (Layers ({[layer for layer in self.layers]}))"

    def __call__(
            self, x: list | np.ndarray, 
            final_activation: bool = True,
            act_fn: str = 'relu'):
        def apply_activation(activation) -> list:
            if act_fn == 'relu':
                act = [node.relu() for node in activation]
            elif act_fn == 'tanh':
                act = [node.tanh() for node in activation]
            elif act_fn == 'sigmoid':
                act = [node.sigmoid() for node in activation]
            
            return act

        for i, layer in enumerate(self.layers):
            x = layer(x)
            # ReLU on hidden layers
            if i != len(self.layers) - 1:
                x = apply_activation(activation=x)
            elif final_activation:
                x = apply_activation(activation=x)
                
        return x[0] if len(x) == 1 else x # if only one feature

    def parameters(self)-> list[Any | Node]:
        return [param for layer in self.layers for param in layer.parameters()]

    def zero_grad(self) -> None:
        for param in self.parameters(): param.grad = 0

class RNNNetwork(Network):

    def __init__(
            self, 
            layers: list, 
            w_init: float | None = None, 
            labels: bool = False):
        super().__init__(
            layers=layers,
            layer_cls=RNNLinearLayer,
            w_init=w_init,
            labels=labels
        )

    def reset_recurrent_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

class NetworkVectorized:

    def __init__(
            self, 
            layers: list, 
            layer_cls = LinearLayerVectorized, 
            labels: bool = False):
        self.layers = [layer_cls(
            in_features=layers[i], 
            out_features=layers[i+1],
            label=f'{layer_cls.__name__} {i+1}' if labels else None
            ) for i in range(len(layers) - 1)]

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # ReLU on hidden layers
            if i != len(self.layers) - 1:
                x = [
                    [node.relu() for node in row]
                    for row in x
                ]
        return x[0] if len(x) == 1 else x # if only one feature

    def __repr__(self) -> str:
        return f"Net (Layers ({[layer for layer in self.layers]}))"

    def parameters(self):
        return [
            param
            for layer in self.layers
            for param in layer.parameters()
        ]

    def zero_grad(self):
        for param in self.parameters():
            param.grad = 0