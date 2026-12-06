from typing import LiteralString, Any
import math

#TODO: Add type checking for all inputs to all methods
class Node:

    def __init__(
            self,
            data,
            parents: tuple = (), 
            ops: str = '',
            label: str | None = None):
        self.data = data
        self._backward = lambda: None
        self.parents = parents
        self.ops = ops
        self.grad = 0
        self.label = label # debugging

    def __repr__(self) -> LiteralString:
        return f"Node({self.data}, ops={self.ops}, grad={self.grad})"

    def __add__(self, other) -> "Node":
        other = other if isinstance(other, Node) else Node(data=other)
        out = Node(self.data + other.data, parents=(self, other), ops='+')

        def backward() -> None:
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
            
        out._backward = backward

        return out

    def __sub__(self, subtrahend) -> "Node":
        subtrahend = subtrahend if isinstance(subtrahend, Node) else Node(data=subtrahend)
        out = Node(self.data - subtrahend.data, parents=(self, subtrahend), ops='-')

        def backward() -> None:
            self.grad += out.grad
            subtrahend.grad -= out.grad

        out._backward = backward

        return out
    
    def __mul__(self, other) -> "Node":
        other = other if isinstance(other, Node) else Node(data=other)
        out = Node(self.data * other.data, parents=(self, other), ops='*')

        def backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        
        return out

    def __truediv__(self, denominator) -> "Node":
        denominator = denominator if isinstance(denominator, Node) else Node(data=denominator)
        out = Node(self.data / denominator.data, parents=(self, denominator), ops='/')

        # Bottom * derivative of top − Top * derivative of bottom, all divided by bottom squared.
        def backward() -> None:
            self.grad += (1/denominator.data) * out.grad
            denominator.grad += (-self.data/denominator.data**2) * out.grad

        out._backward = backward
        
        return out

    def __neg__(self) -> "Node":
        return self * -1

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "only supporting int/float powers for now"
        out = Node(self.data**exponent, (self,), f'**{exponent}')
        def backward() -> None:
            self.grad += (exponent * self.data**(exponent-1)) * out.grad

        out._backward = backward

        return out

    def exp(self):
        out = Node(math.exp(self.data), parents=(self,), ops='exp')
        def backward() -> None:
            self.grad += out.data * out.grad

        out._backward = backward
        
        return out

    def log_e(self):
        out = Node(math.log(self.data, math.e), (self,), 'log_e')
        def backward() -> None:
            self.grad += (1 / self.data) * out.grad

        out._backward = backward

        return out

    # loss functions
    def mse(self, y) -> "Node":
        y = y if isinstance(y, Node) else Node(data=y)
        out = Node((y.data - self.data)**2, parents=(self, y), ops='mse')

        def backward() -> None:
            self.grad += (-2*(y.data-self.data)) * out.grad
            y.grad += (2*(y.data-self.data)) * out.grad

        out._backward = backward
        return out

    def backward(self) -> None:
        # meant to be called on the last node (ouptut of loss function)
        seen = set()
        topo = []

        def dfs(node) -> None:
            if node not in seen:
                seen.add(node)
                for parent in node.parents: dfs(parent)
                topo.append(node)
        dfs(self)
        self.grad = 1.0  # to kick off the backward propagation from last node
        for node in reversed(topo): node._backward()

    # activation functions
    def relu(self):
        out = Node(max(0, self.data), parents=(self,), ops='relu')

        def backward():
            self.grad += (1.0 if self.data > 0 else 0) * out.grad
            
        out._backward = backward
        return out

    def tanh(self):
        out = Node(
            (math.exp(self.data)-math.exp(-self.data))/ \
                (math.exp(self.data)+math.exp(-self.data)),
            parents=(self,), 
            ops='tanh'
        )

        def backward():
            self.grad += (1-out.data**2) * out.grad

        out._backward = backward
        return out

    def sigmoid(self):
        out = Node(
            1/(1+math.exp(-self.data)),
            parents=(self,), 
            ops='sigmoid'
        )

        def backward():
            self.grad += (out.data*(1-out.data)) * out.grad

        out._backward = backward
        return out

    #TODO: Continue adding rest of __r* dunder methods
    def __rmul__(self, other) -> "Node": return self * other

    def __radd__(self, other) -> "Node": return self + other

    def __rsub__(self, other) -> "Node": 
        other = other if isinstance(other, Node) else Node(data=other)
        return other - self

    def __gt__(self, other) -> bool:
        return self.data > (other.data if isinstance(other, Node) else other)
    
    def __lt__(self, other) -> bool:
        return self.data < (other.data if isinstance(other, Node) else other)