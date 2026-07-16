from .tensor import NDArray, Tensor
from typing import Tuple
import numpy as np
class Function:
    def __call__(self, *inputs):                        # Takes inputs
        requires_grad = any(t.requires_grad for t in inputs)
        inputs_data =[t.data for t in inputs]           # Gets .data . 
        output_data = self.forward(*inputs_data)        # Calls forward. 
        #wrap around Tensor
        output_tensor = Tensor(output_data, requires_grad=requires_grad)
        if requires_grad:
            output_tensor._op = self                    #Save operation 
            output_tensor._inputs = inputs              #Save parents  
        return output_tensor
    
    def forward(self, *args):
        """Computes the forward pass of the operation.
        Args:
            *args: One or more NumPy arrays 
        """
        raise NotImplementedError()
    
    def backward(self, out_grad, node):
        """Calculates backward pass (gradients)
        Args:
            out_grad: upstream gradient flowing from output to input
            node: Value object holding inputs from forward pass
        """
        pass

class Add(Function):
    def forward(self, a: NDArray , b:NDArray):
        return a+b 
    def backward(self,out_grad , node):
        return out_grad,out_grad
def add(a, b):
    return Add()(a, b)  #`__call__` 

class Mul(Function):
    def forward(self, a, b):
        return a * b
    def backward(self, out_grad, node):
        a,b = node._inputs
        return mul(out_grad, b), mul(out_grad, a)
def mul(a, b):
    return Mul()(a, b)

class Sub(Function):
    def forward(self, a: NDArray, b: NDArray):
        return a-b
    def backward(self, out_grad, node):
        return out_grad, negate(out_grad)
def sub(a, b):
    return Sub()(a, b)

class Div(Function):
    def forward(self, a: NDArray, b: NDArray):
        return a / b
    def backward(self, out_grad, node):
        a,b = node._inputs
        grad_a = div(out_grad, b)

        grad_b = negate(
            div(
                mul(out_grad, a),
                pow(b, 2)
            )
        )

        return grad_a, grad_b
def div(a, b):
    return Div()(a, b)

class Pow(Function):
    def __init__(self, exponent):
        self.exponent = exponent

    def forward(self, a: NDArray):
        return a ** self.exponent

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return mul(
            out_grad,
            mul(
                Tensor(self.exponent),
                pow(a, self.exponent - 1)
            )
        )

def pow(a, exponent):
    return Pow(exponent)(a)


class Negate(Function):
    def forward(self, a: NDArray):
        return -a

    def backward(self, out_grad, node):
        return negate(out_grad)


def negate(a):
    return Negate()(a)


class MatMul(Function):
    def forward(self, a: NDArray, b: NDArray):
        return a @ b

    def backward(self, out_grad, node):
        a, b = node._inputs
        return (
            matmul(out_grad, transpose(b)),
            matmul(transpose(a), out_grad)
        )


def matmul(a, b):
    return MatMul()(a, b)


class Transpose(Function):
    def __init__(self, axes=None):
        self.axes = axes

    def forward(self, a):
        if self.axes is None:
            return np.swapaxes(a, -1, -2)
        return np.transpose(a, self.axes)

    def backward(self, out_grad, node):
        if self.axes is None:
            return transpose(out_grad)

        inverse = tuple(np.argsort(self.axes))
        return transpose(out_grad, inverse)

def transpose(a):
    return Transpose()(a)


class Reshape(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, a: NDArray):
        return np.reshape(self.shape)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return reshape(out_grad, a.data.shape)


def reshape(a, shape):
    return Reshape(shape)(a)


class Summation(Function):
    def __init__(self, axis=None):
        self.axis = axis

    def forward(self, a: NDArray):
        return np.sum(a, axis=self.axis)

    def backward(self, out_grad, node):
        a = node._inputs[0]

        if self.axes is None:
            return broadcast_to(
                reshape(out_grad, (1,) * len(a.data.shape)),
                a.data.shape
            )

        axes = self.axes

        if not isinstance(axes, tuple):
            axes = (axes,)

        # restore removed dimensions
        shape = list(out_grad.data.shape)

        for axis in sorted(axes):
            shape.insert(axis, 1)

        grad = reshape(out_grad, tuple(shape))

        return broadcast_to(grad, a.data.shape)

def summation(a, axis=None):
    return Summation(axis)(a)


class BroadcastTo(Function):
    """
    The two dimensions are equal, or
    One of them is 1, or
    The dimension is missing (prepended as 1)
    """
    
    def __init__(self, shape):
        self.shape = shape

    def forward(self, a: NDArray):
        return np.broadcast_to(a, self.shape)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        grad = out_grad

        # Remove prepended dimensions
        while len(grad.shape) > len(a.data.shape):
            grad = summation(grad, axes=0)

        # Sum stretched dimensions
        for i, dim in enumerate(a.data.shape):
            if dim == 1:
                grad = summation(grad, axes=i)

        return reshape(grad, a.data.shape)


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Log(Function):
    def forward(self, a: NDArray):
        return np.log(a)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return div(out_grad, a)

def log(a):
    return Log()(a)


class Exp(Function):
    def forward(self, a: NDArray):
        return np.exp(a)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return mul(out_grad, exp(a))

def exp(a):
    return Exp()(a)


class Relu(Function):
    def forward(self, a: NDArray):
        return np.maximum(a, 0)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return out_grad * (a.data > 0)


def relu(a):
    return Relu()(a)


class Sigmoid(Function):
    def forward(self, a: NDArray):
        return 1 / (1 + np.exp(-a))

    def backward(self, out_grad, node):
        a = node._inputs[0]
        sig = sigmoid(a)
        return mul(
            out_grad,
            mul(
                sig,
                sub(Tensor(1.0), sig)
            )
        )

def sigmoid(a):
    return Sigmoid()(a)


class Tanh(Function):
    def forward(self, a: NDArray):
        return np.tanh(a)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        t = tanh(a)

        return mul(
            out_grad,
            sub(
                Tensor(1.0),
                pow(t, 2)
            )
        )

def tanh(a):
    return Tanh()(a)


class Sqrt(Function):
    def forward(self, a: NDArray):
        return np.sqrt(a)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return div(
            out_grad,
            mul(
                Tensor(2.0),
                sqrt(a)
            )
        )

def sqrt(a):
    return Sqrt()(a)


class Abs(Function):
    def forward(self, a: NDArray):
        return np.abs(a)

    def backward(self, out_grad, node):
        a = node._inputs[0]
        return out_grad * np.sign(a.data)


def abs(a):
    return Abs()(a)


class AddScalar(Function):
    def __init__(self, scalar):
        self.scalar = scalar

    def forward(self, a: NDArray):
        return a + self.scalar

    def backward(self, out_grad: Tensor, node: Tensor):
        return out_grad

def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class MulScalar(Function):
    def __init__(self, scalar):
        self.scalar = scalar

    def forward(self, a: NDArray):
        return a * self.scalar

    def backward(self, out_grad: Tensor, node: Tensor):
        return mul_scalar(out_grad, self.scalar)

def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class DivScalar(Function):
    def __init__(self, scalar):
        self.scalar = scalar

    def forward(self, a):
        return a / self.scalar

    def backward(self, out_grad, node):
        return div_scalar(out_grad, self.scalar)

def div_scalar(a, scalar):
    return DivScalar(scalar)(a)


class PowerScalar(Function):
    def __init__(self, scalar):
        self.scalar = scalar

    def forward(self, a):
        return a ** self.scalar

    def backward(self, out_grad, node):
        x = node._inputs[0]

        return mul(
            out_grad,
            mul_scalar(
                power_scalar(x, self.scalar - 1),
                self.scalar
            )
        )

def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)