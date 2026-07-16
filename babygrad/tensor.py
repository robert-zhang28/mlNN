import numpy as np 
NDArray = np.ndarray
class Tensor:
    def __init__(self, data, *, device=None, dtype="float32",
         requires_grad=True):
        """
        Create a new tensor.
        Args:
            data: Array-like data (list, numpy array, or another Tensor)
            device: Device placement (currently ignored, CPU only)
            dtype: Data type for the array
            requires_grad: Whether to track gradients for this tensor
        
        Design decision: requires_grad defaults to True (unlike PyTorch)
         (Will change later to false, when introducing Parameter)
        """
        # Tensor -> copy its underlying NumPy array
        if isinstance(data, Tensor):
            self.data = data.data

        # NumPy array -> ensure correct dtype
        elif isinstance(data, np.ndarray):
            self.data = data.astype(dtype)

        # List, tuple, scalar, etc.
        else:
            self.data = np.array(data, dtype=dtype)
            
        self.device = device
        self.requires_grad = requires_grad
        self.grad = None
        self._op = None # Function object / subclass object
        self._inputs = None
        
    def __repr__(self):
        """
        Detailed representation showing data and gradient tracking.
        Example:
            >>> x = Tensor([1, 2, 3])
            >>> print(repr(x))
            Tensor([1. 2. 3.], requires_grad=True)
        """        
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"
    
    def __str__(self):
        """
        Simple string representation (just the data).
        Example:
            >>> x = Tensor([1, 2, 3])
            >>> print(x)
            [1. 2. 3.]
        """        
        return str(self.data)
    
    def backward(self, grad=None):  
        grads = {} 
        if grad is None:
            #This is the upstream gradient.
            #The output grad must be ones.
            grads[id(self)] = Tensor(np.ones_like(self.data))  


        topo_order = []
        visited = set()
        
        def build_topo(node):
            #your code 
            if node in visited:
                return
            
            visited.add(node)
            
            for parent in node._inputs:
                build_topo(parent)
                
            topo_order.append(node)
            
        build_topo(self)
        
        for node in reversed(topo_order): # node is like each layer d -> c -> b etc
            out_grad = grads.get(id(node))
            node.grad = out_grad

            if node._op is None:
                continue

            parent_grads = node._op.backward(out_grad, node)
            
            for parent, grad in zip(node._inputs, parent_grads):
                if id(parent) not in grads:
                    grads[id(parent)] = grad
                else:
                    grads[id(parent)] = grads[id(parent)] + grad
                
    def numpy(self):
        """
        Return the data as a NumPy array (detached from the autograd graph).
        This returns a copy, so modifying the result will not affect
        the tensor's data.
        Examples:
            >>> x = Tensor([1, 2, 3])
            >>> y = x + 1   # y is still a Tensor, part of the graph
            >>> z = x.numpy() + 1  # z is a NumPy array, not part of the graph
        Returns:
            np.ndarray: A copy of the tensor's data as a NumPy array.
        """
        return self.data.copy()

    def detach(self):
        """
        Creates a new Tensor with same data but no gradient tracking.
        Useful when you want to use values without building
        computation graph.
        Returns:
            Tensor: New tensor with requires_grad=False
        Example:
            >>> x = Tensor([1, 2, 3], requires_grad=True)
            >>> y = x.detach()  # y doesn't track gradients
            >>> z = y * 2       # This operation won't be in graph
        """
        return Tensor(self.data, requires_grad=False)  
    
    def __add__(self, other):
        """Addition: a + b"""
        from .ops import Add
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return Add()(self, other)

    def __radd__(self, other):
        """Right addition: 5 + tensor"""
        return self.__add__(other)
    
    def __mul__(self, other):
        """Multiplication a * b"""
        from .ops import Mul
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return Mul()(self, other)

    def __pow__(self, exponent):
        """Power a**b"""
        from .ops import Pow
        return Pow(exponent)(self)
    
    def __sub__(self, other):
        """Subtraction: a - b"""
        from .ops import Sub
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return Sub()(self, other)


    def __truediv__(self, other):
        """Division: a / b"""
        from .ops import Div
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return Div()(self, other)


    def __matmul__(self, other):
        """Matrix multiplication: a @ b"""
        from .ops import MatMul
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return MatMul()(self, other)


    def matmul(self, other):
        """Matrix multiplication method"""
        return self.__matmul__(other)


    def sum(self, axis=None):
        """Sum over an axis."""
        from .ops import Summation
        return Summation(axis)(self)


    def broadcast_to(self, shape):
        """Broadcast tensor to a new shape."""
        from .ops import BroadcastTo
        return BroadcastTo(shape)(self)


    def reshape(self, shape):
        """Reshape tensor."""
        from .ops import Reshape
        return Reshape(shape)(self)


    def __neg__(self):
        """Unary negation: -x"""
        from .ops import Negate
        return Negate()(self)

    def transpose(self, axes=None):
        from .ops import Transpose
        return Transpose(axes)(self)