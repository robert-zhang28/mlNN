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
            self.data = data.data.astype(dtype, copy=True)

        # NumPy array -> ensure correct dtype
        elif isinstance(data, np.ndarray):
            self.data = data.astype(dtype, copy=False)

        # List, tuple, scalar, etc.
        else:
            self.data = np.asarray(data, dtype=dtype)
            
        self.device = device
        self.requires_grad = requires_grad
        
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
    def backward(self, out_grad=None):
        # we will do this in next chapter !.
        pass