# +------------------------------------+
# | CHAT-DISPARU // HEADER             |
# |       _---~~(~~-_.                 |
# |     _{        )   )                |
# |   ,   ) -~~- ( ,-' )_              |
# |  (  `-,_..`., )-- '_,)             |
# | ( ` _)  (  -~( -_ `,  }            |
# | (_-  _  ~_-~~~~`,  ,' )            |
# |   `~ -^(    __;-,((()))            |
# |         ~~~~ {_ -_(())             |
# |                `\  }               |
# |                  { }               |
# |                                    |
# | File    : layer.py                 |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:44:59      |
# | Updated : 24/11/2026 12:44:59      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from .activations import linear, relu, sigmoid, softmax, tanh


class Layer:
	def __init__(self, n_in: int, n_out: int, activation: str = "relu", rng: np.random.Generator | None = None, dtype=np.float64):
		rng = rng if rng is not None else np.random.default_rng()

		self.n_in = n_in
		self.n_out = n_out
		self.activation = activation
		self.dtype = np.dtype(dtype)

		if activation == "relu":
			limite = np.sqrt(6.0 / n_in)# He uniform
		else:
			limite = np.sqrt(6.0 / (n_in + n_out)) # Xavier / Glorot uniform

		self.W = rng.uniform(-limite, limite, size=(n_out, n_in)).astype(self.dtype)
		self.b = np.zeros(n_out, dtype=self.dtype)

		self.dW: np.ndarray | None = None
		self.db: np.ndarray | None = None
		self.a_prev: np.ndarray | None = None
		self.z: np.ndarray | None = None
		self.a: np.ndarray | None = None

	def forward(self, a_prev: np.ndarray) -> np.ndarray:
		self.a_prev = a_prev
		self.z = a_prev @ self.W.T + self.b

		if self.activation == "relu":
			self.a = relu(self.z)
		elif self.activation == "sigmoid":
			self.a = sigmoid(self.z)
		elif self.activation == "tanh":
			self.a = tanh(self.z)
		elif self.activation == "linear":
			self.a = linear(self.z)
		elif self.activation == "softmax":
			self.a = softmax(self.z)
		else:
			raise ValueError(f"Activation non supportée : {self.activation}")

		return self.a

	def backward(self, delta: np.ndarray) -> np.ndarray:
		if delta.ndim == 1:
			delta_2d = delta.reshape(1, -1)
			a_prev_2d = self.a_prev.reshape(1, -1)
		else:
			delta_2d = delta
			a_prev_2d = self.a_prev

		n_samples = delta_2d.shape[0]
		self.dW = (delta_2d.T @ a_prev_2d) / n_samples
		self.db = np.mean(delta_2d, axis=0)

		delta_prev = delta_2d @ self.W
		return delta_prev.reshape(self.a_prev.shape)
