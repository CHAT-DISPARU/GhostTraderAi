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
# | File    : activations.py           |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:44:25      |
# | Updated : 24/11/2026 12:44:25      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
	return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
	return np.where(z > 0.0, 1.0, 0.0)


def sigmoid(z: np.ndarray) -> np.ndarray:
	"""Pas de risque d'overflow."""
	z_clipped = np.clip(z, -500.0, 500.0)
	return 1.0 / (1.0 + np.exp(-z_clipped))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
	s = sigmoid(z)
	return s * (1.0 - s)


def tanh(z: np.ndarray) -> np.ndarray:
	return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
	return 1.0 - np.tanh(z) ** 2


def linear(z: np.ndarray) -> np.ndarray:
	return z


def linear_derivative(z: np.ndarray) -> np.ndarray:
	return np.ones_like(z, dtype=np.float64)


def softmax(z: np.ndarray) -> np.ndarray:
	"""Softmax numériquement stable par soustraction du max."""
	if z.ndim == 1:
		shift_z = z - np.max(z)
		exps = np.exp(shift_z)
		return exps / np.sum(exps)
	shift_z = z - np.max(z, axis=1, keepdims=True)
	exps = np.exp(shift_z)
	return exps / np.sum(exps, axis=1, keepdims=True)


def softmax_derivative(z: np.ndarray) -> np.ndarray:
	"""Matrice jacobienne du softmax pour un vecteur 1D z."""
	s = softmax(z)
	return np.diag(s) - np.outer(s, s)


def activation_derivative(z: np.ndarray, activation: str) -> np.ndarray:
	if activation == "relu":
		return relu_derivative(z)
	elif activation == "sigmoid":
		return sigmoid_derivative(z)
	elif activation == "tanh":
		return tanh_derivative(z)
	elif activation == "linear":
		return linear_derivative(z)
	elif activation == "softmax":
		return softmax_derivative(z)
	else:
		raise ValueError(f"Activation inconnue : {activation}")