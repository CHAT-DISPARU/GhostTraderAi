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
# | File    : conv1d.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 14:59:57      |
# | Updated : 25/11/2026 14:59:57      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from .activations import activation_derivative, linear, relu, sigmoid, tanh


class Conv1D:
	"""
	Couche de convolution temporelle 1D en pur NumPy, compatible avec les optimiseurs existants
	(layer.W, layer.b, layer.dW, layer.db).

	Entrée  : X de forme (N, T, C_in)
	Sortie  : A de forme (N, T_out, C_out)

	Avec padding="causal" (défaut pour les séries financières) :
	- Padding à gauche de (kernel_size - 1) zéros : aucune fuite du futur vers le passé dans la fenêtre.
	- T_out == T : la sortie conserve la longueur temporelle exacte pour enchaîner directement vers une GRU !
	"""

	def __init__(
		self,
		n_in: int,
		n_out: int,
		kernel_size: int = 3,
		activation: str = "relu",
		padding: str = "causal",
		rng: np.random.Generator | None = None,
		dtype=np.float64,
	):
		if kernel_size < 1:
			raise ValueError(f"kernel_size doit valoir >= 1 (reçu {kernel_size}).")
		if padding not in ("causal", "same", "valid"):
			raise ValueError(f"Padding inconnu : {padding!r} (attendu 'causal', 'same' ou 'valid').")

		rng = rng if rng is not None else np.random.default_rng()
		self.n_in = int(n_in)
		self.n_out = int(n_out)
		self.kernel_size = int(kernel_size)
		self.activation = activation
		self.padding = padding
		self.dtype = np.dtype(dtype)

		fan_in = self.n_in * self.kernel_size
		fan_out = self.n_out * self.kernel_size
		if activation == "relu":
			limite = np.sqrt(6.0 / fan_in)
		else:
			limite = np.sqrt(6.0 / (fan_in + fan_out))

		# Poids stockés en 2D (C_out, K * C_in) pour compatibilité directe avec Adam/AdamW/SGD/RMSprop
		self.W = rng.uniform(-limite, limite, size=(self.n_out, fan_in)).astype(self.dtype)
		self.b = np.zeros(self.n_out, dtype=self.dtype)

		self.dW: np.ndarray | None = None
		self.db: np.ndarray | None = None
		self.z: np.ndarray | None = None
		self.a: np.ndarray | None = None
		self._cache: dict | None = None
		self._pooled_last: bool = False

	def _pad_tuple(self) -> tuple[int, int]:
		K = self.kernel_size
		if self.padding == "causal":
			return K - 1, 0
		if self.padding == "same":
			pad_l = (K - 1) // 2
			return pad_l, (K - 1) - pad_l
		return 0, 0

	def _apply_activation(self, z: np.ndarray) -> np.ndarray:
		if self.activation == "relu":
			return relu(z)
		if self.activation == "tanh":
			return tanh(z)
		if self.activation == "sigmoid":
			return sigmoid(z)
		if self.activation == "linear":
			return linear(z)
		raise ValueError(f"Activation non supportée pour Conv1D : {self.activation}")

	def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
		if X.ndim != 3:
			raise ValueError(f"Conv1D attend un tenseur 3D (N, T, C_in), reçu shape={X.shape}")
		N, T, C_in = X.shape
		K = self.kernel_size
		if C_in != self.n_in:
			raise ValueError(f"Conv1D attend {self.n_in} canaux en entrée, reçu {C_in}.")

		pad_l, pad_r = self._pad_tuple()
		if pad_l > 0 or pad_r > 0:
			X_pad = np.pad(X, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant")
		else:
			X_pad = X

		T_out = X_pad.shape[1] - K + 1
		if T_out <= 0:
			raise ValueError(f"Séquence trop courte (T={T}) pour kernel_size={K} avec padding={self.padding!r}.")

		# Extraction im2col vectorisée : (N, T_out, C_in, K) -> (N*T_out, K*C_in)
		windows = np.lib.stride_tricks.sliding_window_view(X_pad, window_shape=K, axis=1)
		cols = np.ascontiguousarray(windows.transpose(0, 1, 3, 2)).reshape(N * T_out, K * C_in)

		z = (cols @ self.W.T + self.b).reshape(N, T_out, self.n_out)
		a = self._apply_activation(z)

		self.z = z
		self.a = a
		self._cache = {"cols": cols, "T": T, "T_out": T_out, "pad_l": pad_l, "pad_r": pad_r} if training else None
		return a

	def backward(self, dA: np.ndarray, compute_dx: bool = True) -> np.ndarray | None:
		if self._cache is None:
			raise RuntimeError("backward() impossible : forward() a été appelé avec training=False.")

		cols = self._cache["cols"]
		T = self._cache["T"]
		T_out = self._cache["T_out"]
		pad_l = self._cache["pad_l"]
		pad_r = self._cache["pad_r"]

		N = dA.shape[0]
		K = self.kernel_size
		C_in = self.n_in

		dZ = dA * activation_derivative(self.z, self.activation)
		dZ_2d = dZ.reshape(N * T_out, self.n_out)

		self.dW = (dZ_2d.T @ cols) / N
		self.db = dZ_2d.sum(axis=0) / N

		if not compute_dx:
			return None

		d_cols = (dZ_2d @ self.W).reshape(N, T_out, K, C_in)
		T_pad = T + pad_l + pad_r
		dX_pad = np.zeros((N, T_pad, C_in), dtype=self.dtype)
		for k in range(K):
			dX_pad[:, k : k + T_out, :] += d_cols[:, :, k, :]

		return dX_pad[:, pad_l : pad_l + T, :]
