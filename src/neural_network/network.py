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
# | File    : network.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:45:55      |
# | Updated : 24/11/2026 12:45:55      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path
import numpy as np
from .activations import activation_derivative
from .layer import Layer
from .losses import compute_accuracy, get_loss, macro_precision_recall_f1


class Network:
	def __init__(self, tailles: list[int], activations: list[str], seed: int | None = None):
		if len(tailles) - 1 != len(activations):
			raise ValueError("Le nombre d'activations doit valoir len(tailles) - 1.")

		rng = np.random.default_rng(seed)
		self.layers: list[Layer] = []
		self.mean: np.ndarray | None = None
		self.std: np.ndarray | None = None
		self.loss = "categoricalCrossentropy"

		for i in range(len(tailles) - 1):
			layer = Layer(tailles[i], tailles[i + 1], activation=activations[i], rng=rng)
			self.layers.append(layer)

	def forward(self, X: np.ndarray) -> np.ndarray:
		# Aplatit automatiquement les entrées 3D (N, window_size, F) -> (N, window_size * F)
		if X.ndim == 3:
			a = X.reshape(X.shape[0], -1)
		else:
			a = X

		for layer in self.layers:
			a = layer.forward(a)
		return a

	def backward_from_delta(self, delta: np.ndarray) -> None:
		"""Rétropropagation à partir du gradient dL/dz de la couche de sortie."""
		for i in range(len(self.layers) - 1, -1, -1):
			delta = self.layers[i].backward(delta)
			if i > 0:
				delta *= activation_derivative(self.layers[i - 1].z, self.layers[i - 1].activation)

	def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> None:
		last_act = self.layers[-1].activation

		if last_act == "softmax":
			if self.loss == "categoricalCrossentropy":
				delta = y_pred - y_true
			elif self.loss == "labelSmoothingCrossentropy":
				num_classes = y_true.shape[1]
				y_smooth = y_true * 0.9 + (0.1 / num_classes)
				delta = y_pred - y_smooth
			elif self.loss == "focal":
				# Gradient analytique exact de Focal Loss (gamma=2.0) combinée au Softmax
				eps = 1e-15
				gamma = 2.0
				p = np.clip(y_pred, eps, 1.0 - eps)
				p_t = np.sum(y_true * p, axis=1, keepdims=True)
				log_pt = np.log(p_t)
				# dL/dp_t = -gamma * (1 - p_t)^(gamma - 1) * log(p_t) - (1 - p_t)^gamma / p_t
				# Avec softmax, delta_k = p_t * (-dL/dp_t) * (p_k - y_k)
				weight = ((1.0 - p_t) ** gamma) - gamma * p_t * ((1.0 - p_t) ** (gamma - 1.0)) * log_pt
				delta = weight * (p - y_true)
			else:
				raise ValueError(f"Loss '{self.loss}' non supportée avec softmax.")

		elif self.loss in ("mse", "huber"):
			if self.loss == "mse":
				grad_out = y_pred - y_true
			else:
				from .losses import huber_gradient
				grad_out = huber_gradient(y_pred, y_true, delta=1.0)

			if last_act == "linear":
				delta = grad_out
			else:
				delta = grad_out * activation_derivative(self.layers[-1].z, last_act)
		else:
			raise ValueError(f"Combinaison loss={self.loss} / activation={last_act} non supportée en backward.")

		self.backward_from_delta(delta)

	def fit(self, X, y, X_val, y_val, epochs: int, batch_size: int, optimizer, patience: int = 0, loss: str | None = None, seed: int = 42):
		history = {
			"loss": [],
			"val_loss": [],
			"acc": [],
			"val_acc": [],
			"precision": [],
			"val_precision": [],
			"recall": [],
			"val_recall": [],
			"f1": [],
			"val_f1": [],
		}

		if loss is not None:
			self.loss = loss
		loss_fn = get_loss(self.loss)
		rng = np.random.default_rng(seed)

		n_samples = X.shape[0]
		best_val_loss = float("inf")
		best_weights = None
		best_epoch = 0
		wait = 0

		for epoch in range(1, epochs + 1):
			indices = rng.permutation(n_samples)
			X_shuffled = X[indices]
			y_shuffled = y[indices]

			for i in range(0, n_samples, batch_size):
				X_batch = X_shuffled[i : i + batch_size]
				y_batch = y_shuffled[i : i + batch_size]

				y_pred = self.forward(X_batch)
				self.backward(y_pred, y_batch)
				optimizer.step()

			train_preds = self.predict(X)
			val_preds = self.predict(X_val)
			train_loss = loss_fn(train_preds, y)
			val_loss = loss_fn(val_preds, y_val)

			if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
				raise ValueError("Loss diverged (NaN/inf): lower the learning rate")

			train_acc = compute_accuracy(train_preds, y)
			val_acc = compute_accuracy(val_preds, y_val)
			train_p, train_r, train_f1 = macro_precision_recall_f1(train_preds, y)
			val_p, val_r, val_f1 = macro_precision_recall_f1(val_preds, y_val)

			history["loss"].append(train_loss)
			history["val_loss"].append(val_loss)
			history["acc"].append(train_acc)
			history["val_acc"].append(val_acc)
			history["precision"].append(train_p)
			history["val_precision"].append(val_p)
			history["recall"].append(train_r)
			history["val_recall"].append(val_r)
			history["f1"].append(train_f1)
			history["val_f1"].append(val_f1)

			if patience > 0:
				if val_loss < best_val_loss:
					best_val_loss = val_loss
					best_epoch = epoch
					best_weights = [(l.W.copy(), l.b.copy()) for l in self.layers]
					wait = 0
				else:
					wait += 1
					if wait >= patience:
						break

		if best_weights is not None:
			for layer, (W, b) in zip(self.layers, best_weights):
				layer.W = W
				layer.b = b
		history["best_epoch"] = best_epoch if best_weights is not None else None
		return history

	def predict(self, X: np.ndarray) -> np.ndarray:
		return self.forward(X)

	def save(self, chemin: str | Path) -> None:
		chemin = Path(chemin)
		chemin.parent.mkdir(parents=True, exist_ok=True)
		model_data = {
			"tailles": [layer.n_in for layer in self.layers] + [self.layers[-1].n_out],
			"activations": [layer.activation for layer in self.layers],
			"weights": [layer.W for layer in self.layers],
			"biases": [layer.b for layer in self.layers],
			"mean": self.mean,
			"std": self.std,
			"loss": self.loss,
		}
		np.save(chemin, model_data, allow_pickle=True)

	@classmethod
	def load(cls, chemin: str | Path) -> "Network":
		model_data = np.load(chemin, allow_pickle=True).item()
		network = cls(model_data["tailles"], model_data["activations"])
		for layer, W, b in zip(network.layers, model_data["weights"], model_data["biases"]):
			layer.W = W
			layer.b = b
		network.mean = model_data.get("mean")
		network.std = model_data.get("std")
		network.loss = model_data.get("loss", network.loss)
		return network
