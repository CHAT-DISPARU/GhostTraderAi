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
# | Created : 25/11/2026 15:00:19      |
# | Updated : 25/11/2026 15:00:19      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path
import time
import numpy as np
from .activations import activation_derivative
from .conv1d import Conv1D
from .gru import GRU
from .layer import Layer
from .losses import compute_accuracy, get_loss, macro_precision_recall_f1
from src.utils.logger import get_logger


logger = get_logger(__name__)


class Network:
	def __init__(
		self,
		tailles: list[int],
		activations: list[str],
		seed: int | None = None,
		dtype=np.float64,
		gru_in: tuple[int, int] | None = None,
		conv_in: tuple[int, int, int] | None = None,
		conv_activation: str = "relu",
	):
		if len(tailles) - 1 != len(activations):
			raise ValueError("Le nombre d'activations doit valoir len(tailles) - 1.")

		self.dtype = np.dtype(dtype)
		self.training = True
		self.max_grad_norm: float | None = None
		rng = np.random.default_rng(seed)
		self.layers: list = []

		# Supporte :
		# 1. MLP pur           : conv_in=None, gru_in=None
		# 2. GRU pure          : conv_in=None, gru_in=(n_features, gru_units)
		# 3. Conv1D -> GRU     : conv_in=(n_features, conv_filters, kernel_size), gru_in=(conv_filters, gru_units)
		# 4. Conv1D seule      : conv_in=(n_features, conv_filters, kernel_size), gru_in=None
		self.sequence_input = (gru_in is not None) or (conv_in is not None)

		if conv_in is not None:
			c_in, c_out, k_size = conv_in
			self.layers.append(Conv1D(c_in, c_out, kernel_size=k_size, activation=conv_activation, padding="causal", rng=rng, dtype=self.dtype))

		if gru_in is not None:
			n_features, units = gru_in
			if conv_in is not None and n_features != conv_in[1]:
				raise ValueError(f"Entrée GRU ({n_features}) doit correspondre aux filtres Conv1D ({conv_in[1]}).")
			if tailles[0] != units:
				raise ValueError(f"Avec une GRU de {units} unités, tailles[0] doit valoir {units} (reçu {tailles[0]}).")
			self.layers.append(GRU(n_features, units, rng=rng, dtype=self.dtype))
		elif conv_in is not None:
			if tailles[0] != conv_in[1]:
				raise ValueError(f"Avec Conv1D de {conv_in[1]} filtres, tailles[0] doit valoir {conv_in[1]} (reçu {tailles[0]}).")

		self.mean: np.ndarray | None = None
		self.std: np.ndarray | None = None
		self.loss = "categoricalCrossentropy"

		for i in range(len(tailles) - 1):
			layer = Layer(tailles[i], tailles[i + 1], activation=activations[i], rng=rng, dtype=self.dtype)
			self.layers.append(layer)

	def _prepare_inputs(self, X: np.ndarray) -> np.ndarray:
		if self.sequence_input:
			if X.ndim != 3:
				raise ValueError(f"Le réseau séquentiel attend des fenêtres (N, window, features), reçu shape={X.shape}")
		elif X.ndim == 3:
			X = X.reshape(X.shape[0], -1)
		return X.astype(self.dtype, copy=False)

	def forward(self, X: np.ndarray) -> np.ndarray:
		a = self._prepare_inputs(X)

		for idx, layer in enumerate(self.layers):
			if isinstance(layer, Conv1D):
				a = layer.forward(a, training=self.training)
				# Si la couche suivante est une couche dense 2D, on prend le pas causal final (t = T-1)
				if idx + 1 < len(self.layers) and isinstance(self.layers[idx + 1], Layer):
					layer._pooled_last = True
					a = a[:, -1, :]
				else:
					layer._pooled_last = False
			elif isinstance(layer, GRU):
				a = layer.forward(a, training=self.training)
			else:
				a = layer.forward(a)
		return a

	def backward_from_delta(self, delta: np.ndarray) -> None:
		"""Rétropropagation à partir du gradient dL/dz de la couche de sortie."""
		for i in range(len(self.layers) - 1, -1, -1):
			layer = self.layers[i]
			if isinstance(layer, GRU):
				delta = layer.backward(delta, compute_dx=(i > 0))
				if i == 0:
					break
			elif isinstance(layer, Conv1D):
				if layer._pooled_last:
					T_out = layer.a.shape[1]
					dA = np.zeros_like(layer.a)
					dA[:, -1, :] = delta
					delta = dA
				delta = layer.backward(delta, compute_dx=(i > 0))
				if i == 0:
					break
			else:
				delta = layer.backward(delta)
				if i > 0:
					prev = self.layers[i - 1]
					if not isinstance(prev, (GRU, Conv1D)):
						delta *= activation_derivative(prev.z, prev.activation)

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
				eps = 1e-15
				gamma = 2.0
				p = np.clip(y_pred, eps, 1.0 - eps)
				p_t = np.sum(y_true * p, axis=1, keepdims=True)
				log_pt = np.log(p_t)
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

	def _clip_gradients(self) -> None:
		if self.max_grad_norm is None or self.max_grad_norm <= 0:
			return
		total_sq = 0.0
		for l in self.layers:
			if l.dW is not None:
				total_sq += float(np.sum(l.dW * l.dW))
			if l.db is not None:
				total_sq += float(np.sum(l.db * l.db))
		norm = float(np.sqrt(total_sq))
		if norm > self.max_grad_norm:
			scale = self.dtype.type(self.max_grad_norm / (norm + 1e-12))
			for l in self.layers:
				if l.dW is not None:
					l.dW *= scale
				if l.db is not None:
					l.db *= scale

	def fit(
		self,
		X,
		y,
		X_val,
		y_val,
		epochs: int,
		batch_size: int,
		optimizer,
		patience: int = 0,
		loss: str | None = None,
		seed: int = 42,
		callback=None,
		batch_callback=None,
		train_eval_samples: int | None = None,
		max_grad_norm: float | None = None,
	):
		if max_grad_norm is not None:
			self.max_grad_norm = max_grad_norm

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

		X = self._prepare_inputs(X)
		X_val = self._prepare_inputs(X_val)
		y_dev = y.astype(self.dtype, copy=False)

		n_samples = X.shape[0]

		if train_eval_samples and train_eval_samples < n_samples:
			eval_idx = np.sort(np.random.default_rng(seed + 1).choice(n_samples, size=train_eval_samples, replace=False))
			X_eval, y_eval = X[eval_idx], y[eval_idx]
		else:
			X_eval, y_eval = X, y

		best_val_loss = float("inf")
		best_weights = None
		best_epoch = 0
		wait = 0

		if batch_size <= 0:
			raise ValueError("batch_size doit être strictement positif.")
		if n_samples == 0:
			raise ValueError("Le dataset d'entraînement est vide.")

		n_batches = (n_samples + batch_size - 1) // batch_size
		progress_interval = max(1, (n_batches + 9) // 10)

		for epoch in range(1, epochs + 1):
			epoch_started = time.perf_counter()
			indices = rng.permutation(n_samples)

			for batch_number, i in enumerate(range(0, n_samples, batch_size), start=1):
				batch_idx = indices[i : i + batch_size]
				y_pred = self.forward(X[batch_idx])
				self.backward(y_pred, y_dev[batch_idx])
				self._clip_gradients()
				optimizer.step()

				should_report = (
					batch_number == 1
					or batch_number % progress_interval == 0
					or batch_number == n_batches
				)
				if should_report:
					if batch_callback is not None:
						batch_callback(epoch, batch_number, n_batches)
					else:
						elapsed = max(time.perf_counter() - epoch_started, 1e-9)
						progress = 100.0 * batch_number / n_batches
						remaining = elapsed * (n_batches - batch_number) / batch_number
						logger.info(
							"Epoch %d/%d | lots %d/%d (%.0f%%) | écoulé=%.1fs | restant estimé=%.1fs",
							epoch,
							epochs,
							batch_number,
							n_batches,
							progress,
							elapsed,
							remaining,
						)

			train_preds = self.predict_batched(X_eval).astype(np.float64)
			val_preds = self.predict_batched(X_val).astype(np.float64)
			train_loss = loss_fn(train_preds, y_eval)
			val_loss = loss_fn(val_preds, y_val)

			if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
				raise ValueError("Loss diverged (NaN/inf): lower the learning rate")

			train_acc = compute_accuracy(train_preds, y_eval)
			val_acc = compute_accuracy(val_preds, y_val)
			train_p, train_r, train_f1 = macro_precision_recall_f1(train_preds, y_eval)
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

			stop_requested = bool(callback is not None and callback(epoch, history, self))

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

			if stop_requested:
				break

		if best_weights is not None:
			for layer, (W, b) in zip(self.layers, best_weights):
				layer.W = W
				layer.b = b
		history["best_epoch"] = best_epoch if best_weights is not None else None
		return history

	def spec(self) -> tuple[list[int], list[str], tuple[int, int] | None]:
		"""Description pour reconstruire le réseau : (tailles denses, activations denses, gru_in ou None)."""
		dense = [l for l in self.layers if isinstance(l, Layer)]
		gru = next((l for l in self.layers if isinstance(l, GRU)), None)
		return (
			[l.n_in for l in dense] + [dense[-1].n_out],
			[l.activation for l in dense],
			(gru.n_in, gru.n_out) if gru is not None else None,
		)

	def conv_spec(self) -> tuple[int, int, int] | None:
		conv = next((l for l in self.layers if isinstance(l, Conv1D)), None)
		return (conv.n_in, conv.n_out, conv.kernel_size) if conv is not None else None

	def predict(self, X: np.ndarray) -> np.ndarray:
		return self.forward(X)

	def predict_batched(self, X: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
		X = self._prepare_inputs(X)
		out = np.empty((X.shape[0], self.layers[-1].n_out), dtype=self.dtype)
		previous, self.training = self.training, False
		try:
			for i in range(0, X.shape[0], chunk_size):
				out[i : i + chunk_size] = self.forward(X[i : i + chunk_size])
		finally:
			self.training = previous
		return out

	def save(self, chemin: str | Path) -> None:
		chemin = Path(chemin)
		chemin.parent.mkdir(parents=True, exist_ok=True)
		tailles, activations, gru_in = self.spec()
		model_data = {
			"tailles": tailles,
			"activations": activations,
			"gru_in": gru_in,
			"conv_in": self.conv_spec(),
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
		dtype = model_data["weights"][0].dtype
		network = cls(
			model_data["tailles"],
			model_data["activations"],
			dtype=dtype,
			gru_in=model_data.get("gru_in"),
			conv_in=model_data.get("conv_in"),
		)
		for layer, W, b in zip(network.layers, model_data["weights"], model_data["biases"]):
			layer.W = np.asarray(W).astype(layer.dtype)
			layer.b = np.asarray(b).astype(layer.dtype)
		network.mean = model_data.get("mean")
		network.std = model_data.get("std")
		network.loss = model_data.get("loss", network.loss)
		return network
