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
# | File    : model.py                 |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:00:37      |
# | Updated : 25/11/2026 15:00:37      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path
import numpy as np
from config.model import SUPERVISED_CONFIG
from src.neural_network.network import Network


class SupervisedMarketModel:
	"""Encapsule le modèle supervisé NumPy (MLP, GRU, Conv1D, ou Conv1D -> GRU)."""

	def __init__(
		self,
		window_size: int = SUPERVISED_CONFIG["window_size"],
		n_features: int = 19,
		hidden_layers: list[int] | None = None,
		num_classes: int = SUPERVISED_CONFIG["num_classes"],
		seed: int = SUPERVISED_CONFIG["seed"],
		activation: str = "relu",
		dtype: str = SUPERVISED_CONFIG.get("dtype", "float32"),
		architecture: str = "mlp",
		gru_units: int = SUPERVISED_CONFIG.get("gru_units", 32),
		conv_filters: int = SUPERVISED_CONFIG.get("conv_filters", 32),
		conv_kernel_size: int = SUPERVISED_CONFIG.get("conv_kernel_size", 3),
	):
		if architecture not in ("mlp", "gru", "conv_gru", "conv"):
			raise ValueError(f"Architecture inconnue : {architecture!r} (attendu 'mlp', 'gru', 'conv_gru' ou 'conv').")
		self.activation = activation
		self.dtype = dtype
		self.architecture = architecture
		self.gru_units = int(gru_units)
		self.conv_filters = int(conv_filters)
		self.conv_kernel_size = int(conv_kernel_size)
		self.window_size = window_size
		self.n_features = n_features
		self.num_classes = num_classes
		self.seed = seed

		if hidden_layers is None:
			hidden_layers = [32] if architecture in ("gru", "conv_gru", "conv") else list(SUPERVISED_CONFIG["hidden_layers"])
		self.hidden_layers = list(hidden_layers)
		activations = [activation] * len(self.hidden_layers) + ["softmax"]

		if architecture == "conv_gru":
			tailles = [self.gru_units] + self.hidden_layers + [num_classes]
			self.network = Network(
				tailles=tailles,
				activations=activations,
				seed=seed,
				dtype=dtype,
				conv_in=(n_features, self.conv_filters, self.conv_kernel_size),
				gru_in=(self.conv_filters, self.gru_units),
				conv_activation=activation,
			)
		elif architecture == "gru":
			tailles = [self.gru_units] + self.hidden_layers + [num_classes]
			self.network = Network(
				tailles=tailles,
				activations=activations,
				seed=seed,
				dtype=dtype,
				gru_in=(n_features, self.gru_units),
			)
		elif architecture == "conv":
			tailles = [self.conv_filters] + self.hidden_layers + [num_classes]
			self.network = Network(
				tailles=tailles,
				activations=activations,
				seed=seed,
				dtype=dtype,
				conv_in=(n_features, self.conv_filters, self.conv_kernel_size),
				conv_activation=activation,
			)
		else:
			input_dim = window_size * n_features
			tailles = [input_dim] + self.hidden_layers + [num_classes]
			self.network = Network(tailles=tailles, activations=activations, seed=seed, dtype=dtype)

		self.thresholds: tuple[float, float] | None = None
		self.target_mode: str = SUPERVISED_CONFIG.get("target_mode", "triple_barrier")
		self.barrier_mult: float | None = None
		self.feature_columns: list[str] | None = None

	def fit(
		self,
		X_train: np.ndarray,
		y_train_onehot: np.ndarray,
		X_val: np.ndarray,
		y_val_onehot: np.ndarray,
		optimizer,
		epochs: int = SUPERVISED_CONFIG["epochs"],
		batch_size: int = SUPERVISED_CONFIG["batch_size"],
		patience: int = SUPERVISED_CONFIG["patience"],
		loss: str = "categoricalCrossentropy",
		callback=None,
		batch_callback=None,
		max_grad_norm: float | None = SUPERVISED_CONFIG.get("max_grad_norm", 1.0),
	) -> dict:
		return self.network.fit(
			X=X_train,
			y=y_train_onehot,
			X_val=X_val,
			y_val=y_val_onehot,
			epochs=epochs,
			batch_size=batch_size,
			optimizer=optimizer,
			patience=patience,
			loss=loss,
			seed=self.seed,
			callback=callback,
			batch_callback=batch_callback,
			train_eval_samples=SUPERVISED_CONFIG.get("train_eval_samples"),
			max_grad_norm=max_grad_norm,
		)

	def predict_proba(self, X: np.ndarray) -> np.ndarray:
		"""Retourne les probabilités (N, 3) dans l'ordre [bearish, neutral, bullish]."""
		if X.ndim == 2:
			X = X[np.newaxis, ...]
		return self.network.predict_batched(X).astype(np.float64)

	def save(self, path: str | Path) -> None:
		path = Path(path)
		path.parent.mkdir(parents=True, exist_ok=True)
		tailles, dense_activations, _ = self.network.spec()
		payload = {
			"architecture": self.architecture,
			"gru_units": self.gru_units,
			"conv_filters": self.conv_filters,
			"conv_kernel_size": self.conv_kernel_size,
			"dense_activation": self.activation,
			"window_size": self.window_size,
			"n_features": self.n_features,
			"hidden_layers": self.hidden_layers,
			"num_classes": self.num_classes,
			"seed": self.seed,
			"tailles": tailles,
			"activations": dense_activations,
			"weights": [l.W for l in self.network.layers],
			"biases": [l.b for l in self.network.layers],
			"mean": self.network.mean,
			"std": self.network.std,
			"loss": self.network.loss,
			"thresholds": self.thresholds,
			"target_mode": self.target_mode,
			"barrier_mult": self.barrier_mult,
			"feature_columns": self.feature_columns,
		}
		np.save(path, payload, allow_pickle=True)

	@classmethod
	def load(cls, path: str | Path) -> "SupervisedMarketModel":
		payload = np.load(path, allow_pickle=True).item()
		instance = cls(
			window_size=payload["window_size"],
			n_features=payload["n_features"],
			hidden_layers=payload["hidden_layers"],
			num_classes=payload["num_classes"],
			seed=payload.get("seed", 42),
			activation=payload.get("dense_activation") or (payload["activations"][0] if payload.get("activations") else "relu"),
			architecture=payload.get("architecture", "mlp"),
			gru_units=payload.get("gru_units", SUPERVISED_CONFIG.get("gru_units", 32)),
			conv_filters=payload.get("conv_filters", SUPERVISED_CONFIG.get("conv_filters", 32)),
			conv_kernel_size=payload.get("conv_kernel_size", SUPERVISED_CONFIG.get("conv_kernel_size", 3)),
		)
		for layer, W, b in zip(instance.network.layers, payload["weights"], payload["biases"]):
			layer.W = np.asarray(W).astype(layer.dtype)
			layer.b = np.asarray(b).astype(layer.dtype)
		instance.network.mean = payload.get("mean")
		instance.network.std = payload.get("std")
		instance.network.loss = payload.get("loss", instance.network.loss)
		instance.thresholds = payload.get("thresholds")
		instance.target_mode = payload.get("target_mode", "return")
		instance.barrier_mult = payload.get("barrier_mult")
		instance.feature_columns = payload.get("feature_columns")
		return instance
