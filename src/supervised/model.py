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
# | Created : 24/11/2026 14:48:38      |
# | Updated : 24/11/2026 14:48:38      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path
import numpy as np
from config.model import SUPERVISED_CONFIG
from src.neural_network.network import Network


class SupervisedMarketModel:
	"""Encapsule le MLP NumPy pour la prédiction directionnelle (Bearish / Neutral / Bullish)."""

	def __init__(
		self,
		window_size: int = SUPERVISED_CONFIG["window_size"],
		n_features: int = 13,
		hidden_layers: list[int] | None = None,
		num_classes: int = SUPERVISED_CONFIG["num_classes"],
		seed: int = SUPERVISED_CONFIG["seed"],
	):
		self.window_size = window_size
		self.n_features = n_features
		self.hidden_layers = hidden_layers or list(SUPERVISED_CONFIG["hidden_layers"])
		self.num_classes = num_classes
		self.seed = seed

		input_dim = window_size * n_features
		tailles = [input_dim] + self.hidden_layers + [num_classes]
		activations = ["relu"] * len(self.hidden_layers) + ["softmax"]

		self.network = Network(tailles=tailles, activations=activations, seed=seed)
		self.thresholds: tuple[float, float] | None = None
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
		)

	def predict_proba(self, X: np.ndarray) -> np.ndarray:
		"""Retourne les probabilités (N, 3) dans l'ordre [bearish, neutral, bullish]."""
		if X.ndim == 2:
			X = X[np.newaxis, ...]
		return self.network.predict(X)

	def save(self, path: str | Path) -> None:
		path = Path(path)
		path.parent.mkdir(parents=True, exist_ok=True)
		payload = {
			"window_size": self.window_size,
			"n_features": self.n_features,
			"hidden_layers": self.hidden_layers,
			"num_classes": self.num_classes,
			"seed": self.seed,
			"tailles": [l.n_in for l in self.network.layers] + [self.network.layers[-1].n_out],
			"activations": [l.activation for l in self.network.layers],
			"weights": [l.W for l in self.network.layers],
			"biases": [l.b for l in self.network.layers],
			"mean": self.network.mean,
			"std": self.network.std,
			"loss": self.network.loss,
			"thresholds": self.thresholds,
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
		)
		for layer, W, b in zip(instance.network.layers, payload["weights"], payload["biases"]):
			layer.W = W
			layer.b = b
		instance.network.mean = payload.get("mean")
		instance.network.std = payload.get("std")
		instance.network.loss = payload.get("loss", instance.network.loss)
		instance.thresholds = payload.get("thresholds")
		instance.feature_columns = payload.get("feature_columns")
		return instance
