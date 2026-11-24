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
# | File    : scaler.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:28:36      |
# | Updated : 24/11/2026 12:28:36      |
# | END HEADER                         |
# +------------------------------------+

import json
from pathlib import Path
import numpy as np


class StandardScaler:
	"""Normalisation Z-score fit uniquement sur le truc entrainement"""

	def __init__(self) -> None:
		self.mean_: np.ndarray | None = None
		self.std_: np.ndarray | None = None
		self.feature_names_: list[str] | None = None

	def fit(self, X: np.ndarray, feature_names: list[str] | None = None) -> "StandardScaler":
		self.mean_ = np.mean(X, axis=0)
		std = np.std(X, axis=0)
		#division par zero evite
		self.std_ = np.where(std < 1e-12, 1.0, std)
		self.feature_names_ = feature_names
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		if self.mean_ is None or self.std_ is None:
			raise RuntimeError("Le scaler doit être ajusté (fit) avant d'appeler transform().")
		return (X - self.mean_) / self.std_

	def fit_transform(self, X: np.ndarray, feature_names: list[str] | None = None) -> np.ndarray:
		return self.fit(X, feature_names=feature_names).transform(X)

	def save(self, path: Path) -> None:
		if self.mean_ is None or self.std_ is None:
			raise RuntimeError("Impossible de sauvegarder un scaler non ajusté.")
		path = Path(path)
		path.parent.mkdir(parents=True, exist_ok=True)
		payload = {
			"feature_names": self.feature_names_,
			"mean": self.mean_.tolist(),
			"std": self.std_.tolist(),
		}
		with open(path, "w", encoding="utf-8") as f:
			json.dump(payload, f, indent=4)

	@classmethod
	def load(cls, path: Path) -> "StandardScaler":
		with open(path, "r", encoding="utf-8") as f:
			payload = json.load(f)
		scaler = cls()
		scaler.feature_names_ = payload.get("feature_names")
		scaler.mean_ = np.array(payload["mean"], dtype=np.float64)
		scaler.std_ = np.array(payload["std"], dtype=np.float64)
		return scaler
