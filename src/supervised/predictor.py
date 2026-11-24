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
# | File    : predictor.py             |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 14:48:49      |
# | Updated : 24/11/2026 14:48:49      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path
import numpy as np
from src.preprocessing.scaler import StandardScaler
from src.supervised.model import SupervisedMarketModel


class MarketPredictor:
	"""Interface d'inférence du modèle supervisé pour l'évaluation et l'agent RL."""

	def __init__(self, model: SupervisedMarketModel, scaler: StandardScaler | None = None):
		self.model = model
		self.scaler = scaler

	@classmethod
	def from_files(cls, model_path: str | Path, scaler_path: str | Path | None = None) -> "MarketPredictor":
		model = SupervisedMarketModel.load(model_path)
		scaler = StandardScaler.load(scaler_path) if scaler_path is not None else None
		return cls(model=model, scaler=scaler)

	def predict_window(self, window: np.ndarray, is_scaled: bool = True) -> dict[str, float]:
		"""
		Prédit les probabilités sur une seule fenêtre (window_size, F).
		Retourne le dictionnaire attendu par le cahier des charges.
		"""
		if window.ndim != 2:
			raise ValueError(f"Attendu une fenêtre 2D (window_size, F), reçu shape={window.shape}")

		obs = window
		if not is_scaled:
			if self.scaler is None:
				raise RuntimeError("Un scaler est requis si is_scaled=False.")
			obs = self.scaler.transform(window)

		probs = self.model.predict_proba(obs)[0]
		return {
			"bearish": float(probs[0]),
			"neutral": float(probs[1]),
			"bullish": float(probs[2]),
		}

	def predict_batch(self, windows: np.ndarray, is_scaled: bool = True) -> np.ndarray:
		"""Prédit les probabilités (N, 3) sur un lot de fenêtres (N, window_size, F)."""
		obs = windows
		if not is_scaled:
			if self.scaler is None:
				raise RuntimeError("Un scaler est requis si is_scaled=False.")
			n, w, f = windows.shape
			obs = self.scaler.transform(windows.reshape(-1, f)).reshape(n, w, f)

		return self.model.predict_proba(obs)
