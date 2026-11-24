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
# | File    : labels.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:26:14      |
# | Updated : 24/11/2026 12:26:14      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd


def compute_future_returns(df: pd.DataFrame, horizon: int = 3) -> pd.Series:
	"""
	calc rendement futur sur `horizon` bougies : (close[t + horizon] - close[t]) / close[t].
	Les `horizon` dernières lignes valent NaN (futur inconnu).
	"""
	future_close = df["close"].shift(-horizon)
	return (future_close - df["close"]) / df["close"]


def calibrate_thresholds(train_returns: pd.Series, lower_q: float = 0.25, upper_q: float = 0.75) -> tuple[float, float]:
	"""
	determine les seuils (Baisse / Neutre / Hausse) uniquement sur les rendements du train set.
	"""
	valid = train_returns.dropna()
	low_thresh = float(np.quantile(valid, lower_q))
	high_thresh = float(np.quantile(valid, upper_q))
	return low_thresh, high_thresh


def generate_labels(future_returns: pd.Series, low_thresh: float, high_thresh: float) -> np.ndarray:
	"""
	Encode les rendements futurs en classes entières :
	- 0 : Baisse (Bearish) si return <= low_thresh
	- 1 : Neutre si low_thresh < return < high_thresh
	- 2 : Hausse (Bullish) si return >= high_thresh
	"""
	labels = np.ones(len(future_returns), dtype=np.int64)
	labels[future_returns <= low_thresh] = 0
	labels[future_returns >= high_thresh] = 2
	return labels


def to_one_hot(labels: np.ndarray, num_classes: int = 3) -> np.ndarray:
	"""Convertit un vecteur d'indices de classes (N,) en matrice one-hot (N, num_classes)."""
	one_hot = np.zeros((len(labels), num_classes), dtype=np.float64)
	one_hot[np.arange(len(labels)), labels] = 1.0
	return one_hot