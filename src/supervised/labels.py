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
# | Created : 25/11/2026 17:06:07      |
# | Updated : 25/11/2026 17:06:07      |
# | END HEADER                         |
# +------------------------------------+


import numpy as np
import pandas as pd
from config.data import INTERVAL
from src.data.historical import INTERVAL_MS


def _compute_atr_series(df: pd.DataFrame) -> pd.Series:
	"""Récupère ATR_14 s'il existe déjà, sinon le calcule proprement."""
	if "ATR_14" in df.columns:
		return df["ATR_14"].astype(np.float64)
	high = df["high"].astype(np.float64)
	low = df["low"].astype(np.float64)
	close = df["close"].astype(np.float64)
	prev_close = close.shift(1)
	tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
	return tr.ewm(alpha=1 / 14, min_periods=1, adjust=False).mean()


def _contiguous_horizon_mask(df: pd.DataFrame, horizon: int, interval: str = INTERVAL) -> np.ndarray:
	"""True uniquement pour les indices t où t+1 ... t+horizon existent sans trou temporel."""
	n = len(df)
	mask = np.zeros(n, dtype=bool)
	if n <= horizon:
		return mask
	if "timestamp" not in df.columns:
		mask[: n - horizon] = True
		return mask
	ts = df["timestamp"].to_numpy(dtype=np.int64)
	step = INTERVAL_MS[interval]
	mask[: n - horizon] = (ts[horizon:] - ts[: n - horizon]) == (horizon * step)
	return mask


def compute_future_returns(df: pd.DataFrame, horizon: int = 3, interval: str = INTERVAL) -> pd.Series:
	"""
	Calcule le rendement futur brut : (close[t + horizon] - close[t]) / close[t].
	Les lignes sans futur continu sur `horizon` bougies valent NaN.
	"""
	future_close = df["close"].shift(-horizon)
	ret = (future_close - df["close"]) / df["close"]
	valid = _contiguous_horizon_mask(df, horizon=horizon, interval=interval)
	ret = ret.where(valid, np.nan)
	return ret


def compute_atr_normalized_returns(df: pd.DataFrame, horizon: int = 3, interval: str = INTERVAL) -> pd.Series:
	"""
	Rendement futur exprimé en multiples d'ATR_14 : (close[t + horizon] - close[t]) / ATR_14[t].
	Donne la même signification économique à un mouvement en basse et en haute volatilité.
	"""
	atr = _compute_atr_series(df).replace(0.0, np.nan)
	future_close = df["close"].shift(-horizon)
	norm_ret = (future_close - df["close"]) / atr
	valid = _contiguous_horizon_mask(df, horizon=horizon, interval=interval)
	return norm_ret.where(valid, np.nan)


def calibrate_thresholds(train_returns: pd.Series, lower_q: float = 0.28, upper_q: float = 0.72) -> tuple[float, float]:
	"""
	Détermine les seuils (Baisse / Neutre / Hausse) uniquement sur le train set.
	"""
	valid = train_returns.dropna()
	if valid.empty:
		return -0.5, 0.5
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


def compute_triple_barrier_labels(
	df: pd.DataFrame,
	horizon: int = 3,
	atr_mult: float = 1.0,
	interval: str = INTERVAL,
) -> tuple[np.ndarray, np.ndarray]:
	"""
	Méthode de la Triple Barrière (López de Prado) vectorisée :
	- Barrière haute (Take-Profit) : close[t] + atr_mult * ATR_14[t]  -> Classe 2 (Hausse)
	- Barrière basse (Stop-Loss)   : close[t] - atr_mult * ATR_14[t]  -> Classe 0 (Baisse)
	- Barrière verticale (t + horizon) atteinte avant les autres      -> Classe 1 (Neutre)

	Retourne (labels, realized_returns) où realized_returns est le rendement atteint à la sortie de barrière.
	"""
	n = len(df)
	labels = np.ones(n, dtype=np.int64)
	close = df["close"].to_numpy(dtype=np.float64)
	raw_ret = compute_future_returns(df, horizon=horizon, interval=interval).fillna(0.0).to_numpy(dtype=np.float64)
	realized = raw_ret.copy()

	valid = _contiguous_horizon_mask(df, horizon=horizon, interval=interval)
	valid_idx = np.where(valid)[0]
	if len(valid_idx) == 0:
		return labels, realized

	high = df["high"].to_numpy(dtype=np.float64) if "high" in df.columns else close
	low = df["low"].to_numpy(dtype=np.float64) if "low" in df.columns else close
	atr = _compute_atr_series(df).to_numpy(dtype=np.float64); atr = np.where(np.isnan(atr), close * 0.002, atr)
	atr = np.maximum(atr, close * 1e-6)

	# Matrices futures (M, horizon) pour t+1 ... t+horizon
	offsets = np.arange(1, horizon + 1)[None, :]
	future_indices = valid_idx[:, None] + offsets
	H_mat = high[future_indices]
	L_mat = low[future_indices]

	entry = close[valid_idx]
	step_atr = atr_mult * atr[valid_idx]
	upper = entry + step_atr
	lower = entry - step_atr

	hit_up = H_mat >= upper[:, None]
	hit_dn = L_mat <= lower[:, None]

	any_up = hit_up.any(axis=1)
	any_dn = hit_dn.any(axis=1)
	first_up = np.where(any_up, hit_up.argmax(axis=1), horizon + 1)
	first_dn = np.where(any_dn, hit_dn.argmax(axis=1), horizon + 1)

	# Celui qui touche sa barrière EN PREMIER gagne (égalité sur la même bougie -> Neutre 1)
	bull = first_up < first_dn
	bear = first_dn < first_up

	sub_labels = np.ones(len(valid_idx), dtype=np.int64)
	sub_labels[bear] = 0
	sub_labels[bull] = 2
	labels[valid_idx] = sub_labels

	sub_realized = raw_ret[valid_idx].copy()
	sub_realized[bull] = step_atr[bull] / entry[bull]
	sub_realized[bear] = -step_atr[bear] / entry[bear]
	realized[valid_idx] = sub_realized

	return labels, realized


def calibrate_triple_barrier_multiplier(
	df_train: pd.DataFrame,
	horizon: int = 3,
	target_tail_share: float = 0.28,
	interval: str = INTERVAL,
) -> float:
	"""
	Trouve par dichotomie sur le train set le multiplicateur d'ATR (entre 0.2 et 4.0)
	tel que Baisse et Hausse représentent chacune ~`target_tail_share` (ex: 28%) des exemples.
	"""
	valid = _contiguous_horizon_mask(df_train, horizon=horizon, interval=interval)
	if not valid.any():
		return 1.0

	lo_m, hi_m = 0.15, 4.0
	best_m = 1.0
	best_err = float("inf")

	for _ in range(18):
		mid = 0.5 * (lo_m + hi_m)
		lbls, _ = compute_triple_barrier_labels(df_train, horizon=horizon, atr_mult=mid, interval=interval)
		sub = lbls[valid]
		tail_share = 0.5 * (np.mean(sub == 0) + np.mean(sub == 2))
		err = abs(tail_share - target_tail_share)
		if err < best_err:
			best_err = err
			best_m = mid
		if tail_share > target_tail_share:
			lo_m = mid  # trop de signaux -> barrières plus larges
		else:
			hi_m = mid  # trop de neutres -> barrières plus serrées

	return float(round(best_m, 4))


def build_targets(
	df: pd.DataFrame,
	horizon: int = 3,
	mode: str = "triple_barrier",
	thresholds: tuple[float, float] | None = None,
	atr_mult: float | None = None,
	interval: str = INTERVAL,
) -> dict:
	"""
	Point d'entrée unifié pour calculer les labels, seuils et rendements associés.
	Modes supportés :
	- "triple_barrier" : barrières dynamiques ±(atr_mult * ATR_14) + expiration verticale
	- "atr"            : rendement futur normalisé par ATR_14
	- "return"         : rendement futur brut en %
	"""
	valid_mask = _contiguous_horizon_mask(df, horizon=horizon, interval=interval)
	raw_ret = compute_future_returns(df, horizon=horizon, interval=interval)

	if mode == "triple_barrier":
		mult = float(atr_mult) if atr_mult is not None else calibrate_triple_barrier_multiplier(df, horizon=horizon, interval=interval)
		labels, realized = compute_triple_barrier_labels(df, horizon=horizon, atr_mult=mult, interval=interval)
		# Seuils exprimés en multiples d'ATR pour l'affichage et la projection sur les graphiques
		thr = (-mult, mult)
		return {
			"labels": labels,
			"valid_mask": valid_mask,
			"future_returns": raw_ret.to_numpy(dtype=np.float64),
			"barrier_returns": realized,
			"thresholds": thr,
			"barrier_mult": mult,
			"mode": mode,
		}

	if mode == "atr":
		norm_ret = compute_atr_normalized_returns(df, horizon=horizon, interval=interval)
		if thresholds is None:
			if atr_mult is not None:
				thresholds = (-float(atr_mult), float(atr_mult))
			else:
				thresholds = calibrate_thresholds(norm_ret)
		labels = generate_labels(norm_ret, thresholds[0], thresholds[1])
		return {
			"labels": labels,
			"valid_mask": valid_mask,
			"future_returns": raw_ret.to_numpy(dtype=np.float64),
			"barrier_returns": raw_ret.fillna(0.0).to_numpy(dtype=np.float64),
			"thresholds": thresholds,
			"barrier_mult": float(atr_mult) if atr_mult is not None else None,
			"mode": mode,
		}

	if mode == "return":
		if thresholds is None:
			thresholds = calibrate_thresholds(raw_ret)
		labels = generate_labels(raw_ret, thresholds[0], thresholds[1])
		return {
			"labels": labels,
			"valid_mask": valid_mask,
			"future_returns": raw_ret.to_numpy(dtype=np.float64),
			"barrier_returns": raw_ret.fillna(0.0).to_numpy(dtype=np.float64),
			"thresholds": thresholds,
			"barrier_mult": None,
			"mode": mode,
		}

	raise ValueError(f"Mode de cible inconnu : {mode!r} (attendu 'triple_barrier', 'atr' ou 'return').")


def to_one_hot(labels: np.ndarray, num_classes: int = 3) -> np.ndarray:
	"""Convertit un vecteur d'indices de classes (N,) en matrice one-hot (N, num_classes)."""
	one_hot = np.zeros((len(labels), num_classes), dtype=np.float64)
	one_hot[np.arange(len(labels)), labels] = 1.0
	return one_hot