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
# | File    : reports.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:01:17      |
# | Updated : 25/11/2026 15:01:17      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from src.evaluation.backtester import run_mini_backtest, sweep_confidence_thresholds
from src.evaluation.metrics import compute_confidence_metrics
from src.neural_network.losses import compute_accuracy, macro_precision_recall_f1


def evaluate_trading_model(
	probs: np.ndarray,
	y_true: np.ndarray,
	df_split,
	window_indices: np.ndarray,
	horizon: int = 3,
	conf_threshold: float = 0.50,
	barrier_mult: float | None = None,
) -> dict:
	"""
	Évaluation complète hors échantillon :
	1. Métriques de classification classiques (Accuracy, Macro F1, matrice de confusion)
	2. Métriques filtrées par confiance (Précision quand confiant, Brier, ECE)
	3. Mini-backtest avec frais & slippage + recherche du seuil optimal
	"""
	true_cls = np.argmax(y_true, axis=1) if y_true.ndim == 2 else np.asarray(y_true, dtype=np.int64)
	pred_cls = np.argmax(probs, axis=1)

	cm = np.zeros((3, 3), dtype=int)
	for t, p in zip(true_cls, pred_cls):
		cm[t, p] += 1

	acc = compute_accuracy(probs, true_cls)
	p, r, f1 = macro_precision_recall_f1(probs, true_cls)

	# Aligne les séries de prix du DataFrame à partir du premier index de fenêtre
	if len(window_indices) > 0:
		start_row = int(window_indices[0])
		sub_df = df_split.iloc[start_row:].reset_index(drop=True)
		rel_indices = window_indices - start_row

		# Vérifie si les fenêtres sont contiguës (1 par bougie) ou sous-échantillonnées
		close_arr = sub_df["close"].to_numpy(dtype=np.float64)
		high_arr = sub_df["high"].to_numpy(dtype=np.float64) if "high" in sub_df.columns else None
		low_arr = sub_df["low"].to_numpy(dtype=np.float64) if "low" in sub_df.columns else None
		atr_arr = sub_df["ATR_14"].to_numpy(dtype=np.float64) if "ATR_14" in sub_df.columns else None
		ts_arr = sub_df["timestamp"].to_numpy(dtype=np.int64) if "timestamp" in sub_df.columns else None

		# Rendements futurs réels alignés sur chaque fenêtre
		valid_h = rel_indices + horizon < len(close_arr)
		fut_ret = np.full(len(probs), np.nan, dtype=np.float64)
		fut_ret[valid_h] = (close_arr[rel_indices[valid_h] + horizon] - close_arr[rel_indices[valid_h]]) / close_arr[rel_indices[valid_h]]

		# Reconstruit un tableau de probs aligné bougie par bougie pour le simulateur séquentiel
		n_bars = len(close_arr)
		aligned_probs = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (n_bars, 1))
		aligned_probs[rel_indices] = probs

		bt = run_mini_backtest(
			probs=aligned_probs,
			close_prices=close_arr,
			horizon=horizon,
			conf_threshold=conf_threshold,
			high_prices=high_arr,
			low_prices=low_arr,
			atr_values=atr_arr,
			barrier_mult=barrier_mult,
			timestamps=ts_arr,
		)
		sweep = sweep_confidence_thresholds(
			probs=aligned_probs,
			close_prices=close_arr,
			horizon=horizon,
			high_prices=high_arr,
			low_prices=low_arr,
			atr_values=atr_arr,
			barrier_mult=barrier_mult,
			timestamps=ts_arr,
		)
	else:
		fut_ret = None
		bt = run_mini_backtest(np.empty((0, 3)), np.empty(0), horizon=horizon, conf_threshold=conf_threshold)
		sweep = {"sweep": [], "best": bt}

	conf_metrics = compute_confidence_metrics(probs, true_cls, future_returns=fut_ret)

	return {
		"accuracy": float(acc),
		"macro_precision": float(p),
		"macro_recall": float(r),
		"macro_f1": float(f1),
		"confusion_matrix": cm.tolist(),
		"confidence_metrics": conf_metrics,
		"backtest": bt,
		"threshold_sweep": sweep["sweep"],
		"best_threshold_backtest": sweep["best"],
	}
