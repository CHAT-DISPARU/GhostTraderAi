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
# | File    : metrics.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:00:57      |
# | Updated : 25/11/2026 15:00:57      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
	"""Score de Brier multi-classe (plus proche de 0 = probabilités mieux calibrées)."""
	n, c = probs.shape
	y_oh = y_true if y_true.ndim == 2 else np.eye(c)[y_true]
	return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
	"""Expected Calibration Error : écart moyen entre confiance prédite et précision réelle."""
	true_cls = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true
	pred_cls = np.argmax(probs, axis=1)
	conf = np.max(probs, axis=1)
	correct = (pred_cls == true_cls).astype(np.float64)

	bins = np.linspace(0.0, 1.0, n_bins + 1)
	ece = 0.0
	n = len(conf)
	for b in range(n_bins):
		lo, hi = bins[b], bins[b + 1]
		mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
		if np.any(mask):
			ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
	return float(ece)


def compute_confidence_metrics(
	probs: np.ndarray,
	y_true: np.ndarray,
	future_returns: np.ndarray | None = None,
	thresholds: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
) -> dict:
	"""
	Mesure la vraie qualité utile en trading :
	- Précision et couverture uniquement quand le modèle prend un signal directionnel (Hausse ou Baisse)
	  avec une probabilité >= seuil de confiance.
	- Win-rate directionnel (sens du mouvement réel > 0 pour Hausse, < 0 pour Baisse).
	- Rendement brut moyen par signal (avant frais).
	"""
	true_cls = np.argmax(y_true, axis=1) if y_true.ndim == 2 else np.asarray(y_true, dtype=np.int64)
	pred_cls = np.argmax(probs, axis=1)
	max_prob = np.max(probs, axis=1)
	n_total = len(true_cls)

	is_directional = pred_cls != 1  # 0 = Baisse, 2 = Hausse
	direction_sign = np.where(pred_cls == 2, 1.0, np.where(pred_cls == 0, -1.0, 0.0))

	buckets = []
	for thr in thresholds:
		mask = is_directional & (max_prob >= thr)
		n_sig = int(np.sum(mask))
		if n_sig == 0:
			buckets.append({
				"threshold": float(thr),
				"n_signals": 0,
				"coverage": 0.0,
				"precision": None,
				"directional_win_rate": None,
				"avg_gross_return_pct": None,
			})
			continue

		exact_prec = float(np.mean(true_cls[mask] == pred_cls[mask]))
		dir_wr = None
		avg_ret_pct = None
		if future_returns is not None and len(future_returns) == n_total:
			valid_r = np.isfinite(future_returns[mask])
			if np.any(valid_r):
				signed_r = direction_sign[mask][valid_r] * future_returns[mask][valid_r]
				dir_wr = float(np.mean(signed_r > 0.0))
				avg_ret_pct = float(np.mean(signed_r) * 100.0)

		buckets.append({
			"threshold": float(thr),
			"n_signals": n_sig,
			"coverage": float(n_sig / max(n_total, 1)),
			"precision": exact_prec,
			"directional_win_rate": dir_wr,
			"avg_gross_return_pct": avg_ret_pct,
		})

	return {
		"brier_score": compute_brier_score(probs, true_cls),
		"ece": compute_ece(probs, true_cls),
		"total_samples": int(n_total),
		"directional_signals_all": int(np.sum(is_directional)),
		"buckets": buckets,
	}
