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
# | File    : losses.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:45:19      |
# | Updated : 24/11/2026 12:45:19      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np


def categorical_cross_entropy(y_pred: np.ndarray, y_true: np.ndarray, epsilon: float = 1e-15) -> float:
	"""Cross-entropy multi-classes sur sortie softmax et cibles one-hot (N, C)."""
	y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
	return float(-np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1)))


def label_smoothing_cross_entropy(
	y_pred: np.ndarray, y_true: np.ndarray, smoothing: float = 0.1, epsilon: float = 1e-15
) -> float:
	"""Adoucit les labels one-hot pour éviter l'excès de confiance sur le bruit de marché."""
	num_classes = y_true.shape[1]
	y_smooth = y_true * (1.0 - smoothing) + (smoothing / num_classes)
	y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
	return float(-np.mean(np.sum(y_smooth * np.log(y_pred_clipped), axis=1)))


def focal_loss(
	y_pred: np.ndarray, y_true: np.ndarray, gamma: float = 2.0, epsilon: float = 1e-15
) -> float:
	"""Focal Loss : pénalise surtout les exemples difficiles mal classés."""
	y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
	modulating_factor = (1.0 - y_pred_clipped) ** gamma
	return float(-np.mean(np.sum(y_true * modulating_factor * np.log(y_pred_clipped), axis=1)))


def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
	"""Mean Squared Error (0.5 * mean(sum((y_pred - y_true)^2)))."""
	return float(0.5 * np.mean(np.sum((y_pred - y_true) ** 2, axis=-1)))


def huber_loss(y_pred: np.ndarray, y_true: np.ndarray, delta: float = 1.0) -> float:
	"""Smooth L1 / Huber Loss : quadratique près de 0, linéaire au-delà de delta (idéal DQN)."""
	error = y_pred - y_true
	abs_error = np.abs(error)
	quadratic = np.minimum(abs_error, delta)
	linear = abs_error - quadratic
	loss_per_elem = 0.5 * (quadratic ** 2) + delta * linear
	return float(np.mean(np.sum(loss_per_elem, axis=-1)))


def huber_gradient(y_pred: np.ndarray, y_true: np.ndarray, delta: float = 1.0) -> np.ndarray:
	"""Dérivée exacte de huber_loss par rapport à y_pred (bornée entre -delta et +delta)."""
	error = y_pred - y_true
	return np.clip(error, -delta, delta)


LOSSES = {
	"categoricalCrossentropy": categorical_cross_entropy,
	"labelSmoothingCrossentropy": label_smoothing_cross_entropy,
	"focal": focal_loss,
	"mse": mse_loss,
	"huber": huber_loss,
}


def get_loss(name: str):
	try:
		return LOSSES[name]
	except KeyError:
		raise ValueError(f"Unknown loss '{name}'. Expected one of: {', '.join(LOSSES)}")


def compute_accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
	pred_labels = np.argmax(y_pred, axis=1)
	true_labels = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true
	return float(np.mean(pred_labels == true_labels))


def macro_precision_recall_f1(y_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float, float]:
	"""Calcule la précision, le rappel et le F1 moyennés (macro) sur toutes les classes."""
	pred_labels = np.argmax(y_pred, axis=1)
	true_labels = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true
	num_classes = y_pred.shape[1]

	precisions, recalls, f1s = [], [], []
	for cls_idx in range(num_classes):
		tp = int(np.sum((pred_labels == cls_idx) & (true_labels == cls_idx)))
		fp = int(np.sum((pred_labels == cls_idx) & (true_labels != cls_idx)))
		fn = int(np.sum((pred_labels != cls_idx) & (true_labels == cls_idx)))

		p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
		r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
		f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

		precisions.append(p)
		recalls.append(r)
		f1s.append(f1)

	return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))
