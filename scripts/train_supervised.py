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
# | File    : train_supervised.py      |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 14:45:14      |
# | Updated : 24/11/2026 14:45:14      |
# | END HEADER                         |
# +------------------------------------+

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

from config.data import SYMBOL, INTERVAL
from config.model import SUPERVISED_CONFIG, SUPERVISED_MODELS_DIR
from src.data.storage import DataStorage
from src.neural_network.losses import compute_accuracy, get_loss, macro_precision_recall_f1
from src.neural_network.optimizers import Adam, AdamW
from src.preprocessing.dataset import prepare_supervised_datasets
from src.supervised.model import SupervisedMarketModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_confusion_matrix(y_pred: np.ndarray, y_true: np.ndarray, num_classes: int = 3) -> np.ndarray:
	pred_cls = np.argmax(y_pred, axis=1)
	true_cls = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true
	cm = np.zeros((num_classes, num_classes), dtype=np.int64)
	for t, p in zip(true_cls, pred_cls):
		cm[t, p] += 1
	return cm


def main() -> None:
	parser = argparse.ArgumentParser(description="Entraîne le modèle supervisé BTCUSDT (Phase 05).")
	parser.add_argument("--epochs", type=int, default=SUPERVISED_CONFIG["epochs"])
	parser.add_argument("--batch-size", type=int, default=SUPERVISED_CONFIG["batch_size"])
	parser.add_argument("--lr", type=float, default=SUPERVISED_CONFIG["learning_rate"])
	parser.add_argument("--patience", type=int, default=SUPERVISED_CONFIG["patience"])
	parser.add_argument("--loss", type=str, default="categoricalCrossentropy",
						choices=["categoricalCrossentropy", "labelSmoothingCrossentropy", "focal"])
	parser.add_argument("--weight-decay", type=float, default=0.0, help="Si > 0, utilise AdamW")
	parser.add_argument("--name", type=str, default="supervised_mlp", help="Préfixe des fichiers sauvegardés")
	args = parser.parse_args()

	#chargement donne brut
	storage = DataStorage()
	raw_df = storage.load_raw(symbol=SYMBOL, interval=INTERVAL)
	logger.info(f"Données brutes chargées : {len(raw_df)} bougies {SYMBOL} ({INTERVAL})")

	#Train / Val / Test
	data = prepare_supervised_datasets(
		raw_df=raw_df,
		window_size=SUPERVISED_CONFIG["window_size"],
		horizon=SUPERVISED_CONFIG["prediction_horizon"],
	)

	X_train, y_train_oh = data["X_train"], data["y_train_onehot"]
	X_val, y_val_oh = data["X_val"], data["y_val_onehot"]
	X_test, y_test_oh = data["X_test"], data["y_test_onehot"]
	scaler = data["scaler"]

	n_features = X_train.shape[2]
	logger.info(f"Nombre de features détectées : {n_features} | Shape entrée : {X_train.shape[1:]}")

	#distribution classwe verif equilibre
	for split_name, y_arr in [("Train", data["y_train"]), ("Val", data["y_val"]), ("Test", data["y_test"])]:
		counts = np.bincount(y_arr, minlength=3)
		logger.info(f"Distribution {split_name} (Baisse/Neutre/Hausse) : {counts.tolist()}")

	#init modele et optimiseur
	model = SupervisedMarketModel(
		window_size=SUPERVISED_CONFIG["window_size"],
		n_features=n_features,
		hidden_layers=SUPERVISED_CONFIG["hidden_layers"],
		num_classes=SUPERVISED_CONFIG["num_classes"],
		seed=SUPERVISED_CONFIG["seed"],
	)
	model.network.mean = scaler.mean_
	model.network.std = scaler.std_
	model.thresholds = data["thresholds"]
	model.feature_columns = data["feature_columns"]

	if args.weight_decay > 0.0:
		optimizer = AdamW(model.network.layers, lr=args.lr, weight_decay=args.weight_decay)
		opt_name = f"AdamW(wd={args.weight_decay})"
	else:
		optimizer = Adam(model.network.layers, lr=args.lr)
		opt_name = "Adam"

	logger.info(
		f"Début entraînement | Optimiseur={opt_name} | lr={args.lr} | loss={args.loss} | "
		f"epochs={args.epochs} | batch_size={args.batch_size} | patience={args.patience}"
	)

	#train
	history = model.fit(
		X_train=X_train,
		y_train_onehot=y_train_oh,
		X_val=X_val,
		y_val_onehot=y_val_oh,
		optimizer=optimizer,
		epochs=args.epochs,
		batch_size=args.batch_size,
		patience=args.patience,
		loss=args.loss,
	)

	ran_epochs = len(history["loss"])
	best_ep = history.get("best_epoch") or ran_epochs
	idx = best_ep - 1
	logger.info(
		f"Entraînement terminé ({ran_epochs} epochs, meilleur epoch={best_ep}) | "
		f"val_loss={history['val_loss'][idx]:.4f} | val_acc={history['val_acc'][idx]:.4f} | "
		f"val_f1={history['val_f1'][idx]:.4f}"
	)

	#eval final hors echantillions
	loss_fn = get_loss(args.loss)
	test_preds = model.predict_proba(X_test)
	test_loss = loss_fn(test_preds, y_test_oh)
	test_acc = compute_accuracy(test_preds, y_test_oh)
	test_p, test_r, test_f1 = macro_precision_recall_f1(test_preds, y_test_oh)
	cm = compute_confusion_matrix(test_preds, y_test_oh)

	logger.info("=== ÉVALUATION TEST SET (HORS ÉCHANTILLON) ===")
	logger.info(
		f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f} | "
		f"precision={test_p:.4f} | recall={test_r:.4f} | macro_f1={test_f1:.4f}"
	)
	logger.info(f"Matrice de confusion (lignes=vrai [0,1,2], cols=prédit [0,1,2]) :\n{cm}")

	#sauvegarde reproductible des artefact
	SUPERVISED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
	model_path = SUPERVISED_MODELS_DIR / f"{args.name}.npy"
	scaler_path = SUPERVISED_MODELS_DIR / f"{args.name}_scaler.json"
	report_path = SUPERVISED_MODELS_DIR / f"{args.name}_report.json"

	model.save(model_path)
	scaler.save(scaler_path)

	report = {
		"timestamp_utc": datetime.now(timezone.utc).isoformat(),
		"config": {
			**SUPERVISED_CONFIG,
			"learning_rate": args.lr,
			"batch_size": args.batch_size,
			"epochs": args.epochs,
			"patience": args.patience,
			"loss": args.loss,
			"optimizer": opt_name,
		},
		"thresholds": {"bearish_max": data["thresholds"][0], "bullish_min": data["thresholds"][1]},
		"feature_columns": data["feature_columns"],
		"best_epoch": best_ep,
		"test_metrics": {
			"loss": test_loss,
			"accuracy": test_acc,
			"macro_precision": test_p,
			"macro_recall": test_r,
			"macro_f1": test_f1,
			"confusion_matrix": cm.tolist(),
		},
		"history": history,
	}
	with open(report_path, "w", encoding="utf-8") as f:
		json.dump(report, f, indent=4)

	logger.info(f"Modèle sauvegardé : {model_path}")
	logger.info(f"Scaler sauvegardé : {scaler_path}")
	logger.info(f"Rapport sauvegardé : {report_path}")


if __name__ == "__main__":
	main()