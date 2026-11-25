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
# | Created : 25/11/2026 15:01:46      |
# | Updated : 25/11/2026 15:01:46      |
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
from src.evaluation.reports import evaluate_trading_model
from src.neural_network.losses import get_loss
from src.neural_network.optimizers import Adam, AdamW
from src.preprocessing.dataset import prepare_supervised_datasets
from src.supervised.model import SupervisedMarketModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
	parser = argparse.ArgumentParser(description="Entraîne et évalue le modèle supervisé BTCUSDT.")
	parser.add_argument("--epochs", type=int, default=SUPERVISED_CONFIG["epochs"])
	parser.add_argument("--batch-size", type=int, default=SUPERVISED_CONFIG["batch_size"])
	parser.add_argument("--lr", type=float, default=SUPERVISED_CONFIG["learning_rate"])
	parser.add_argument("--patience", type=int, default=SUPERVISED_CONFIG["patience"])
	parser.add_argument(
		"--loss",
		type=str,
		default="labelSmoothingCrossentropy",
		choices=["categoricalCrossentropy", "labelSmoothingCrossentropy", "focal"],
	)
	parser.add_argument("--weight-decay", type=float, default=0.01, help="Si > 0, utilise AdamW")
	parser.add_argument(
		"--arch",
		type=str,
		default=SUPERVISED_CONFIG.get("architecture", "conv_gru"),
		choices=["mlp", "gru", "conv_gru", "conv"],
		help="Architecture du réseau",
	)
	parser.add_argument("--gru-units", type=int, default=SUPERVISED_CONFIG.get("gru_units", 32))
	parser.add_argument("--conv-filters", type=int, default=SUPERVISED_CONFIG.get("conv_filters", 32))
	parser.add_argument("--conv-kernel", type=int, default=SUPERVISED_CONFIG.get("conv_kernel_size", 3))
	parser.add_argument(
		"--target-mode",
		type=str,
		default=SUPERVISED_CONFIG.get("target_mode", "triple_barrier"),
		choices=["triple_barrier", "atr", "return"],
		help="Normalisation de la cible : triple_barrier, atr ou return",
	)
	parser.add_argument("--atr-mult", type=float, default=None, help="Multiplicateur ATR explicite (sinon calibré sur train)")
	parser.add_argument("--conf-threshold", type=float, default=SUPERVISED_CONFIG.get("confidence_threshold", 0.50))
	parser.add_argument("--hidden", type=str, default=None, help="Couches denses cachées, ex: 32")
	parser.add_argument("--name", type=str, default="supervised_conv_gru", help="Préfixe des fichiers sauvegardés")
	args = parser.parse_args()

	storage = DataStorage()
	raw_df = storage.load_raw(symbol=SYMBOL, interval=INTERVAL)
	logger.info(f"Données brutes chargées : {len(raw_df)} bougies {SYMBOL} ({INTERVAL})")

	horizon = SUPERVISED_CONFIG["prediction_horizon"]
	window_size = SUPERVISED_CONFIG["window_size"]

	data = prepare_supervised_datasets(
		raw_df=raw_df,
		window_size=window_size,
		horizon=horizon,
		target_mode=args.target_mode,
		atr_multiplier=args.atr_mult,
	)

	X_train, y_train_oh = data["X_train"], data["y_train_onehot"]
	X_val, y_val_oh = data["X_val"], data["y_val_onehot"]
	X_test, y_test_oh = data["X_test"], data["y_test_onehot"]
	scaler = data["scaler"]

	n_features = X_train.shape[2]
	logger.info(f"Features={n_features} | Shape entrée={X_train.shape[1:]} | Cible={args.target_mode}")

	for split_name, y_arr in [("Train", data["y_train"]), ("Val", data["y_val"]), ("Test", data["y_test"])]:
		counts = np.bincount(y_arr, minlength=3)
		logger.info(f"Distribution {split_name} (Baisse/Neutre/Hausse) : {counts.tolist()}")

	model = SupervisedMarketModel(
		window_size=window_size,
		n_features=n_features,
		hidden_layers=[int(x) for x in args.hidden.split(",") if x.strip()] if args.hidden is not None else None,
		num_classes=SUPERVISED_CONFIG["num_classes"],
		seed=SUPERVISED_CONFIG["seed"],
		architecture=args.arch,
		gru_units=args.gru_units,
		conv_filters=args.conv_filters,
		conv_kernel_size=args.conv_kernel,
	)
	model.network.mean = scaler.mean_
	model.network.std = scaler.std_
	model.thresholds = data["thresholds"]
	model.target_mode = data["target_mode"]
	model.barrier_mult = data["barrier_mult"]
	model.feature_columns = data["feature_columns"]

	if args.weight_decay > 0.0:
		optimizer = AdamW(model.network.layers, lr=args.lr, weight_decay=args.weight_decay)
		opt_name = f"AdamW(wd={args.weight_decay})"
	else:
		optimizer = Adam(model.network.layers, lr=args.lr)
		opt_name = "Adam"

	logger.info(
		f"Début entraînement | Arch={args.arch} | Opt={opt_name} | lr={args.lr} | loss={args.loss} | "
		f"epochs={args.epochs} | batch_size={args.batch_size}"
	)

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

	# Évaluation hors échantillon : classification + précision sous confiance + mini-backtest avec frais
	loss_fn = get_loss(args.loss)
	test_preds = model.predict_proba(X_test)
	test_loss = loss_fn(test_preds, y_test_oh)

	eval_rep = evaluate_trading_model(
		probs=test_preds,
		y_true=y_test_oh,
		df_split=data["df_test"],
		window_indices=data["idx_test"],
		horizon=horizon,
		conf_threshold=args.conf_threshold,
		barrier_mult=data["barrier_mult"] if args.target_mode == "triple_barrier" else None,
	)

	logger.info("=== ÉVALUATION TEST SET (HORS ÉCHANTILLON) ===")
	logger.info(
		f"test_loss={test_loss:.4f} | test_acc={eval_rep['accuracy']:.4f} | "
		f"macro_f1={eval_rep['macro_f1']:.4f} | brier={eval_rep['confidence_metrics']['brier_score']:.4f}"
	)
	logger.info(f"Matrice de confusion :\n{np.array(eval_rep['confusion_matrix'])}")

	logger.info("--- Précision quand le modèle est confiant ---")
	for b in eval_rep["confidence_metrics"]["buckets"]:
		if b["n_signals"] > 0:
			logger.info(
				f"  Conf >= {b['threshold']*100:4.0f}% | signaux={b['n_signals']:5d} ({b['coverage']*100:5.1f}%) | "
				f"précision={b['precision']*100:5.1f}% | dir_win={b['directional_win_rate']*100:5.1f}% | "
				f"gain_brut={b['avg_gross_return_pct']:+.4f}%"
			)

	bt = eval_rep["backtest"]
	best_bt = eval_rep["best_threshold_backtest"]
	logger.info(
		f"--- Mini-Backtest (avec frais) @ conf >= {bt['conf_threshold']*100:.0f}% ---\n"
		f"  Trades={bt['n_trades']} (L:{bt['long_trades']}/S:{bt['short_trades']}) | WinRate={bt['win_rate']*100:.1f}% | "
		f"NetPnL={bt['total_return_pct']:+.2f}% | PF={bt['profit_factor']:.2f} | MaxDD={bt['max_drawdown_pct']:.2f}% | Sharpe={bt['sharpe_ratio']:.2f}"
	)
	logger.info(
		f"--- Meilleur seuil sur Test @ conf >= {best_bt['conf_threshold']*100:.0f}% ---\n"
		f"  Trades={best_bt['n_trades']} | WinRate={best_bt['win_rate']*100:.1f}% | "
		f"NetPnL={best_bt['total_return_pct']:+.2f}% | PF={best_bt['profit_factor']:.2f} | Sharpe={best_bt['sharpe_ratio']:.2f}"
	)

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
			"architecture": args.arch,
			"gru_units": args.gru_units,
			"conv_filters": args.conv_filters,
			"conv_kernel_size": args.conv_kernel,
			"target_mode": args.target_mode,
			"barrier_mult": data["barrier_mult"],
			"hidden_layers": model.hidden_layers,
		},
		"test_start": int(data["ts_test"][0]) if len(data["ts_test"]) else None,
		"thresholds": data["thresholds"],
		"feature_columns": data["feature_columns"],
		"best_epoch": best_ep,
		"test_metrics": {
			"loss": test_loss,
			**eval_rep,
		},
		"history": history,
	}
	with open(report_path, "w", encoding="utf-8") as f:
		json.dump(report, f, indent=4)

	logger.info(f"Modèle sauvegardé : {model_path}")


if __name__ == "__main__":
	main()
