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
# | File    : run_backtest.py          |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:01:55      |
# | Updated : 25/11/2026 15:01:55      |
# | END HEADER                         |
# +------------------------------------+

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

from config.data import SYMBOL, INTERVAL
from config.model import SUPERVISED_CONFIG, SUPERVISED_MODELS_DIR
from src.data.storage import DataStorage
from src.evaluation.reports import evaluate_trading_model
from src.preprocessing.dataset import prepare_supervised_datasets
from src.supervised.model import SupervisedMarketModel


def main() -> None:
	parser = argparse.ArgumentParser(description="Évalue un modèle supervisé sauvegardé (confiance + mini-backtest avec frais).")
	parser.add_argument("--model", type=str, default="supervised_conv_gru", help="Nom du modèle dans models/supervised/")
	parser.add_argument("--symbol", type=str, default=SYMBOL)
	parser.add_argument("--interval", type=str, default=INTERVAL)
	parser.add_argument("--conf-threshold", type=float, default=SUPERVISED_CONFIG.get("confidence_threshold", 0.50))
	args = parser.parse_args()

	model_path = SUPERVISED_MODELS_DIR / f"{args.model}.npy"
	if not model_path.exists():
		raise FileNotFoundError(f"Modèle introuvable : {model_path}")

	model = SupervisedMarketModel.load(model_path)
	rep_path = SUPERVISED_MODELS_DIR / f"{args.model}_report.json"
	cfg = json.loads(rep_path.read_text(encoding="utf-8")).get("config", {}) if rep_path.exists() else {}

	horizon = int(cfg.get("prediction_horizon", cfg.get("horizon", SUPERVISED_CONFIG["prediction_horizon"])))
	target_mode = getattr(model, "target_mode", cfg.get("target_mode", "triple_barrier"))
	barrier_mult = getattr(model, "barrier_mult", cfg.get("barrier_mult"))

	raw_df = DataStorage().load_raw(symbol=args.symbol, interval=args.interval)
	data = prepare_supervised_datasets(
		raw_df=raw_df,
		window_size=model.window_size,
		horizon=horizon,
		interval=args.interval,
		target_mode=target_mode,
		atr_multiplier=barrier_mult,
	)

	probs = model.predict_proba(data["X_test"])
	report = evaluate_trading_model(
		probs=probs,
		y_true=data["y_test_onehot"],
		df_split=data["df_test"],
		window_indices=data["idx_test"],
		horizon=horizon,
		conf_threshold=args.conf_threshold,
		barrier_mult=data["barrier_mult"] if target_mode == "triple_barrier" else None,
	)

	print(f"\n=== RAPPORT ÉVALUATION & MINI-BACKTEST : {args.model} ({model.architecture.upper()}) ===")
	print(f"Accuracy globale : {report['accuracy']*100:.2f}% | Macro F1 : {report['macro_f1']:.3f} | Brier : {report['confidence_metrics']['brier_score']:.4f}")
	print("\nPrécision selon la confiance :")
	for b in report["confidence_metrics"]["buckets"]:
		if b["n_signals"] > 0:
			print(
				f"  Conf >= {b['threshold']*100:4.0f}% -> {b['n_signals']:5d} signaux ({b['coverage']*100:5.1f}%) | "
				f"Précision={b['precision']*100:5.1f}% | DirWin={b['directional_win_rate']*100:5.1f}% | "
				f"Brut={b['avg_gross_return_pct']:+.4f}%"
			)

	print("\nMini-Backtest avec frais (balayage des seuils) :")
	for r in report["threshold_sweep"]:
		print(
			f"  Seuil {r['conf_threshold']*100:4.0f}% -> {r['n_trades']:4d} trades | WinRate={r['win_rate']*100:5.1f}% | "
			f"NetPnL={r['total_return_pct']:+7.2f}% | Frais={r['total_fees_pct']:5.2f}% | "
			f"PF={r['profit_factor']:4.2f} | MaxDD={r['max_drawdown_pct']:5.2f}% | Sharpe={r['sharpe_ratio']:+5.2f}"
		)


if __name__ == "__main__":
	main()
