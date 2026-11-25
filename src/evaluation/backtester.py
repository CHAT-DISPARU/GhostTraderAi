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
# | File    : backtester.py            |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:01:05      |
# | Updated : 25/11/2026 15:01:05      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from config.simulator import SIMULATOR_CONFIG


def run_mini_backtest(
	probs: np.ndarray,
	close_prices: np.ndarray,
	horizon: int = 3,
	conf_threshold: float = 0.50,
	taker_fee: float = SIMULATOR_CONFIG["taker_fee"],
	slippage: float = SIMULATOR_CONFIG["slippage"],
	leverage: float = float(SIMULATOR_CONFIG["leverage"]),
	position_size_pct: float = SIMULATOR_CONFIG["position_size_pct"],
	initial_balance: float = SIMULATOR_CONFIG["initial_balance"],
	high_prices: np.ndarray | None = None,
	low_prices: np.ndarray | None = None,
	atr_values: np.ndarray | None = None,
	barrier_mult: float | None = None,
	timestamps: np.ndarray | None = None,
	max_equity_points: int = 200,
) -> dict:
	"""
	Mini-backtest chronologique réaliste avec frais de transaction et slippage :
	- Entre en position Long (classe 2) ou Short (classe 0) uniquement si P >= conf_threshold.
	- Une seule position ouverte à la fois (pas de chevauchement irréaliste).
	- Si `barrier_mult`, `high_prices`, `low_prices` et `atr_values` sont fournis, applique
	  les ordres Take-Profit / Stop-Loss exacts à ±(barrier_mult * ATR) jusqu'à `horizon` bougies.
	- Applique les frais + slippage à l'ouverture ET à la clôture.
	"""
	n = len(probs)
	if n == 0 or len(close_prices) < n:
		return {
			"conf_threshold": float(conf_threshold),
			"n_trades": 0,
			"long_trades": 0,
			"short_trades": 0,
			"win_rate": 0.0,
			"total_return_pct": 0.0,
			"final_balance": float(initial_balance),
			"avg_net_return_pct": 0.0,
			"avg_gross_return_pct": 0.0,
			"total_fees_pct": 0.0,
			"profit_factor": 0.0,
			"max_drawdown_pct": 0.0,
			"sharpe_ratio": 0.0,
			"profitable": False,
			"equity_curve": [float(initial_balance)],
		}

	pred_cls = np.argmax(probs, axis=1)
	max_prob = np.max(probs, axis=1)
	one_way_cost = float(taker_fee + slippage)

	use_barriers = (
		barrier_mult is not None
		and barrier_mult > 0
		and high_prices is not None
		and low_prices is not None
		and atr_values is not None
	)

	equity = float(initial_balance)
	peak_equity = equity
	max_dd = 0.0
	equity_trace = [equity]

	net_returns: list[float] = []
	gross_returns: list[float] = []
	long_trades = 0
	short_trades = 0
	total_fees_paid = 0.0

	max_idx = len(close_prices) - 1
	i = 0
	while i < n and i + 1 <= max_idx:
		cls = int(pred_cls[i])
		conf = float(max_prob[i])

		if cls == 1 or conf < conf_threshold:
			i += 1
			continue

		side = 1.0 if cls == 2 else -1.0  # +1 Long, -1 Short
		entry_price = float(close_prices[i])
		if entry_price <= 0.0:
			i += 1
			continue

		end_bar = min(i + horizon, max_idx)
		exit_bar = end_bar
		exit_price = float(close_prices[end_bar])

		if use_barriers:
			atr_i = max(float(atr_values[i]), entry_price * 1e-6)
			dist = float(barrier_mult) * atr_i
			tp_price = entry_price + side * dist
			sl_price = entry_price - side * dist

			for b in range(i + 1, end_bar + 1):
				hi_b = float(high_prices[b])
				lo_b = float(low_prices[b])
				if side > 0:
					hit_sl = lo_b <= sl_price
					hit_tp = hi_b >= tp_price
				else:
					hit_sl = hi_b >= sl_price
					hit_tp = lo_b <= tp_price

				if hit_sl and hit_tp:
					# En cas de mèche touchant SL et TP sur la même bougie 5m, prudence -> SL
					exit_price = sl_price
					exit_bar = b
					break
				if hit_sl:
					exit_price = sl_price
					exit_bar = b
					break
				if hit_tp:
					exit_price = tp_price
					exit_bar = b
					break

		gross_ret = side * (exit_price - entry_price) / entry_price
		# Coût aller-retour (entrée + sortie)
		roundtrip_cost = one_way_cost * (1.0 + (exit_price / entry_price))
		net_ret = gross_ret - roundtrip_cost

		if side > 0:
			long_trades += 1
		else:
			short_trades += 1

		gross_returns.append(gross_ret)
		net_returns.append(net_ret)
		total_fees_paid += roundtrip_cost

		pnl_factor = 1.0 + position_size_pct * leverage * net_ret
		equity = max(0.0, equity * pnl_factor)
		peak_equity = max(peak_equity, equity)
		if peak_equity > 0.0:
			dd = (peak_equity - equity) / peak_equity
			max_dd = max(max_dd, dd)

		equity_trace.append(equity)
		# Avance jusqu'à la clôture du trade (pas de chevauchement)
		i = max(i + 1, exit_bar)

	n_trades = len(net_returns)
	if n_trades == 0:
		return {
			"conf_threshold": float(conf_threshold),
			"n_trades": 0,
			"long_trades": 0,
			"short_trades": 0,
			"win_rate": 0.0,
			"total_return_pct": 0.0,
			"final_balance": float(initial_balance),
			"avg_net_return_pct": 0.0,
			"avg_gross_return_pct": 0.0,
			"total_fees_pct": 0.0,
			"profit_factor": 0.0,
			"max_drawdown_pct": 0.0,
			"sharpe_ratio": 0.0,
			"profitable": False,
			"equity_curve": [float(initial_balance)],
		}

	net_arr = np.asarray(net_returns, dtype=np.float64)
	gross_arr = np.asarray(gross_returns, dtype=np.float64)
	wins = net_arr[net_arr > 0.0]
	losses = net_arr[net_arr < 0.0]

	gross_profit = float(np.sum(wins)) if len(wins) else 0.0
	gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
	profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_profit > 0 else 0.0)

	std_ret = float(np.std(net_arr, ddof=1)) if n_trades > 1 else 0.0
	# Estimation du nombre de trades annualisés sur la durée couverte
	if timestamps is not None and len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
		years = max((timestamps[-1] - timestamps[0]) / (365.25 * 24 * 3600 * 1000.0), 1e-4)
		trades_per_year = n_trades / years
	else:
		trades_per_year = min(n_trades * 12.0, 365.0 * 24.0)
	sharpe = (float(np.mean(net_arr)) / std_ret * np.sqrt(trades_per_year)) if std_ret > 1e-12 else 0.0

	if len(equity_trace) > max_equity_points:
		step_idx = np.linspace(0, len(equity_trace) - 1, max_equity_points).astype(int)
		sampled_curve = [float(equity_trace[k]) for k in step_idx]
	else:
		sampled_curve = [float(v) for v in equity_trace]

	total_return_pct = (equity / initial_balance - 1.0) * 100.0
	return {
		"conf_threshold": float(conf_threshold),
		"n_trades": int(n_trades),
		"long_trades": int(long_trades),
		"short_trades": int(short_trades),
		"win_rate": float(np.mean(net_arr > 0.0)),
		"total_return_pct": float(total_return_pct),
		"final_balance": float(equity),
		"avg_net_return_pct": float(np.mean(net_arr) * 100.0),
		"avg_gross_return_pct": float(np.mean(gross_arr) * 100.0),
		"total_fees_pct": float(total_fees_paid * 100.0),
		"profit_factor": float(profit_factor),
		"max_drawdown_pct": float(max_dd * 100.0),
		"sharpe_ratio": float(sharpe),
		"profitable": bool(total_return_pct > 0.0 and n_trades >= 10),
		"equity_curve": sampled_curve,
	}


def sweep_confidence_thresholds(
	probs: np.ndarray,
	close_prices: np.ndarray,
	horizon: int = 3,
	thresholds: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
	**backtest_kwargs,
) -> dict:
	"""
	Teste plusieurs seuils de confiance et identifie le meilleur seuil rentable (avec >= 15 trades).
	"""
	results = []
	for thr in thresholds:
		res = run_mini_backtest(probs=probs, close_prices=close_prices, horizon=horizon, conf_threshold=thr, **backtest_kwargs)
		results.append({k: v for k, v in res.items() if k != "equity_curve"})

	candidates = [r for r in results if r["n_trades"] >= 15] or [r for r in results if r["n_trades"] > 0]
	best = max(candidates, key=lambda r: (r["total_return_pct"], r["sharpe_ratio"])) if candidates else results[0]
	return {"sweep": results, "best": best}
