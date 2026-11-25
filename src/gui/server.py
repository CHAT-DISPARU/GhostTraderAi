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
# | File    : server.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:02:22      |
# | Updated : 25/11/2026 15:02:22      |
# | END HEADER                         |
# +------------------------------------+

"""Backend local de la GUI web : sert index.html + API JSON."""
import json
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

from config.data import RAW_DATA_DIR
from config.model import SUPERVISED_CONFIG, SUPERVISED_MODELS_DIR
from src.data.historical import INTERVAL_MS, HistoricalDataFetcher
from src.data.storage import DataStorage
from src.evaluation.reports import evaluate_trading_model
from src.neural_network.conv1d import Conv1D
from src.neural_network.gru import GRU
from src.neural_network.losses import get_loss
from src.neural_network.optimizers import SGD, Adam, AdamW, RMSprop
from src.preprocessing.dataset import build_features_dataframe, prepare_supervised_datasets
from src.supervised.labels import build_targets
from src.supervised.model import SupervisedMarketModel

WEB_DIR = Path(__file__).resolve().parent / "web"
LABELS = ["Baisse", "Neutre", "Hausse"]
LOSSES = ["categoricalCrossentropy", "labelSmoothingCrossentropy", "focal"]
ACTIVATIONS = ["relu", "tanh", "sigmoid"]
OPTIMIZERS = ["adam", "adamw", "sgd", "rmsprop"]
ARCHITECTURES = ["mlp", "gru", "conv_gru", "conv"]
TARGET_MODES = ["triple_barrier", "atr", "return"]
_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,60}$")

LOCK = threading.Lock()
S = {
	"model": None,
	"meta": {},
	"train": {"state": "idle", "log": [], "history": {}, "epoch": 0, "epochs": 0},
	"dl": {"state": "idle", "msg": ""},
	"feat": None,
	"prev_w": None,
	"delta": None,
	"stop": False,
}


def _log(msg: str) -> None:
	stamp = datetime.now().strftime("%H:%M:%S")
	with LOCK:
		S["train"]["log"].append(f"{stamp}  {msg}")
		S["train"]["log"] = S["train"]["log"][-300:]


def _clean(o):
	if isinstance(o, dict):
		return {k: _clean(v) for k, v in o.items()}
	if isinstance(o, (list, tuple)):
		return [_clean(v) for v in o]
	if isinstance(o, np.ndarray):
		return _clean(o.tolist())
	if isinstance(o, (np.floating, float)):
		return float(o) if np.isfinite(o) else None
	if isinstance(o, np.integer):
		return int(o)
	return o


def list_datasets() -> list[dict]:
	out = []
	for meta in sorted(Path(RAW_DATA_DIR).glob("*_raw.meta.json")):
		try:
			m = json.loads(meta.read_text(encoding="utf-8"))
			out.append({
				"symbol": m["symbol"],
				"interval": m["interval"],
				"rows": m["row_count"],
				"start": m["start_timestamp"],
				"end": m["end_timestamp"],
				"fetched": m["fetched_at_utc"],
			})
		except Exception:
			continue
	return out


def list_models() -> list[str]:
	d = Path(SUPERVISED_MODELS_DIR)
	return sorted(p.stem for p in d.glob("*.npy")) if d.exists() else []


def load_raw(symbol: str, interval: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
	df = DataStorage().load_raw(symbol=symbol, interval=interval)
	if start:
		df = df[df["timestamp"] >= int(pd.to_datetime(start, utc=True).timestamp() * 1000)]
	if end:
		df = df[df["timestamp"] <= int(pd.to_datetime(end, utc=True).timestamp() * 1000)]
	return df.reset_index(drop=True)


def snapshot(model: SupervisedMarketModel) -> SupervisedMarketModel:
	"""Copie indépendante pour inférence/visualisation pendant que l'entraînement tourne."""
	c = SupervisedMarketModel(
		model.window_size,
		model.n_features,
		model.hidden_layers,
		model.num_classes,
		model.seed,
		model.activation,
		architecture=model.architecture,
		gru_units=model.gru_units,
		conv_filters=getattr(model, "conv_filters", 32),
		conv_kernel_size=getattr(model, "conv_kernel_size", 3),
	)
	for a, b in zip(c.network.layers, model.network.layers):
		a.W, a.b = b.W.copy(), b.b.copy()
	c.network.mean, c.network.std = model.network.mean, model.network.std
	c.thresholds = model.thresholds
	c.target_mode = getattr(model, "target_mode", "return")
	c.barrier_mult = getattr(model, "barrier_mult", None)
	c.feature_columns = model.feature_columns
	return c


def dl_job(symbol: str, interval: str, start: str) -> None:
	S["dl"] = {"state": "running", "msg": f"Téléchargement {symbol} {interval} depuis {start}…"}
	try:
		df = HistoricalDataFetcher().fetch_klines_range(start_date=start, symbol=symbol, interval=interval)
		DataStorage().save_raw(df, symbol=symbol, interval=interval)
		S["dl"] = {"state": "done", "msg": f"{len(df)} bougies sauvegardées."}
	except Exception as e:
		S["dl"] = {"state": "error", "msg": str(e)}


def train_job(cfg: dict) -> None:
	T = S["train"]
	try:
		symbol, interval = cfg["symbol"], cfg["interval"]
		w, h = int(cfg["window"]), int(cfg["horizon"])
		hidden = [int(x) for x in cfg["hidden"]]
		target_mode = cfg.get("target_mode", SUPERVISED_CONFIG.get("target_mode", "triple_barrier"))
		atr_mult_raw = cfg.get("atr_multiplier")
		atr_mult = float(atr_mult_raw) if atr_mult_raw not in (None, "", 0, "0") else None

		raw = load_raw(symbol, interval, cfg.get("start") or None, cfg.get("end") or None)
		_log(f"{len(raw)} bougies {symbol} {interval} chargées")

		data = prepare_supervised_datasets(
			raw,
			window_size=w,
			horizon=h,
			interval=interval,
			target_mode=target_mode,
			atr_multiplier=atr_mult,
		)
		Xtr, Xva, Xte = data["X_train"], data["X_val"], data["X_test"]
		if min(len(Xtr), len(Xva), len(Xte)) == 0:
			raise ValueError("Pas assez de données pour cette fenêtre/horizon (un split est vide).")

		counts = {k: np.bincount(data["y_" + k], minlength=3).tolist() for k in ("train", "val", "test")}
		with LOCK:
			T["data"] = {
				"shapes": {"train": list(Xtr.shape), "val": list(Xva.shape), "test": list(Xte.shape)},
				"classes": counts,
				"thresholds": data["thresholds"],
				"target_mode": target_mode,
				"barrier_mult": data["barrier_mult"],
				"features": data["feature_columns"],
			}
		_log(
			f"Cible [{target_mode}] | seuils={data['thresholds'][0]:.4f}/{data['thresholds'][1]:.4f} | "
			f"train={Xtr.shape} val={Xva.shape} test={Xte.shape}"
		)

		arch = cfg.get("architecture", "conv_gru")
		model = SupervisedMarketModel(
			w,
			Xtr.shape[2],
			hidden,
			3,
			int(cfg["seed"]),
			cfg["activation"],
			architecture=arch,
			gru_units=int(cfg.get("gru_units", 32)),
			conv_filters=int(cfg.get("conv_filters", 32)),
			conv_kernel_size=int(cfg.get("conv_kernel_size", 3)),
		)
		model.network.mean, model.network.std = data["scaler"].mean_, data["scaler"].std_
		model.thresholds = data["thresholds"]
		model.target_mode = target_mode
		model.barrier_mult = data["barrier_mult"]
		model.feature_columns = data["feature_columns"]

		lr, wd = float(cfg["lr"]), float(cfg["weight_decay"])
		L_ = model.network.layers
		opt_name = cfg["optimizer"]
		if opt_name == "adamw":
			opt = AdamW(L_, lr=lr, weight_decay=wd)
		elif opt_name == "sgd":
			opt = SGD(L_, lr=lr, momentum=float(cfg.get("momentum", 0.9)))
		elif opt_name == "rmsprop":
			opt = RMSprop(L_, lr=lr)
		else:
			opt = Adam(L_, lr=lr)

		with LOCK:
			S["model"] = model
			S["meta"] = {
				"symbol": symbol,
				"interval": interval,
				"name": cfg["name"],
				"horizon": h,
				"target_mode": target_mode,
				"barrier_mult": data["barrier_mult"],
				"live": True,
				"test_start": int(data["ts_test"][0]) if len(data["ts_test"]) else None,
			}
			S["prev_w"] = [l.W.copy() for l in model.network.layers]
			S["delta"] = None
			S["feat"] = None
			T.update(history={}, epoch=0, epochs=int(cfg["epochs"]))

		def batch_cb(epoch, batch_number, total_batches):
			progress = 100.0 * batch_number / total_batches
			_log(
				f"epoch {epoch:>3}/{int(cfg['epochs'])} | "
				f"lots {batch_number}/{total_batches} ({progress:.0f}%)"
			)

		def cb(epoch, hist, net):
			prev = S["prev_w"]
			delta = [np.abs(l.W - p).mean(axis=1) for l, p in zip(net.layers, prev)]
			with LOCK:
				S["delta"] = delta
				S["prev_w"] = [l.W.copy() for l in net.layers]
				T["epoch"] = epoch
				T["history"] = {k: list(v) for k, v in hist.items() if isinstance(v, list)}
			_log(
				f"epoch {epoch:>3} | loss={hist['loss'][-1]:.4f} val_loss={hist['val_loss'][-1]:.4f} "
				f"| acc={hist['acc'][-1]:.3f} val_acc={hist['val_acc'][-1]:.3f} val_f1={hist['val_f1'][-1]:.3f}"
			)
			return S["stop"]

		S["stop"] = False
		_log(f"Entraînement | {model.architecture.upper()} | {opt_name} lr={lr} act={cfg['activation']} loss={cfg['loss']} couches={hidden}")
		hist = model.fit(
			Xtr,
			data["y_train_onehot"],
			Xva,
			data["y_val_onehot"],
			opt,
			epochs=int(cfg["epochs"]),
			batch_size=int(cfg["batch"]),
			patience=int(cfg["patience"]),
			loss=cfg["loss"],
			callback=cb,
			batch_callback=batch_cb,
		)

		preds = model.predict_proba(Xte)
		yt = data["y_test_onehot"]
		eval_rep = evaluate_trading_model(
			probs=preds,
			y_true=yt,
			df_split=data["df_test"],
			window_indices=data["idx_test"],
			horizon=h,
			conf_threshold=float(cfg.get("conf_threshold", 0.50)),
			barrier_mult=data["barrier_mult"] if target_mode == "triple_barrier" else None,
		)

		test = {
			"loss": get_loss(cfg["loss"])(preds, yt),
			"acc": eval_rep["accuracy"],
			"precision": eval_rep["macro_precision"],
			"recall": eval_rep["macro_recall"],
			"f1": eval_rep["macro_f1"],
			"cm": eval_rep["confusion_matrix"],
			"baseline": float(max(counts["test"]) / max(sum(counts["test"]), 1)),
			"confidence_metrics": eval_rep["confidence_metrics"],
			"backtest": eval_rep["backtest"],
			"best_threshold_backtest": eval_rep["best_threshold_backtest"],
			"threshold_sweep": eval_rep["threshold_sweep"],
		}
		bt = eval_rep["backtest"]
		_log(
			f"TEST | acc={test['acc']:.3f} f1={test['f1']:.3f} | "
			f"Backtest(conf>={bt['conf_threshold']*100:.0f}%): {bt['n_trades']} trades, "
			f"WinRate={bt['win_rate']*100:.1f}%, NetPnL={bt['total_return_pct']:+.2f}%, Sharpe={bt['sharpe_ratio']:.2f}"
		)

		SUPERVISED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
		name = cfg["name"]
		model.save(SUPERVISED_MODELS_DIR / f"{name}.npy")
		data["scaler"].save(SUPERVISED_MODELS_DIR / f"{name}_scaler.json")
		(SUPERVISED_MODELS_DIR / f"{name}_report.json").write_text(
			json.dumps(
				_clean({
					"timestamp_utc": datetime.now(timezone.utc).isoformat(),
					"config": cfg,
					"test_start": S["meta"].get("test_start"),
					"thresholds": data["thresholds"],
					"target_mode": target_mode,
					"barrier_mult": data["barrier_mult"],
					"feature_columns": data["feature_columns"],
					"best_epoch": hist.get("best_epoch"),
					"test_metrics": test,
					"history": hist,
				}),
				indent=2,
			),
			encoding="utf-8",
		)
		_log(f"Modèle sauvegardé : models/supervised/{name}.npy")
		with LOCK:
			S["meta"]["live"] = False
			S["feat"] = None
			T.update(state="stopped" if S["stop"] else "done", test=test, best_epoch=hist.get("best_epoch"))
	except Exception as e:  # noqa: BLE001
		_log(f"ERREUR : {e}")
		with LOCK:
			T["state"] = "error"
			T["error"] = str(e)


def _features(model: SupervisedMarketModel, symbol: str, interval: str, n: int):
	w = model.window_size
	raw = load_raw(symbol, interval)
	tail = raw.iloc[-(n + w + 120):].reset_index(drop=True)
	key = (symbol, interval, int(tail["timestamp"].iloc[-1]), n, w, id(model.network.mean))
	if S["feat"] and S["feat"][0] == key:
		return S["feat"][1], S["feat"][2], tail
	df = build_features_dataframe(tail, interval=interval)
	X = (df[model.feature_columns].to_numpy(dtype=np.float64) - model.network.mean) / model.network.std
	S["feat"] = (key, df, X)
	return df, X, tail


def _price_thresholds_for_bar(snap: SupervisedMarketModel, df: pd.DataFrame, idx: int) -> tuple[float, float, float]:
	"""Convertit les seuils (en ATR ou %) en seuils relatifs de prix pour la bougie `idx`."""
	lo, hi = snap.thresholds or (-0.001, 0.001)
	mode = getattr(snap, "target_mode", "return")
	if mode in ("atr", "triple_barrier") and "ATR_14_ratio" in df.columns:
		atr_r = float(df["ATR_14_ratio"].iloc[idx])
		lo_pct = lo * atr_r
		hi_pct = hi * atr_r
	else:
		lo_pct, hi_pct = lo, hi
	scale = (abs(lo_pct) + abs(hi_pct)) / 2.0
	return lo_pct, hi_pct, scale


def predict_series(n: int) -> dict:
	model = S["model"]
	if model is None:
		raise ValueError("Aucun modèle chargé : entraîne ou charge un modèle.")
	m = S["meta"]
	snap = snapshot(model)
	df, X, _ = _features(snap, m["symbol"], m["interval"], n)
	w, step = snap.window_size, INTERVAL_MS[m["interval"]]
	ts = df["timestamp"].to_numpy()
	idx = np.array([i for i in range(w - 1, len(df)) if ts[i] - ts[i - w + 1] == (w - 1) * step][-n:], dtype=int)
	probs = np.zeros((0, 3))
	if len(idx):
		wins = np.stack([X[i - w + 1 : i + 1] for i in idx])
		probs = snap.predict_proba(wins)
	_, _, scale = _price_thresholds_for_bar(snap, df, len(df) - 1) if len(df) else (-0.001, 0.001, 0.001)
	return {
		"ts": ts[idx],
		"probs": probs,
		"scale": scale,
		"horizon": int(S["meta"].get("horizon", 3)),
	}


def candles(symbol: str, interval: str, n: int) -> dict:
	df = load_raw(symbol, interval).iloc[-n:]
	return {k: df[col].to_numpy() for k, col in (("t", "timestamp"), ("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume"))}


def _full(snap: SupervisedMarketModel):
	m = S["meta"]
	raw = load_raw(m["symbol"], m["interval"])
	key = (m["symbol"], m["interval"], len(raw), int(raw["timestamp"].iloc[-1]), id(snap.network.mean))
	c = S.get("full")
	if c and c[0] == key:
		return c[1], c[2]
	df = build_features_dataframe(raw, interval=m["interval"])
	X = (df[snap.feature_columns].to_numpy(dtype=np.float64) - snap.network.mean) / snap.network.std
	S["full"] = (key, df, X)
	return df, X


def _positions(df, w: int, h: int, step: int, mode: str, test_start):
	ts = df["timestamp"].to_numpy()
	i = np.arange(w - 1, len(ts) - h)
	i = i[(ts[i] - ts[i - w + 1] == (w - 1) * step) & (ts[i + h] - ts[i] == h * step)]
	ts_test = test_start or (int(ts[int(len(ts) * 0.85)]) if len(ts) else 0)
	return (i[ts[i] >= ts_test] if mode == "test" else i), ts, ts_test


def _ctx():
	model = S["model"]
	if model is None:
		raise ValueError("Aucun modèle : entraîne ou charge un modèle.")
	snap = snapshot(model)
	df, X = _full(snap)
	m = S["meta"]
	return snap, df, X, snap.window_size, int(m.get("horizon", 3)), INTERVAL_MS[m["interval"]], m.get("test_start")


def replay(mode: str, end_ts: int | None) -> dict:
	snap, df, X, w, h, step, test_start = _ctx()
	pool, ts, ts_test = _positions(df, w, h, step, mode, test_start)
	if end_ts is not None:
		hit = np.where(ts == end_ts)[0]
		if not len(hit):
			raise ValueError("Période introuvable.")
		i = int(hit[0])
	else:
		if not len(pool):
			raise ValueError("Aucune période valide (données trop courtes ou trous temporels).")
		i = int(np.random.default_rng().choice(pool))

	probs = snap.predict_proba(X[i - w + 1 : i + 1])[0]
	k = h
	while k < 3 * h and i + k + 1 < len(df) and ts[i + k + 1] - ts[i + k] == step:
		k += 1
	rows = lambda a, b: {
		key: df[col].iloc[a:b].to_numpy()
		for key, col in (("t", "timestamp"), ("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume"))
	}

	target_mode = getattr(snap, "target_mode", "return")
	tgt = build_targets(
		df.iloc[i : i + h + 1].reset_index(drop=True),
		horizon=h,
		mode=target_mode,
		thresholds=snap.thresholds,
		atr_mult=getattr(snap, "barrier_mult", None),
		interval=S["meta"]["interval"],
	)
	true = int(tgt["labels"][0])
	lo_pct, hi_pct, scale = _price_thresholds_for_bar(snap, df, i)
	c0, ch = float(df["close"].iloc[i]), float(df["close"].iloc[i + h])
	ret = ch / c0 - 1.0
	pred = int(np.argmax(probs))

	return {
		"past": rows(i - w + 1, i + 1),
		"future": rows(i + 1, i + k + 1),
		"probs": probs,
		"pred": pred,
		"true": true,
		"correct": pred == true,
		"ret": ret,
		"lo": lo_pct,
		"hi": hi_pct,
		"w": w,
		"h": h,
		"step": step,
		"end_ts": int(ts[i]),
		"scale": scale,
		"in_test": bool(ts[i] >= ts_test),
		"labels": LABELS,
	}


def evaluate(n: int, mode: str) -> dict:
	snap, df, X, w, h, step, test_start = _ctx()
	pool, ts, _ = _positions(df, w, h, step, mode, test_start)
	if len(pool) < 20:
		raise ValueError("Pas assez de périodes valides pour évaluer.")
	sel = np.sort(np.random.default_rng().choice(pool, size=min(n, len(pool)), replace=False))
	probs = snap.predict_proba(np.stack([X[i - w + 1 : i + 1] for i in sel]))

	target_mode = getattr(snap, "target_mode", "return")
	tgt = build_targets(
		df,
		horizon=h,
		mode=target_mode,
		thresholds=snap.thresholds,
		atr_mult=getattr(snap, "barrier_mult", None),
		interval=S["meta"]["interval"],
	)
	true = tgt["labels"][sel]
	pred = probs.argmax(1)

	eval_rep = evaluate_trading_model(
		probs=probs,
		y_true=true,
		df_split=df,
		window_indices=sel,
		horizon=h,
		conf_threshold=0.50,
		barrier_mult=getattr(snap, "barrier_mult", None) if target_mode == "triple_barrier" else None,
	)

	cl = df["close"].to_numpy()
	ret = cl[sel + h] / cl[sel] - 1.0
	conf = probs.max(1)
	buckets = [
		{"thr": t, "n": int((conf >= t).sum()), "acc": float((pred == true)[conf >= t].mean()) if (conf >= t).any() else None}
		for t in (0.40, 0.50, 0.60)
	]
	sig = pred != 1
	return {
		"n": int(len(sel)),
		"acc": float((pred == true).mean()),
		"baseline": float(np.bincount(true, minlength=3).max() / len(sel)),
		"cm": eval_rep["confusion_matrix"],
		"buckets": buckets,
		"dir_acc": float(((ret > 0) == (pred == 2))[sig].mean()) if sig.any() else None,
		"n_signals": int(sig.sum()),
		"mode": mode,
		"backtest": eval_rep["backtest"],
		"best_threshold_backtest": eval_rep["best_threshold_backtest"],
		"confidence_metrics": eval_rep["confidence_metrics"],
	}


# ---------------------------------------------------------------- Cerveau (MLP, GRU, Conv1D -> GRU)
def _layer_label(layer, idx: int, total_layers: int) -> str:
	if isinstance(layer, Conv1D):
		return f"Conv1D (k={layer.kernel_size}, {layer.n_out})"
	if isinstance(layer, GRU):
		return f"GRU ({layer.n_out})"
	if idx == total_layers - 1:
		return "Sortie"
	return f"Cachée {idx + 1} ({layer.n_out})"


def brain(at_ts: int | None) -> dict:
	model = S["model"]
	if model is None:
		raise ValueError("Aucun modèle : entraîne ou charge un modèle.")
	with LOCK:
		snap = snapshot(model)
		delta = S["delta"]

	L = snap.network.layers
	F, w = snap.n_features, snap.window_size
	feats = snap.feature_columns or [f"f{i}" for i in range(F)]

	# Calcul des activations sur la fenêtre sélectionnée
	acts = None
	if S["feat"] is not None or S["meta"]:
		try:
			df, X, _ = _features(snap, S["meta"]["symbol"], S["meta"]["interval"], 300)
			i = len(df) - 1
			if at_ts is not None:
				hit = np.where(df["timestamp"].to_numpy() <= at_ts)[0]
				i = int(hit[-1]) if len(hit) else i
			i = max(i, w - 1)
			x = X[i - w + 1 : i + 1]
			snap.network.forward(x[None])

			acts = [x[-1].tolist()]
			cur_seq = x[None].astype(snap.network.dtype)
			for idx_l, layer in enumerate(L):
				if isinstance(layer, Conv1D):
					cur_seq = layer.forward(cur_seq, training=False)
					acts.append(cur_seq[0, -1].tolist())
					if idx_l + 1 < len(L) and not isinstance(L[idx_l + 1], (GRU, Conv1D)):
						cur_seq = cur_seq[:, -1, :]
				elif isinstance(layer, GRU):
					cur_seq = layer.forward(cur_seq, training=False)
					acts.append(cur_seq[0].tolist())
				else:
					cur_seq = layer.forward(cur_seq)
					acts.append(cur_seq[0].tolist())
		except Exception:
			acts = None

	# Matrices de connexion effectives (n_out, n_in) entre couches successives
	mats = []
	for idx_l, layer in enumerate(L):
		if idx_l == 0 and not isinstance(layer, (GRU, Conv1D)):
			# MLP : W0 de forme (n_out, w * F) agrégé sur le temps
			W0 = layer.W.reshape(layer.n_out, w, F)
			mats.append(W0.sum(axis=1))
		elif isinstance(layer, Conv1D):
			# Conv1D : W de forme (C_out, K * C_in) -> somme sur le noyau K
			Wc = layer.W.reshape(layer.n_out, layer.kernel_size, layer.n_in)
			mats.append(Wc.sum(axis=1))
		elif isinstance(layer, GRU):
			# GRU : W = [Wx (3H, D) | Wh (3H, H)] -> poids candidat Wn_x (lignes 2H:3H, cols :D)
			H = layer.n_out
			D = layer.n_in
			Wn_x = layer.W[2 * H : 3 * H, :D]
			mats.append(Wn_x)
		else:
			mats.append(layer.W)

	sizes = [F] + [l.n_out for l in L]
	show = [list(range(F))]
	for k, l in enumerate(L):
		n = l.n_out
		if n <= 64 or k == len(L) - 1:
			show.append(list(range(n)))
		else:
			imp = np.linalg.norm(mats[k + 1], axis=0)
			show.append(sorted(np.argsort(-imp)[:64].tolist()))

	edges = []
	for k, M in enumerate(mats):
		sub = M[np.ix_(show[k + 1], show[k])]
		top = np.argsort(-np.abs(sub).ravel())[:260]
		mx = float(np.abs(sub).max()) or 1.0
		edges.append([
			[int(show[k][c]), int(show[k + 1][r]), float(sub[r, c] / mx)]
			for r, c in (divmod(int(t), sub.shape[1]) for t in top)
		])

	names = [feats]
	for k, l in enumerate(L[:-1]):
		if isinstance(l, Conv1D):
			names.append([f"Conv·{j}" for j in range(l.n_out)])
		elif isinstance(l, GRU):
			names.append([f"GRU·{j}" for j in range(l.n_out)])
		else:
			names.append([f"H{k + 1}·{j}" for j in range(l.n_out)])
	names.append(LABELS)

	layer_titles = [f"Features (×{w})"] + [_layer_label(l, k, len(L)) for k, l in enumerate(L)]

	return {
		"sizes": sizes,
		"total_params": int(sum(l.W.size + l.b.size for l in L)),
		"show": show,
		"edges": edges,
		"names": names,
		"layer_titles": layer_titles,
		"acts": acts,
		"delta": [d.tolist() for d in delta] if delta else None,
		"n_input_raw": L[0].n_in if isinstance(L[0], (GRU, Conv1D)) else L[0].n_in,
		"window": w,
		"architecture": getattr(snap, "architecture", "mlp"),
		"live": bool(S["meta"].get("live")),
	}


def neuron(layer: int, idx: int) -> dict:
	model = S["model"]
	if model is None:
		raise ValueError("Aucun modèle.")
	with LOCK:
		snap = snapshot(model)

	L = snap.network.layers
	F, w = snap.n_features, snap.window_size
	feats = snap.feature_columns or [f"f{i}" for i in range(F)]
	out = {"layer": layer, "idx": idx}

	# Fenêtre courante si disponible (pour tracer l'évolution temporelle t-47 -> t-0 des neurones GRU/Conv1D)
	cur_x = None
	if S["meta"]:
		try:
			df, X, _ = _features(snap, S["meta"]["symbol"], S["meta"]["interval"], 300)
			if len(df) >= w:
				cur_x = X[-w:].astype(snap.network.dtype)
		except Exception:
			cur_x = None

	if layer == 0:
		first = L[0]
		if isinstance(first, Conv1D):
			Wc = first.W.reshape(first.n_out, first.kernel_size, F)[:, :, idx]  # (C_out, K)
			out.update(
				name=feats[idx],
				kind="Feature d'entrée (→ Conv1D)",
				top_out=[{"name": f"Conv·{j}", "w": float(Wc[j].sum())} for j in np.argsort(-np.abs(Wc.sum(axis=1)))[:8]],
				importance=float(np.abs(Wc).mean()),
			)
		elif isinstance(first, GRU):
			H = first.n_out
			Wn_x = first.W[2 * H : 3 * H, idx]
			out.update(
				name=feats[idx],
				kind="Feature d'entrée (→ GRU)",
				top_out=[{"name": f"GRU·{j}", "w": float(Wn_x[j])} for j in np.argsort(-np.abs(Wn_x))[:8]],
				importance=float(np.abs(Wn_x).mean()),
			)
		else:
			W0 = first.W.reshape(first.n_out, w, F)[:, :, idx]
			out.update(
				name=feats[idx],
				kind="Feature d'entrée",
				lag_profile=np.abs(W0).mean(axis=0),
				top_out=[{"name": f"H1·{j}", "w": float(W0[j].sum())} for j in np.argsort(-np.abs(W0.sum(axis=1)))[:8]],
				importance=float(np.abs(W0).mean()),
			)
		if cur_x is not None and "lag_profile" not in out:
			out["lag_profile"] = np.abs(cur_x[:, idx]).tolist()
		return out

	lay = L[layer - 1]
	last = layer == len(L)

	if isinstance(lay, Conv1D):
		filt = lay.W[idx].reshape(lay.kernel_size, lay.n_in)  # (K, F)
		agg_f = filt.sum(axis=0)
		out.update(
			name=f"Conv·{idx}",
			kind=f"Filtre Conv1D (k={lay.kernel_size}, {lay.activation})",
			bias=float(lay.b[idx]),
			w_mean=float(filt.mean()),
			w_std=float(filt.std()),
			w_absmax=float(np.abs(filt).max()),
			top_in=[{"name": feats[f], "w": float(agg_f[f])} for f in np.argsort(-np.abs(agg_f))[:8]],
		)
		if cur_x is not None:
			conv_out = lay.forward(cur_x[None], training=False)[0, :, idx]
			out["lag_profile"] = np.abs(conv_out).tolist()
		if not last:
			nxt_layer = L[layer]
			if isinstance(nxt_layer, GRU):
				H = nxt_layer.n_out
				w_to_gru = nxt_layer.W[2 * H : 3 * H, idx]
				out["top_out"] = [{"name": f"GRU·{j}", "w": float(w_to_gru[j])} for j in np.argsort(-np.abs(w_to_gru))[:8]]
			else:
				nxt = nxt_layer.W[:, idx]
				out["top_out"] = [{"name": f"H{layer + 1}·{j}", "w": float(nxt[j])} for j in np.argsort(-np.abs(nxt))[:8]]
		return out

	if isinstance(lay, GRU):
		H = lay.n_out
		D = lay.n_in
		wz_x, wr_x, wn_x = lay.W[idx, :D], lay.W[H + idx, :D], lay.W[2 * H + idx, :D]
		uz_self = float(lay.W[idx, D + idx])
		in_names = [f"Conv·{j}" for j in range(D)] if (layer > 1 and isinstance(L[layer - 2], Conv1D)) else feats[:D]
		out.update(
			name=f"GRU·{idx}",
			kind=f"Unité récurrente GRU (mémoire Uz={uz_self:+.2f})",
			bias=float(lay.b[2 * H + idx]),
			w_mean=float(wn_x.mean()),
			w_std=float(wn_x.std()),
			w_absmax=float(np.abs(wn_x).max()),
			top_in=[{"name": in_names[j], "w": float(wn_x[j])} for j in np.argsort(-np.abs(wn_x))[:8]],
		)
		if cur_x is not None:
			seq_in = L[0].forward(cur_x[None], training=False) if isinstance(L[0], Conv1D) else cur_x[None]
			h_seq = lay.forward_sequence(seq_in)[0, :, idx]
			out["lag_profile"] = np.abs(h_seq).tolist()
		if not last:
			nxt = L[layer].W[:, idx]
			nm = (lambda j: LABELS[j]) if layer + 1 == len(L) else (lambda j: f"H{layer + 1}·{j}")
			out["top_out"] = [{"name": nm(j), "w": float(nxt[j])} for j in np.argsort(-np.abs(nxt))[:8]]
		return out

	# Couche Dense classique
	row = lay.W[idx]
	out.update(
		name=LABELS[idx] if last else f"H{layer}·{idx}",
		kind="Sortie (softmax)" if last else f"Neurone caché ({lay.activation})",
		bias=float(lay.b[idx]),
		w_mean=float(row.mean()),
		w_std=float(row.std()),
		w_absmax=float(np.abs(row).max()),
		hist=np.histogram(row, bins=20)[0].tolist(),
		hist_range=[float(row.min()), float(row.max())],
	)
	if layer == 1:
		g = row.reshape(w, F)
		agg = np.abs(g).mean(axis=0)
		out["top_in"] = [{"name": feats[f], "w": float(g[:, f].sum()), "abs": float(agg[f])} for f in np.argsort(-agg)[:8]]
	else:
		prev = L[layer - 2]
		if isinstance(prev, GRU):
			out["top_in"] = [{"name": f"GRU·{j}", "w": float(row[j])} for j in np.argsort(-np.abs(row))[:8]]
		elif isinstance(prev, Conv1D):
			out["top_in"] = [{"name": f"Conv·{j}", "w": float(row[j])} for j in np.argsort(-np.abs(row))[:8]]
		else:
			out["top_in"] = [{"name": f"H{layer - 1}·{j}", "w": float(row[j])} for j in np.argsort(-np.abs(row))[:8]]

	if not last:
		nxt = L[layer].W[:, idx]
		nm = (lambda j: LABELS[j]) if layer + 1 == len(L) else (lambda j: f"H{layer + 1}·{j}")
		out["top_out"] = [{"name": nm(j), "w": float(nxt[j])} for j in np.argsort(-np.abs(nxt))[:8]]
	return out


class Handler(BaseHTTPRequestHandler):
	def log_message(self, *a):
		pass

	def _send(self, code: int, body: bytes, ctype="application/json"):
		self.send_response(code)
		self.send_header("Content-Type", ctype)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def _json(self, obj, code=200):
		self._send(code, json.dumps(_clean(obj)).encode())

	def do_GET(self):
		u = urlparse(self.path)
		q = {k: v[0] for k, v in parse_qs(u.query).items()}
		try:
			if u.path in ("/", "/index.html"):
				return self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
			if u.path == "/api/info":
				return self._json({
					"datasets": list_datasets(),
					"models": list_models(),
					"defaults": SUPERVISED_CONFIG,
					"losses": LOSSES,
					"activations": ACTIVATIONS,
					"optimizers": OPTIMIZERS,
					"architectures": ARCHITECTURES,
					"target_modes": TARGET_MODES,
					"intervals": list(INTERVAL_MS),
					"current": S["meta"],
					"dl": S["dl"],
					"train_state": S["train"]["state"],
				})
			if u.path == "/api/candles":
				return self._json(candles(q["symbol"], q["interval"], int(q.get("n", 400))))
			if u.path == "/api/series":
				return self._json(predict_series(int(q.get("n", 400))))
			if u.path == "/api/train/status":
				with LOCK:
					return self._json(S["train"])
			if u.path == "/api/replay":
				return self._json(replay(q.get("mode", "test"), int(q["end"]) if "end" in q else None))
			if u.path == "/api/evaluate":
				return self._json(evaluate(min(int(q.get("n", 300)), 2000), q.get("mode", "test")))
			if u.path == "/api/brain":
				return self._json(brain(int(q["at"]) if "at" in q else None))
			if u.path == "/api/neuron":
				return self._json(neuron(int(q["layer"]), int(q["idx"])))
			if u.path == "/api/predict":
				ser = predict_series(int(q.get("n", 50)))
				if not len(ser["ts"]):
					raise ValueError("Pas de fenêtre continue disponible.")
				p = ser["probs"][-1]
				return self._json({"ts": ser["ts"][-1], "probs": p, "label": LABELS[int(np.argmax(p))]})
			return self._json({"error": "not found"}, 404)
		except Exception as e:  # noqa: BLE001
			return self._json({"error": str(e)}, 400)

	def do_POST(self):
		u = urlparse(self.path)
		try:
			body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
			if u.path == "/api/download":
				if S["dl"]["state"] == "running":
					raise ValueError("Téléchargement déjà en cours.")
				threading.Thread(target=dl_job, args=(body["symbol"].upper(), body["interval"], body["start"]), daemon=True).start()
				return self._json({"ok": True})
			if u.path == "/api/train/start":
				if S["train"]["state"] == "running":
					raise ValueError("Un entraînement est déjà en cours.")
				if not _NAME_RE.match(str(body.get("name", ""))):
					raise ValueError("Nom de modèle invalide (lettres, chiffres, _ et - seulement).")
				if (
					body["loss"] not in LOSSES
					or body["interval"] not in INTERVAL_MS
					or body.get("activation") not in ACTIVATIONS
					or body.get("optimizer") not in OPTIMIZERS
				):
					raise ValueError("Paramètre invalide.")
				arch = body.get("architecture", "conv_gru")
				if arch not in ARCHITECTURES:
					raise ValueError("Architecture invalide.")
				if arch in ("gru", "conv_gru") and not 1 <= int(body.get("gru_units", 32)) <= 256:
					raise ValueError("Unités GRU : entre 1 et 256.")
				if arch in ("conv_gru", "conv") and not 1 <= int(body.get("conv_filters", 32)) <= 256:
					raise ValueError("Filtres Conv1D : entre 1 et 256.")
				if (arch == "mlp" and not body["hidden"]) or len(body["hidden"]) > 6 or not all(1 <= int(x) <= 1024 for x in body["hidden"]):
					raise ValueError("Couches cachées : 1 à 6 couches de 1 à 1024 neurones.")
				S["train"] = {"state": "running", "log": [], "history": {}, "epoch": 0, "epochs": int(body["epochs"])}
				threading.Thread(target=train_job, args=(body,), daemon=True).start()
				return self._json({"ok": True})
			if u.path == "/api/train/stop":
				S["stop"] = True
				return self._json({"ok": True})
			if u.path == "/api/model/load":
				name = str(body.get("name", ""))
				if not _NAME_RE.match(name):
					raise ValueError("Nom invalide.")
				if S["train"]["state"] == "running":
					raise ValueError("Attends la fin de l'entraînement.")
				model = SupervisedMarketModel.load(SUPERVISED_MODELS_DIR / f"{name}.npy")
				rep = SUPERVISED_MODELS_DIR / f"{name}_report.json"
				rep_data = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {}
				cfg = rep_data.get("config", {})
				with LOCK:
					S["model"], S["feat"], S["delta"] = model, None, None
					S["meta"] = {
						"symbol": body.get("symbol") or cfg.get("symbol", "BTCUSDT"),
						"interval": body.get("interval") or cfg.get("interval", "5m"),
						"name": name,
						"horizon": cfg.get("horizon", cfg.get("prediction_horizon", 3)),
						"target_mode": getattr(model, "target_mode", rep_data.get("target_mode", "return")),
						"barrier_mult": getattr(model, "barrier_mult", rep_data.get("barrier_mult")),
						"live": False,
						"test_start": rep_data.get("test_start"),
					}
				return self._json({"ok": True, "meta": S["meta"]})
			return self._json({"error": "not found"}, 404)
		except Exception as e:  # noqa: BLE001
			return self._json({"error": str(e)}, 400)


def make_server(port: int = 0) -> ThreadingHTTPServer:
	return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
	srv = make_server(8765)
	print("GhostTrader GUI → http://127.0.0.1:8765")
	srv.serve_forever()
