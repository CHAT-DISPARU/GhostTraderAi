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
# | File    : dataset.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 17:05:58      |
# | Updated : 25/11/2026 17:05:58      |
# | END HEADER                         |
# +------------------------------------+


import numpy as np
import pandas as pd
from config.data import TRAIN_RATIO, VAL_RATIO, INTERVAL
from config.model import SUPERVISED_CONFIG
from src.indicators.momentum import add_momentum_indicators
from src.indicators.volatility import add_volatility_indicators
from src.indicators.volume import add_volume_indicators
from src.preprocessing.cleaner import clean_features, split_continuous_segments
from src.preprocessing.scaler import StandardScaler
from src.supervised.labels import build_targets, to_one_hot
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features stationnaires retenues pour le réseau (aucun prix brut non stationnaire)
FEATURE_COLUMNS = [
	"return_1",
	"return_3",
	"return_12",
	"SMA_20_ratio",
	"EMA_50_ratio",
	"RSI_norm",
	"MACD",
	"MACD_signal",
	"MACD_hist",
	"volatility",
	"volatility_ratio",
	"ATR_14_ratio",
	"BB_width",
	"candle_body_atr",
	"candle_range_atr",
	"upper_wick_atr",
	"lower_wick_atr",
	"volume_change",
	"volume_ratio",
]


def build_features_dataframe(raw_df: pd.DataFrame, interval: str = INTERVAL) -> pd.DataFrame:
	"""Applique les indicateurs par segment continu pour éviter toute contamination à travers un trou."""
	segments = split_continuous_segments(raw_df, interval=interval)
	processed_segments: list[pd.DataFrame] = []
	cols = list(FEATURE_COLUMNS)

	for seg in segments:
		df_seg = add_momentum_indicators(seg)
		df_seg = add_volatility_indicators(df_seg)
		df_seg = add_volume_indicators(df_seg)
		if "funding_rate" in df_seg.columns and "funding_rate" not in cols:
			cols.append("funding_rate")
		df_seg = clean_features(df_seg, cols)
		if not df_seg.empty:
			processed_segments.append(df_seg)

	if not processed_segments:
		return pd.DataFrame(columns=raw_df.columns.tolist() + cols)

	return pd.concat(processed_segments, ignore_index=True)


def create_sliding_windows(
	df: pd.DataFrame,
	scaled_features: np.ndarray,
	labels: np.ndarray,
	window_size: int,
	horizon: int,
	interval: str = INTERVAL,
	valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""
	Construit les fenêtres temporelles X ∈ R^(N, window_size, F) sans franchir
	les trous temporels ni utiliser les `horizon` dernières bougies sans futur connu.
	Version vectorisée (sliding_window_view) : ~50x plus rapide et sans liste Python
	de millions de petits tableaux (pic de RAM divisé par ~2).
	Retourne (X, y, timestamps, row_indices_in_df).
	"""
	scaled_features = np.ascontiguousarray(scaled_features, dtype=np.float32)
	n_feat = scaled_features.shape[1]
	empty = (
		np.empty((0, window_size, n_feat), dtype=np.float32),
		np.empty((0,), dtype=np.int64),
		np.empty((0,), dtype=np.int64),
		np.empty((0,), dtype=np.int64),
	)

	df_indexed = df.copy()
	df_indexed["_row_idx"] = np.arange(len(df_indexed))

	X_parts: list[np.ndarray] = []
	y_parts: list[np.ndarray] = []
	ts_parts: list[np.ndarray] = []
	idx_parts: list[np.ndarray] = []

	for seg in split_continuous_segments(df_indexed, interval=interval):
		n_seg = len(seg)
		if n_seg < window_size + horizon:
			continue

		row_indices = seg["_row_idx"].to_numpy()  # contigus et croissants dans un segment
		timestamps = seg["timestamp"].to_numpy()

		end_pos = np.arange(window_size - 1, n_seg - horizon)
		target_idx = row_indices[end_pos]
		if valid_mask is not None:
			keep = valid_mask[target_idx]
			end_pos, target_idx = end_pos[keep], target_idx[keep]
		if len(end_pos) == 0:
			continue

		feat_seg = scaled_features[row_indices[0] : row_indices[-1] + 1]
		# (n_seg - window + 1, F, window) -> on prend les fenêtres voulues puis on remet (window, F)
		all_windows = np.lib.stride_tricks.sliding_window_view(feat_seg, window_size, axis=0)
		X_seg = np.ascontiguousarray(all_windows[end_pos - (window_size - 1)].transpose(0, 2, 1))

		X_parts.append(X_seg)
		y_parts.append(labels[target_idx])
		ts_parts.append(timestamps[end_pos].astype(np.int64))
		idx_parts.append(target_idx.astype(np.int64))

	if not X_parts:
		return empty

	if len(X_parts) == 1:
		X = X_parts[0]
	else:
		X = np.concatenate(X_parts, axis=0)
	return (
		X,
		np.concatenate(y_parts).astype(np.int64),
		np.concatenate(ts_parts),
		np.concatenate(idx_parts),
	)


def prepare_supervised_datasets(
	raw_df: pd.DataFrame,
	window_size: int = SUPERVISED_CONFIG["window_size"],
	horizon: int = SUPERVISED_CONFIG["prediction_horizon"],
	train_ratio: float = TRAIN_RATIO,
	val_ratio: float = VAL_RATIO,
	interval: str = INTERVAL,
	target_mode: str = SUPERVISED_CONFIG.get("target_mode", "triple_barrier"),
	atr_multiplier: float | None = SUPERVISED_CONFIG.get("atr_multiplier"),
) -> dict:
	"""
	Pipeline complet chronologique Train / Val / Test sans fuite future.
	Calibre le scaler ET les seuils/barrières ATR uniquement sur le Train set.
	"""
	logger.info("Calcul des indicateurs (par segment continu)...")
	df = build_features_dataframe(raw_df, interval=interval)
	logger.info(f"Indicateurs calculés : {len(df)} bougies exploitables")
	feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
	if "funding_rate" in df.columns and "funding_rate" not in feature_cols:
		feature_cols.append("funding_rate")

	n_total = len(df)
	train_end = int(n_total * train_ratio)
	val_end = int(n_total * (train_ratio + val_ratio))

	df_train = df.iloc[:train_end].reset_index(drop=True)
	df_val = df.iloc[train_end:val_end].reset_index(drop=True)
	df_test = df.iloc[val_end:].reset_index(drop=True)

	# Fit scaler uniquement sur le train
	scaler = StandardScaler()
	X_train_raw = scaler.fit_transform(df_train[feature_cols].to_numpy(dtype=np.float64), feature_cols)
	X_val_raw = scaler.transform(df_val[feature_cols].to_numpy(dtype=np.float64))
	X_test_raw = scaler.transform(df_test[feature_cols].to_numpy(dtype=np.float64))

	# Calibration des cibles (Triple Barrière / ATR / Rendement) uniquement sur le train
	tgt_train = build_targets(df_train, horizon=horizon, mode=target_mode, atr_mult=atr_multiplier, interval=interval)
	low_thresh, high_thresh = tgt_train["thresholds"]
	barrier_mult = tgt_train["barrier_mult"]

	tgt_val = build_targets(
		df_val, horizon=horizon, mode=target_mode, thresholds=(low_thresh, high_thresh), atr_mult=barrier_mult, interval=interval
	)
	tgt_test = build_targets(
		df_test, horizon=horizon, mode=target_mode, thresholds=(low_thresh, high_thresh), atr_mult=barrier_mult, interval=interval
	)

	logger.info(
		f"Cible [{target_mode}] calibrée sur train : seuils=({low_thresh:.4f}, {high_thresh:.4f})"
		+ (f" | barrier_mult={barrier_mult:.4f} ATR" if barrier_mult is not None else "")
	)

	X_train, y_train, ts_train, idx_train = create_sliding_windows(
		df_train, X_train_raw, tgt_train["labels"], window_size, horizon, interval=interval, valid_mask=tgt_train["valid_mask"]
	)
	X_val, y_val, ts_val, idx_val = create_sliding_windows(
		df_val, X_val_raw, tgt_val["labels"], window_size, horizon, interval=interval, valid_mask=tgt_val["valid_mask"]
	)
	X_test, y_test, ts_test, idx_test = create_sliding_windows(
		df_test, X_test_raw, tgt_test["labels"], window_size, horizon, interval=interval, valid_mask=tgt_test["valid_mask"]
	)

	logger.info(f"Datasets préparés : train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

	return {
		"X_train": X_train,
		"y_train": y_train,
		"y_train_onehot": to_one_hot(y_train, num_classes=3),
		"ts_train": ts_train,
		"idx_train": idx_train,
		"X_val": X_val,
		"y_val": y_val,
		"y_val_onehot": to_one_hot(y_val, num_classes=3),
		"ts_val": ts_val,
		"idx_val": idx_val,
		"X_test": X_test,
		"y_test": y_test,
		"y_test_onehot": to_one_hot(y_test, num_classes=3),
		"ts_test": ts_test,
		"idx_test": idx_test,
		"df_train": df_train,
		"df_val": df_val,
		"df_test": df_test,
		"future_returns_test": tgt_test["future_returns"][idx_test] if len(idx_test) else np.empty(0),
		"scaler": scaler,
		"thresholds": (low_thresh, high_thresh),
		"target_mode": target_mode,
		"barrier_mult": barrier_mult,
		"feature_columns": list(feature_cols),
	}
