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
# | Created : 24/11/2026 12:28:46      |
# | Updated : 24/11/2026 12:28:46      |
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
from src.supervised.labels import (
	calibrate_thresholds,
	compute_future_returns,
	generate_labels,
	to_one_hot,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features stationnaires retenues pour le réseau (on exclut les prix bruts non stationnaires)
FEATURE_COLUMNS = [
	"return_1",
	"return_3",
	"return_12",
	"SMA_20_ratio",
	"EMA_50_ratio",
	"RSI_14",
	"MACD",
	"MACD_signal",
	"volatility",
	"ATR_14_ratio",
	"BB_width",
	"volume_change",
	"volume_ratio",
]


def build_features_dataframe(raw_df: pd.DataFrame, interval: str = INTERVAL) -> pd.DataFrame:
	"""Applique les indicateurs par segment continu pour éviter toute contamination à travers un trou."""
	segments = split_continuous_segments(raw_df, interval=interval)
	processed_segments: list[pd.DataFrame] = []

	for seg in segments:
		df_seg = add_momentum_indicators(seg)
		df_seg = add_volatility_indicators(df_seg)
		df_seg = add_volume_indicators(df_seg)
		if "funding_rate" in df_seg.columns and "funding_rate" not in FEATURE_COLUMNS:
			FEATURE_COLUMNS.append("funding_rate")
		df_seg = clean_features(df_seg, FEATURE_COLUMNS)
		if not df_seg.empty:
			processed_segments.append(df_seg)

	if not processed_segments:
		return pd.DataFrame(columns=raw_df.columns.tolist() + FEATURE_COLUMNS)

	return pd.concat(processed_segments, ignore_index=True)

def create_sliding_windows(
	df: pd.DataFrame,
	scaled_features: np.ndarray,
	labels: np.ndarray,
	window_size: int,
	horizon: int,
	interval: str = INTERVAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""
	Construit les fenêtres temporelles X ∈ R^(N, window_size, F) sans franchir
	les trous temporels ni utiliser les `horizon` dernières bougies sans futur connu.
	"""
	X_list: list[np.ndarray] = []
	y_list: list[np.ndarray] = []
	ts_list: list[int] = []

	#attache temp index global pour aligner avec scaled_features et labels
	df_indexed = df.copy()
	df_indexed["_row_idx"] = np.arange(len(df_indexed))

	segments = split_continuous_segments(df_indexed, interval=interval)
	for seg in segments:
		n_seg = len(seg)
		#if faut `window_size` bougies passées (t - window_size + 1 ... t) et `horizon` bougies futures (t + horizon)
		if n_seg < window_size + horizon:
			continue

		row_indices = seg["_row_idx"].to_numpy()
		timestamps = seg["timestamp"].to_numpy()

		for end_pos in range(window_size - 1, n_seg - horizon):
			start_pos = end_pos - window_size + 1
			idx_slice = row_indices[start_pos : end_pos + 1]
			target_idx = row_indices[end_pos]

			X_list.append(scaled_features[idx_slice])
			y_list.append(labels[target_idx])
			ts_list.append(int(timestamps[end_pos]))

	if not X_list:
		return (
			np.empty((0, window_size, scaled_features.shape[1]), dtype=np.float64),
			np.empty((0,), dtype=np.int64),
			np.empty((0,), dtype=np.int64),
		)

	return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64), np.array(ts_list, dtype=np.int64)


def prepare_supervised_datasets(
	raw_df: pd.DataFrame,
	window_size: int = SUPERVISED_CONFIG["window_size"],
	horizon: int = SUPERVISED_CONFIG["prediction_horizon"],
	train_ratio: float = TRAIN_RATIO,
	val_ratio: float = VAL_RATIO,
) -> dict:
	"""
	Pipeline complet prep chronologique Train / Val / Test pas fuite donne futures.
	"""
	df = build_features_dataframe(raw_df)
	n_total = len(df)

	train_end = int(n_total * train_ratio)
	val_end = int(n_total * (train_ratio + val_ratio))

	df_train = df.iloc[:train_end].reset_index(drop=True)
	df_val = df.iloc[train_end:val_end].reset_index(drop=True)
	df_test = df.iloc[val_end:].reset_index(drop=True)

	#fit scaler uniquement sur le train
	scaler = StandardScaler()
	X_train_raw = scaler.fit_transform(df_train[FEATURE_COLUMNS].to_numpy(dtype=np.float64), FEATURE_COLUMNS)
	X_val_raw = scaler.transform(df_val[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
	X_test_raw = scaler.transform(df_test[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
	#cacl des rendements futurs et calibration des seuils uniquement sur le train
	ret_train = compute_future_returns(df_train, horizon=horizon)
	ret_val = compute_future_returns(df_val, horizon=horizon)
	ret_test = compute_future_returns(df_test, horizon=horizon)
	low_thresh, high_thresh = calibrate_thresholds(ret_train)
	logger.info(f"Seuils labels calibrés sur train : baisse <= {low_thresh:.5f}, hausse >= {high_thresh:.5f}")
	y_train_all = generate_labels(ret_train, low_thresh, high_thresh)
	y_val_all = generate_labels(ret_val, low_thresh, high_thresh)
	y_test_all = generate_labels(ret_test, low_thresh, high_thresh)
	#decoupage en fenêtres temporelles (N, 48, F) -> isolees par split 0 chevauchement
	X_train, y_train, ts_train = create_sliding_windows(df_train, X_train_raw, y_train_all, window_size, horizon)
	X_val, y_val, ts_val = create_sliding_windows(df_val, X_val_raw, y_val_all, window_size, horizon)
	X_test, y_test, ts_test = create_sliding_windows(df_test, X_test_raw, y_test_all, window_size, horizon)

	logger.info(
		f"Datasets préparés : train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
	)

	return {
		"X_train": X_train,
		"y_train": y_train,
		"y_train_onehot": to_one_hot(y_train, num_classes=3),
		"ts_train": ts_train,
		"X_val": X_val,
		"y_val": y_val,
		"y_val_onehot": to_one_hot(y_val, num_classes=3),
		"ts_val": ts_val,
		"X_test": X_test,
		"y_test": y_test,
		"y_test_onehot": to_one_hot(y_test, num_classes=3),
		"ts_test": ts_test,
		"scaler": scaler,
		"thresholds": (low_thresh, high_thresh),
		"feature_columns": list(FEATURE_COLUMNS),
	}
