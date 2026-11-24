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
# | File    : cleaner.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:22:58      |
# | Updated : 24/11/2026 12:22:58      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd
from config.data import INTERVAL
from src.data.historical import INTERVAL_MS


def split_continuous_segments(df: pd.DataFrame, interval: str = INTERVAL) -> list[pd.DataFrame]:
	"""
	decoupe le DataFrame en segments chronologiques continus des qu'un trou temporel
	(ex: maintenance Binance) est detecte, afin d'éviter des fenêtres à cheval sur une coupure.
	"""
	if df.empty:
		return []

	expected_step = INTERVAL_MS[interval]
	diffs = df["timestamp"].diff()
	break_indices = df.index[diffs.notna() & (diffs != expected_step)].tolist()

	if not break_indices:
		return [df.reset_index(drop=True)]

	segments: list[pd.DataFrame] = []
	start_idx = 0
	for brk in break_indices:
		seg = df.iloc[start_idx:brk].reset_index(drop=True)
		if not seg.empty:
			segments.append(seg)
		start_idx = brk

	last_seg = df.iloc[start_idx:].reset_index(drop=True)
	if not last_seg.empty:
		segments.append(last_seg)

	return segments


def clean_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
	"""
	Remplace les valeurs infinies par NaN et supprime les lignes incomplètes
	(notamment le warmup initial des moyennes mobiles / RSI).
	"""
	out = df.copy()
	out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
	out = out.dropna(subset=feature_cols).reset_index(drop=True)
	return out