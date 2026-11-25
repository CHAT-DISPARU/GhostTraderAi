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
# | File    : momentum.py              |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 11:46:40      |
# | Updated : 24/11/2026 11:46:40      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
	"""Calcule les rendements et indicateurs de momentum stationnaires sans fuite future."""
	out = df.copy()
	close = out["close"]
	safe_close = close.replace(0.0, np.nan)

	# Rendements relatifs sur 1, 3, 12 bougies
	out["return_1"] = close.pct_change(1)
	out["return_3"] = close.pct_change(3)
	out["return_12"] = close.pct_change(12)

	# Moyennes mobiles & ratios normalisés (stationnarité)
	out["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
	out["EMA_50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
	out["SMA_20_ratio"] = (close - out["SMA_20"]) / out["SMA_20"]
	out["EMA_50_ratio"] = (close - out["EMA_50"]) / out["EMA_50"]

	# RSI 14 (méthode Wilder) + version centrée [-1, 1]
	delta = close.diff()
	gain = delta.clip(lower=0.0)
	loss = (-delta).clip(lower=0.0)
	avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
	avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
	rs = avg_gain / avg_loss.replace(0.0, np.nan)
	out["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)
	out["RSI_norm"] = (out["RSI_14"] - 50.0) / 50.0

	# MACD (12, 26, 9) normalisé par le prix courant pour rester invariant au niveau de prix
	ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
	ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
	macd_raw = ema_12 - ema_26
	macd_sig_raw = macd_raw.ewm(span=9, adjust=False, min_periods=9).mean()
	out["MACD"] = macd_raw / safe_close
	out["MACD_signal"] = macd_sig_raw / safe_close
	out["MACD_hist"] = (macd_raw - macd_sig_raw) / safe_close

	return out