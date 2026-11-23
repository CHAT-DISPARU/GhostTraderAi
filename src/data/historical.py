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
# | File    : historical.py            |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 22:23:17      |
# | Updated : 23/11/2026 22:23:17      |
# | END HEADER                         |
# +------------------------------------+

import time
import pandas as pd
from datetime import datetime, timezone
from config.data import SYMBOL, INTERVAL, API_LIMIT, RAW_COLUMNS
from src.data.binance_client import BinanceFuturesClient
from src.utils.logger import get_logger

logger = get_logger(__name__)

#intervale et duree milli sec
INTERVAL_MS = {
	"1m": 60_000,
	"5m": 300_000,
	"15m": 900_000,
	"1h": 3_600_000,
}


def date_str_to_ms(date_str: str) -> int:
	"""convertit date UTC 'YYYY-MM-DD' 'YYYY-MM-DD HH:MM:SS' timestamp ms."""
	dt = pd.to_datetime(date_str, utc=True)
	return int(dt.timestamp() * 1000)


class HistoricalDataFetcher:
	"""telecharge et valide les bougies historiques -> bonance future"""

	def __init__(self, client: BinanceFuturesClient | None = None):
		self.client = client or BinanceFuturesClient()

	def fetch_klines_range(
		self,
		start_date: str,
		end_date: str | None = None,
		symbol: str = SYMBOL,
		interval: str = INTERVAL,
	) -> pd.DataFrame:
		"""
		telecharge toutes les bougies de start_date et end_date par pagination
		"""
		if interval not in INTERVAL_MS:
			raise ValueError(f"Intervalle non supporté : {interval}")

		step_ms = INTERVAL_MS[interval]
		start_ms = date_str_to_ms(start_date)
		end_ms = (
			date_str_to_ms(end_date)
			if end_date
			else int(datetime.now(timezone.utc).timestamp() * 1000)
		)

		all_rows: list[list] = []
		current_start = start_ms

		logger.info(f"debut du telechargement {symbol} ({interval}) de {start_date} à {end_date or 'maintenant'}")

		while current_start < end_ms:
			raw_batch = self.client.get_klines(
				symbol=symbol,
				interval=interval,
				start_time=current_start,
				end_time=end_ms,
				limit=API_LIMIT,
			)

			if not raw_batch:
				break

			all_rows.extend(raw_batch)
			last_open_time = int(raw_batch[-1][0])

			# on avance d une bougie
			next_start = last_open_time + step_ms
			if next_start <= current_start:
				break
			current_start = next_start

			#pour evite les rate limit de binance
			time.sleep(0.15)

		df = self._format_raw_klines(all_rows)
		self.validate_klines(df, interval=interval)
		logger.info(f"telechargement termine : {len(df)} bougies valides recup")
		return df

	@staticmethod
	def _format_raw_klines(raw_rows: list[list]) -> pd.DataFrame:
		"""rep brute de Binance (12 colonnes) -> DataFrame typé (9 colonnes)."""
		if not raw_rows:
			return pd.DataFrame(columns=RAW_COLUMNS)

		# 9 premiere = RAW_COLUMNS
		trimmed = [row[:9] for row in raw_rows]
		df = pd.DataFrame(trimmed, columns=RAW_COLUMNS)

		int_cols = ["timestamp", "close_time", "trades"]
		float_cols = ["open", "high", "low", "close", "volume", "quote_volume"]

		for col in int_cols:
			df[col] = df[col].astype("int64")
		for col in float_cols:
			df[col] = df[col].astype("float64")
		#supp doublon
		df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
		return df

	@staticmethod
	def validate_klines(df: pd.DataFrame, interval: str = INTERVAL) -> None:
		"""
		verif des données brutes :
		- non vide
		- chronologie stricte
		- pas de doublons
		- coherence OHLC (high >= max(open, close) et low <= min(open, close))
		- signale les bougies manquants
		"""
		if df.empty:
			raise ValueError("Le DataFrame de bougie est vide.")

		if df["timestamp"].duplicated().any():
			raise ValueError("Doublons detetcte dans les timestamps.")

		if not df["timestamp"].is_monotonic_increasing:
			raise ValueError("Les timestamps ne sont pas strictement croissants.")

		# verif prix positif coherence OHLC
		if (df[["open", "high", "low", "close"]] <= 0).any().any():
			raise ValueError("Prix nul ou neg detecte.")

		if (df["volume"] < 0).any():
			raise ValueError("Volume neg detecte.")

		invalid_high = df["high"] < df[["open", "close"]].max(axis=1)
		invalid_low = df["low"] > df[["open", "close"]].min(axis=1)
		if invalid_high.any() or invalid_low.any():
			raise ValueError("Incohérence OHLC détectée (high < open/close ou low > open/close).")

		# detec trous temporels -> maintenance historique de Binance je savaois meme pas c etait possible
		expected_step = INTERVAL_MS[interval]
		diffs = df["timestamp"].diff().dropna()
		missing_gaps = diffs[diffs != expected_step]
		if not missing_gaps.empty:
			logger.warning(
				f"{len(missing_gaps)} trou(s) temporel(s) détecté(s) dans l'historique (maintenances exchange possibles)."
			)
