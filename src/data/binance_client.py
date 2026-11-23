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
# | File    : binance_client.py        |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 21:59:36      |
# | Updated : 23/11/2026 21:59:36      |
# | END HEADER                         |
# +------------------------------------+

import time
import requests
from typing import Any
from config.data import BINANCE_FUTURES_BASE_URL, API_LIMIT
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BinanceFuturesClient:
	"""Client HTTP leger pour l'API publique Binance USDT-M Futures pas auth requise banger"""
	def __init__(self, base_url: str = BINANCE_FUTURES_BASE_URL, timeout: int = 10):
		self.base_url = base_url.rstrip("/")
		self.timeout = timeout
		self.session = requests.Session()

	def get_klines(
		self,
		symbol: str,
		interval: str,
		start_time: int | None = None,
		end_time: int | None = None,
		limit: int = API_LIMIT,
		max_retries: int = 3,
	) -> list[list[Any]]:
		"""
		recup un lot de chandelier (klines) depuis Binance Futures.
		timestanp en milli sec utc
		"""
		endpoint = f"{self.base_url}/fapi/v1/klines"
		params: dict[str, Any] = {
			"symbol": symbol.upper(),
			"interval": interval,
			"limit": min(limit, API_LIMIT),
		}
		if start_time is not None:
			params["startTime"] = int(start_time)
		if end_time is not None:
			params["endTime"] = int(end_time)

		for attempt in range(1, max_retries + 1):
			try:
				response = self.session.get(endpoint, params=params, timeout=self.timeout)
				response.raise_for_status()
				return response.json()
			except requests.RequestException as exc:
				logger.warning(
					f"Erreur réseau Binance (tentative {attempt}/{max_retries}) : {exc}"
				)
				if attempt == max_retries:
					logger.error("Échec définitif de récupération des klines après plusieurs tentatives.")
					raise
				time.sleep(1.5 * attempt)#backoff

		return []
