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
# | File    : storage.py               |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 22:36:45      |
# | Updated : 23/11/2026 22:36:45      |
# | END HEADER                         |
# +------------------------------------+

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from config.data import RAW_DATA_DIR, SYMBOL, INTERVAL
from src.data.historical import HistoricalDataFetcher, INTERVAL_MS
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataStorage:
    """Gère le stockage immuable (CSV + SQLite) et les mises à jour incrémentales."""

    def __init__(self, raw_dir: Path = RAW_DATA_DIR):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_paths(self, symbol: str, interval: str) -> tuple[Path, Path, Path]:
        base_name = f"{symbol.upper()}_{interval}_raw"
        csv_path = self.raw_dir / f"{base_name}.csv"
        db_path = self.raw_dir / f"{base_name}.sqlite"
        meta_path = self.raw_dir / f"{base_name}.meta.json"
        return csv_path, db_path, meta_path

    def save_raw(self, df: pd.DataFrame, symbol: str = SYMBOL, interval: str = INTERVAL, source: str = "Binance Futures API") -> None:
        """Sauvegarde les données brutes en CSV et SQLite + métadonnées de traçabilité."""
        csv_path, db_path, meta_path = self._get_paths(symbol, interval)

        # 1. Sauvegarde CSV
        df.to_csv(csv_path, index=False)

        # 2. Sauvegarde SQLite
        with sqlite3.connect(db_path) as conn:
            df.to_sql("klines", conn, if_exists="replace", index=False)
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_timestamp ON klines(timestamp);")

        # 3. Journalisation des métadonnées (source, date, plage temporelle)
        metadata = {
            "symbol": symbol.upper(),
            "interval": interval,
            "source": source,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": len(df),
            "start_timestamp": int(df["timestamp"].iloc[0]),
            "end_timestamp": int(df["timestamp"].iloc[-1]),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        logger.info(f"Données brutes sauvegardées : {csv_path.name} & {db_path.name} ({len(df)} lignes)")

    def load_raw(self, symbol: str = SYMBOL, interval: str = INTERVAL) -> pd.DataFrame:
        """Charge les données brutes depuis le CSV."""
        csv_path, _, _ = self._get_paths(symbol, interval)
        if not csv_path.exists():
            raise FileNotFoundError(f"Aucun fichier brut trouvé : {csv_path}")
        return pd.read_csv(csv_path)

    def update_incremental(
        self,
        fetcher: HistoricalDataFetcher,
        default_start_date: str = "2024-01-01",
        symbol: str = SYMBOL,
        interval: str = INTERVAL,
    ) -> pd.DataFrame:
        """
        Met à jour l'historique existant en ne téléchargeant que les nouvelles bougies manquantes,
        ou lance un téléchargement complet si aucun fichier n'existe encore.
        """
        csv_path, _, _ = self._get_paths(symbol, interval)

        if not csv_path.exists():
            logger.info("Aucun historique local trouvé. Lancement du téléchargement initial...")
            df = fetcher.fetch_klines_range(start_date=default_start_date, symbol=symbol, interval=interval)
            self.save_raw(df, symbol=symbol, interval=interval)
            return df

        existing_df = self.load_raw(symbol=symbol, interval=interval)
        last_ts = int(existing_df["timestamp"].iloc[-1])
        next_ts = last_ts + INTERVAL_MS[interval]
        next_date_str = datetime.fromtimestamp(next_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        logger.info(f"Mise à jour incrémentale depuis {next_date_str} UTC...")
        new_df = fetcher.fetch_klines_range(start_date=next_date_str, symbol=symbol, interval=interval)

        if new_df.empty:
            logger.info("Les données locales sont déjà à jour.")
            return existing_df

        combined = (
            pd.concat([existing_df, new_df], ignore_index=True)
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        fetcher.validate_klines(combined, interval=interval)
        self.save_raw(combined, symbol=symbol, interval=interval)
        return combined
