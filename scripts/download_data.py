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
# | File    : download_data.py         |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 23:08:59      |
# | Updated : 23/11/2026 23:08:59      |
# | END HEADER                         |
# +------------------------------------+

import argparse
import sys
from pathlib import Path

# Permet d'exécuter le script directement depuis la racine (python scripts/download_data.py)
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.data import SYMBOL, INTERVAL
from src.data.historical import HistoricalDataFetcher
from src.data.storage import DataStorage


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge ou met à jour les chandeliers Binance Futures.")
    parser.add_argument("--start", type=str, default="2024-01-01", help="Date de début UTC (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="Date de fin UTC optionnelle (YYYY-MM-DD)")
    parser.add_argument("--update", action="store_true", help="Met à jour l'historique existant de façon incrémentale")
    args = parser.parse_args()

    fetcher = HistoricalDataFetcher()
    storage = DataStorage()

    if args.update:
        storage.update_incremental(fetcher, default_start_date=args.start, symbol=SYMBOL, interval=INTERVAL)
    else:
        df = fetcher.fetch_klines_range(start_date=args.start, end_date=args.end, symbol=SYMBOL, interval=INTERVAL)
        storage.save_raw(df, symbol=SYMBOL, interval=INTERVAL)


if __name__ == "__main__":
    main()