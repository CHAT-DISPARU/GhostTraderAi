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
# | File    : logger.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 19:47:04      |
# | Updated : 23/11/2026 19:47:04      |
# | END HEADER                         |
# +------------------------------------+

import logging
import sys
from pathlib import Path


def	get_logger(name: str, log_file: str | None = None, level: int = logging.INFO) -> logging.Logger:
	"""create and config logger (console + file optional)"""
	logger = logging.getLogger(name)
	logger.setLevel(level)

	#no duplicate handler
	if logger.handlers:
		return logger

	formatter = logging.Formatter(
		fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S"
	)
	console_handler = logging.StreamHandler(sys.stdout)
	console_handler.setFormatter(formatter)
	logger.addHandler(console_handler)
	if log_file:
		path = Path(log_file)
		path.parent.mkdir(parents=True, exist_ok=True)
		file_handler = logging.FileHandler(path, encoding="utf-8")
		file_handler.setFormatter(formatter)
		logger.addHandler(file_handler)

	return logger