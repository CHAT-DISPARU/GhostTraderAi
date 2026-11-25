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
# | File    : gui.py                   |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 12:03:29      |
# | Updated : 25/11/2026 12:03:29      |
# | END HEADER                         |
# +------------------------------------+

"""Point entre de l'app : fenetre PySide6 qui affiche l'interface HTML/CSS/JS.
    python gui.py -> fenêtre native (PySide6 + QtWebEngine)
    python gui.py --browser  -> ouvre dans le navigateur (si QtWebEngine indisponible)
"""
import sys
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

from src.gui.server import make_server


def main() -> None:
	srv = make_server(0)  #port libre choisi par l os
	url = f"http://127.0.0.1:{srv.server_address[1]}"
	threading.Thread(target=srv.serve_forever, daemon=True).start()

	if "--browser" in sys.argv:
		webbrowser.open(url)
		print(f"GhostTrader GUI → {url}  (Ctrl+C pour quitter)")
		try:
			threading.Event().wait()
		except KeyboardInterrupt:
			return
		return

	try:
		from PySide6.QtCore import QUrl
		from PySide6.QtWebEngineWidgets import QWebEngineView
		from PySide6.QtWidgets import QApplication
	except ImportError:
		print("PySide6 / QtWebEngine introuvable : ouverture dans le navigateur.")
		webbrowser.open(url)
		threading.Event().wait()
		return

	app = QApplication(sys.argv)
	view = QWebEngineView()
	view.setWindowTitle("GhostTrader AI")
	view.resize(1500, 900)
	view.load(QUrl(url))
	view.show()
	sys.exit(app.exec())


if __name__ == "__main__":
	main()
