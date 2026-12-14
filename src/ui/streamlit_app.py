"""Point d'entrée de l'interface web.

    streamlit run src/ui/streamlit_app.py

(à lancer depuis la racine du projet, environnement virtuel activé).
Si la commande `streamlit` n'est pas reconnue :  python -m streamlit run src/ui/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:       # permet « from src import ... » quand Streamlit lance ce fichier
    sys.path.insert(0, str(ROOT))

from src.ui.web import main  # noqa: E402

main()
