"""Journal de présence : une ligne par personne et par jour dans un fichier CSV.

On ne stocke que date, heure, nom et score : jamais l'image de la webcam.
"""
import csv
from datetime import datetime
from pathlib import Path

from src import config

HEADER = ["date", "heure", "nom", "score"]


class AttendanceLog:
    def __init__(self, path=config.ATTENDANCE_CSV):
        self.path = Path(path)
        self._day = None
        self._seen = set()

    def _sync_day(self, now):
        """Recharge les noms déjà notés aujourd'hui (au démarrage ou à minuit)."""
        day = now.strftime("%Y-%m-%d")
        if day == self._day:
            return day
        self._day = day
        self._seen = set()
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("date") == day:
                        self._seen.add(row.get("nom"))
        return day

    def mark(self, name, score=None, now=None):
        """Note la présence de `name`. Retourne True si c'est une nouvelle entrée du jour."""
        now = now or datetime.now()
        day = self._sync_day(now)
        if name in self._seen:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new_file = not self.path.exists() or self.path.stat().st_size == 0
        with open(self.path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if is_new_file:
                writer.writerow(HEADER)
            writer.writerow([day, now.strftime("%H:%M:%S"), name, "" if score is None else f"{score:.3f}"])
        self._seen.add(name)
        return True

    def today(self, now=None):
        """Liste triée des personnes présentes aujourd'hui."""
        self._sync_day(now or datetime.now())
        return sorted(self._seen)
