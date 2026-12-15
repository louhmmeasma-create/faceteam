"""Séance de contrôle d'assiduité : qui est présent, qui est absent, décisions de l'enseignant.

Ce module ne dépend NI de Streamlit NI d'OpenCV : il est testé seul (tests/test_session.py).
Il reçoit les `FaceResult` du pipeline, retient la première arrivée confirmée de chaque
identifiant, compte les alertes, et produit le CSV demandé par le cahier des charges
(date, heure, identifiant, statut).

Vie privée : on ne garde que des identifiants, des heures et des scores, jamais d'image.
"""
import csv
import io
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from src import config

# Valeurs écrites dans la colonne "statut" du CSV (sans accent : plus sûr pour Excel et pandas).
CSV_PRESENT = "present"
CSV_ABSENT = "absent"
CSV_HEADER = ["date", "heure", "identifiant", "statut", "score", "source"]
SOURCE_AUTO = "auto"       # décidé par la reconnaissance faciale
SOURCE_MANUAL = "manuel"   # décidé (corrigé) par l'enseignant

# Décisions possibles de l'enseignant pour chaque personne.
DECISION_AUTO = "Automatique"
DECISION_PRESENT = "Valider présent"
DECISION_ABSENT = "Marquer absent"
DECISIONS = (DECISION_AUTO, DECISION_PRESENT, DECISION_ABSENT)

# Types d'événements du journal.
EVENT_ARRIVAL = "arrivee"
EVENT_SPOOF = "alerte"
EVENT_UNKNOWN = "inconnu"
EVENT_DECISION = "decision"

ALERT_COOLDOWN_S = 4.0     # une même alerte n'est comptée qu'une fois toutes les 4 s
PENDING_FORGET_S = 2.0     # un visage non vu depuis 2 s repart de zéro (mesure du délai)
SESSIONS_DIR = config.LOG_DIR / "sessions"


@dataclass
class Arrival:
    time: datetime
    score: float
    delay_s: float = 0.0     # temps entre la première vue du visage et la confirmation


@dataclass
class Event:
    time: datetime
    kind: str
    person: str = ""
    score: float = 0.0
    detail: str = ""


class AttendanceSession:
    def __init__(self, members, title="", clock=datetime.now):
        self._clock = clock
        self.title = title
        self.members = sorted({str(m).strip() for m in members if str(m).strip()})
        self.started_at = clock()
        self.ended_at = None
        self.arrivals = {}          # identifiant -> Arrival (première arrivée confirmée)
        self.decisions = {}         # identifiant -> (True/False, heure de la décision)
        self.events = []
        self.spoof_count = 0
        self.unknown_count = 0
        self._last_alert = {}       # type d'alerte -> heure de la dernière alerte comptée
        self._first_seen = {}       # identifiant -> (première vue, dernière vue)

    # ------------------------------------------------------------ membres
    def ensure_members(self, members):
        """Ajoute des identifiants manquants (ne retire jamais personne)."""
        merged = set(self.members) | {str(m).strip() for m in members if str(m).strip()}
        self.members = sorted(merged)

    # ------------------------------------------------------------ observation
    def observe(self, results):
        """Prend en compte les `FaceResult` d'une image. Retourne les nouveaux arrivés."""
        now = self._clock()
        self._forget_stale(now)
        new_arrivals = []
        for result in results:
            if result.liveness == "verifying":     # identité pas encore confirmée : rien n'est enregistré
                continue
            if result.liveness == "spoof":
                self._alert(now, EVENT_SPOOF, result.name if result.known else "")
                continue
            if result.known:
                first, _ = self._first_seen.get(result.name, (now, now))
                self._first_seen[result.name] = (first, now)
            if result.confirmed:
                arrival = self.arrivals.get(result.name)
                if arrival is None:
                    if result.name not in self.members:
                        self.ensure_members([result.name])
                    delay = (now - self._first_seen[result.name][0]).total_seconds()
                    self.arrivals[result.name] = Arrival(now, float(result.score), delay)
                    self.events.append(Event(now, EVENT_ARRIVAL, result.name, float(result.score)))
                    new_arrivals.append(result.name)
                elif result.score > arrival.score:
                    arrival.score = float(result.score)
            elif not result.known:
                self._alert(now, EVENT_UNKNOWN)
        return new_arrivals

    def _forget_stale(self, now):
        limit = timedelta(seconds=PENDING_FORGET_S)
        for person, (_, last) in list(self._first_seen.items()):
            if person not in self.arrivals and now - last > limit:
                del self._first_seen[person]

    def _alert(self, now, kind, person=""):
        last = self._last_alert.get(kind)
        if last is not None and (now - last).total_seconds() < ALERT_COOLDOWN_S:
            return
        self._last_alert[kind] = now
        if kind == EVENT_SPOOF:
            self.spoof_count += 1
        else:
            self.unknown_count += 1
        self.events.append(Event(now, kind, person))

    # ------------------------------------------------------------ décisions de l'enseignant
    def set_decision(self, person, decision):
        """Applique une décision de l'enseignant (une valeur de DECISIONS)."""
        if decision not in DECISIONS:
            raise ValueError(f"Décision inconnue : {decision!r}")
        if person not in self.members:
            self.ensure_members([person])
        previous = self.decisions.get(person, (None, None))[0]
        if decision == DECISION_AUTO:
            self.decisions.pop(person, None)
            value = None
        else:
            value = decision == DECISION_PRESENT
            if previous != value:
                self.decisions[person] = (value, self._clock())
                self.events.append(Event(self._clock(), EVENT_DECISION, person,
                                         detail=CSV_PRESENT if value else CSV_ABSENT))
        return value

    def decision_label(self, person):
        value = self.decisions.get(person, (None, None))[0]
        if value is None:
            return DECISION_AUTO
        return DECISION_PRESENT if value else DECISION_ABSENT

    # ------------------------------------------------------------ état
    def is_present(self, person):
        value = self.decisions.get(person, (None, None))[0]
        return (person in self.arrivals) if value is None else value

    def present(self):
        return [m for m in self.members if self.is_present(m)]

    def absent(self):
        return [m for m in self.members if not self.is_present(m)]

    def summary(self):
        total = len(self.members)
        present = len(self.present())
        return {
            "present": present,
            "absent": total - present,
            "total": total,
            "rate": (present / total) if total else 0.0,
        }

    def mean_delay_s(self):
        """Délai moyen entre la première vue d'un visage et sa confirmation (None si aucun)."""
        delays = [a.delay_s for a in self.arrivals.values()]
        return sum(delays) / len(delays) if delays else None

    def has_activity(self):
        return bool(self.arrivals or self.decisions or self.events)

    def rows(self):
        """Une ligne par membre : de quoi afficher le tableau de validation et écrire le CSV."""
        closing = self.ended_at or self._clock()
        rows = []
        for person in self.members:
            arrival = self.arrivals.get(person)
            value, decided_at = self.decisions.get(person, (None, None))
            present = self.is_present(person)
            manual = value is not None and value != (arrival is not None)
            if present:
                when = arrival.time if arrival is not None else decided_at
            else:
                when = closing
            rows.append({
                "identifiant": person,
                "present": present,
                "statut": CSV_PRESENT if present else CSV_ABSENT,
                "heure": when.strftime("%H:%M:%S") if when else "",
                "score": arrival.score if arrival is not None else None,
                "detecte": arrival is not None,
                "source": SOURCE_MANUAL if manual else SOURCE_AUTO,
                "decision": self.decision_label(person),
            })
        return rows

    def timeline(self):
        """Arrivées cumulées au fil du temps : [(minutes depuis le début, nombre d'arrivées)]."""
        times = sorted(a.time for p, a in self.arrivals.items() if self.is_present(p))
        points = [(0.0, 0)]
        for index, moment in enumerate(times, start=1):
            points.append(((moment - self.started_at).total_seconds() / 60.0, index))
        return points

    # ------------------------------------------------------------ export
    def finish(self):
        """Clôt la séance (l'heure de clôture sert aux lignes « absent »)."""
        self.ended_at = self._clock()

    def to_csv(self, sep=","):
        """Texte CSV : date, heure, identifiant, statut (+ score, source)."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=sep, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        day = self.started_at.strftime("%Y-%m-%d")
        for row in self.rows():
            score = "" if row["score"] is None else f"{row['score']:.3f}"
            writer.writerow([day, row["heure"], row["identifiant"], row["statut"], score, row["source"]])
        return buffer.getvalue()

    def to_csv_bytes(self, sep=","):
        """Octets UTF-8 avec BOM : s'ouvre correctement dans Excel."""
        return self.to_csv(sep).encode("utf-8-sig")

    def default_filename(self):
        return f"controle_{self.started_at:%Y%m%d_%H%M%S}.csv"

    def save(self, folder=None, sep=","):
        """Écrit le CSV dans logs/sessions/ et retourne son chemin."""
        self.finish()
        folder = Path(folder) if folder else SESSIONS_DIR
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self.default_filename()
        path.write_bytes(self.to_csv_bytes(sep))
        return path
