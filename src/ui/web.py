"""Interface web FaceTeam (Streamlit) : contrôle d'assiduité par reconnaissance faciale.

Lancement (depuis la racine du projet) :
    python -m streamlit run src/ui/streamlit_app.py

Version simplifiée (fonctions principales) avec thème clair/sombre (bouton en haut à droite,
choix mémorisé dans le navigateur).
Pages (navigation dans la barre latérale, sous le logo) :
    Contrôle en direct   : « Démarrer le contrôle » (webcam), présents/absents en direct ;
                           à l'arrêt : 2 graphiques, confirmation de l'enseignant et export CSV
    Analyse de photo     : identifier les visages d'une photo (photo de groupe)
    Données et évaluation: précision, FAR, FRR, courbe d'erreurs (un clic règle le seuil)
                           et matrice de confusion

Les noms des étudiantes s'affichent à la place des identifiants (TEAM_NAMES ci-dessous).
La logique (séance, flux vidéo, HTML, graphiques) est dans session.py, live.py, dashboard.py et
charts.py ; ce fichier ne fait que les relier à Streamlit. Aucun emoji : icônes SVG et Material.
"""
import os
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src import config, security
from src.antispoofing.liveness import LivenessChecker
from src.identities import display_name, load_identities
from src.pipeline import FacePipeline
from src.recognition.recognizer import FaceRecognizer
from src.recognition.store import EmbeddingStore
from src.ui import analytics
from src.ui import charts as C
from src.ui import dashboard as D
from src.ui import session as S
from src.ui.drawing import annotate
from src.ui.live import iter_live, open_capture

LIVE_TITLE = "Contrôle en direct"
PHOTO_TITLE = "Analyse de photo"
DATA_TITLE = "Données et évaluation"
SESSION_TITLE = "Contrôle d'assiduité"

# Identifiants des étudiantes : à ne pas modifier. L'écran affiche toujours le prénom.
TEAM_NAMES = {
    "ID_01": "Hafsa",
    "ID_02": "Asma",
    "ID_03": "Safae",
    "ID_04": "Nassima",
    "ID_05": "Hind",
    "ID_06": "Khadija",
}

CSV_SEP_EXCEL = ";"                      # Excel en français attend le point-virgule
CSV_SEP_STANDARD = ","
ENV_DB = "FACETEAM_DB"                    # chemin de la base (tests et démonstrations)
ENV_MAX_FRAMES = "FACETEAM_MAX_FRAMES"    # arrête le flux après N images (tests et démonstrations)
THRESHOLD_MIN, THRESHOLD_MAX = 0.30, 0.80
DEFAULT_THRESHOLD = 0.67                  # seuil retenu dans l'évaluation (FAR 0 %, FRR 3,3 %, précision 98 %)


def team_identities():
    """Identifiant -> prénom. TEAM_NAMES l'emporte : les identifiants fixés ne changent jamais."""
    return {**load_identities(), **TEAM_NAMES}


@dataclass
class Settings:
    db_path: str
    title: str
    threshold: float
    liveness: bool
    skip: int
    camera: int


class Context:
    """Ce que partagent toutes les pages : réglages, noms affichés, base (chargée à la demande)."""

    def __init__(self, settings, identities):
        self.settings = settings
        self.identities = identities
        self._store = None

    @property
    def store(self):
        if self._store is None:
            self._store = load_store_or_stop(self.settings.db_path)
        return self._store


# =============================================================================== ressources
@st.cache_resource(show_spinner=False)
def _cached_store(path, mtime):
    """Charge la base d'embeddings (rechargée si le fichier change)."""
    return EmbeddingStore.load(path, key=security.load_key())


@st.cache_resource(show_spinner="Chargement des modèles MTCNN + FaceNet (long la première fois)")
def load_models():
    from src.detection.detector import FaceDetector
    from src.recognition.embedder import FaceEmbedder
    return FaceDetector(), FaceEmbedder()


def load_store_or_stop(path):
    file = Path(path)
    if not file.is_file():
        st.error(f"Base d'embeddings introuvable : `{file}`", icon=":material/folder_off:")
        st.markdown(
            "Il faut d'abord créer la base :\n\n"
            "1. chacune lance `python -m src.recognition.train --out data/embeddings/<ID>.faceteam`\n"
            "2. on dépose les fichiers dans `data/embeddings/`, puis `python -m src.recognition.merge`\n\n"
            f"Ou indique un autre fichier `.faceteam` avec la variable d'environnement `{ENV_DB}`.")
        st.stop()
    try:
        return _cached_store(str(file), file.stat().st_mtime)
    except (RuntimeError, ValueError, OSError) as exc:
        st.error(f"Impossible de lire la base : {exc}", icon=":material/error:")
        st.stop()


def get_models():
    try:
        return load_models()
    except Exception as exc:   # PyTorch absent, poids non téléchargés, réseau coupé...
        st.error(f"Les modèles ne sont pas disponibles : {exc}", icon=":material/error:")
        st.stop()


def build_pipeline(store, settings, liveness):
    detector, embedder = get_models()
    recognizer = FaceRecognizer.from_store(store, threshold=settings.threshold)
    checker = LivenessChecker() if liveness else None
    return FacePipeline(recognizer, detector=detector, embedder=embedder, liveness=checker)


def get_session(store, settings):
    ss = st.session_state
    if ss.get("session") is None:
        ss.session = S.AttendanceSession(store.people(), title=settings.title)
    ss.session.title = settings.title
    ss.session.ensure_members(store.people())
    return ss.session


# =============================================================================== barre latérale
def sidebar_brand():
    """Logo (vraie image, donc toujours visible) + nom, en haut de la barre latérale."""
    with st.sidebar:
        logo, text = st.columns([1, 3], gap="small", vertical_alignment="center")
        if D.LOGO_PATH.is_file():
            logo.image(str(D.LOGO_PATH), width=64)
        text.markdown(D.brand_text_html(), unsafe_allow_html=True)


def _announce_changes(**values):
    """Petit message à l'écran quand on change une option (retour visuel). Rien à la première ouverture."""
    ss = st.session_state
    previous = ss.get("_options")
    ss["_options"] = values
    if previous is None:
        return
    labels = {"threshold": "Seuil de similarité", "liveness": "Anti-usurpation", "camera": "Caméra"}
    for key, value in values.items():
        if previous.get(key) != value and key in labels:
            shown = "activée" if value is True else "désactivée" if value is False else (
                f"{value:.2f}" if isinstance(value, float) else value)
            st.toast(f"{labels[key]} : {shown}", icon=":material/check_circle:")
            break


def sidebar_settings():
    ss = st.session_state
    if "pending_threshold" in ss:                 # seuil choisi par un clic sur un graphique
        ss["threshold"] = ss.pop("pending_threshold")

    db_path = os.environ.get(ENV_DB, str(config.DB_PATH))
    with st.sidebar.expander("Reconnaissance", expanded=True, icon=":material/target:"):
        threshold = st.slider(
            "Seuil de similarité", THRESHOLD_MIN, THRESHOLD_MAX, DEFAULT_THRESHOLD, 0.01, key="threshold",
            help="Plus haut = plus strict (moins d'inconnus acceptés, plus de membres refusés). "
                 "Astuce : sur la page « Données et évaluation », un clic sur la courbe règle le seuil.")
        liveness = st.toggle("Anti-usurpation (photo ou écran)", value=True, key="liveness",
                             help="Exige que le visage bouge de façon naturelle avant d'accepter la présence.")
        camera = int(st.number_input("Numéro de caméra", 0, 5, 0, key="camera",
                                     help="0 = webcam du PC. Essayez 1 ou 2 pour une caméra externe."))
    skip = 1 if liveness else 2                   # l'anti-usurpation a besoin de toutes les images
    _announce_changes(threshold=threshold, liveness=liveness, camera=camera)
    return Settings(db_path, SESSION_TITLE, threshold, liveness, skip, camera)


# =============================================================================== utilitaires
def _start():
    ss = st.session_state
    ss.running = True
    ss.pop("confirmed_at", None)                  # la liste devra être reconfirmée après ce contrôle
    if ss.get("session") is not None:
        ss.session.ended_at = None


def _stop():
    ss = st.session_state
    ss.running = False
    if ss.get("session") is not None:
        ss.session.finish()


def _reset_session():
    ss = st.session_state
    ss.running = False
    ss.session = None
    ss.serial = ss.get("serial", 0) + 1
    ss.notice = ("success", "Nouvelle séance prête.")


def _notify():
    ss = st.session_state
    notice = ss.get("notice")
    if notice:
        kind, text = notice
        icons = {"error": ":material/error:", "warning": ":material/warning:", "success": ":material/check_circle:"}
        {"error": st.error, "warning": st.warning, "success": st.success}.get(kind, st.info)(
            text, icon=icons.get(kind, ":material/info:"))
        ss.notice = None
    toast = ss.pop("toast", None)
    if toast:
        st.toast(toast, icon=":material/tune:")


def _apply_clicked_threshold(event, key):
    """Un clic sur une courbe règle le seuil de la barre latérale."""
    ss = st.session_state
    picked = analytics.selected_values(event, C.PICK, "Seuil")
    if not picked:
        return
    value = round(min(max(float(picked[0]), THRESHOLD_MIN), THRESHOLD_MAX), 2)
    if ss.get(f"last_pick_{key}") == value:
        return                                    # déjà traité : la sélection reste affichée au rerun suivant
    ss[f"last_pick_{key}"] = value
    if abs(value - float(ss.get("threshold", DEFAULT_THRESHOLD))) >= 0.005:
        ss["pending_threshold"] = value
        ss["toast"] = f"Seuil réglé à {value:.2f}"
        st.rerun()


class Panels:
    """Zones de la page mises à jour en direct (on ne redessine que ce qui change)."""

    def __init__(self, kpi, banner, roster, identities, running=False, query="", status="Tous"):
        self._targets = {"kpi": kpi, "banner": banner, "roster": roster}
        self._last = {}
        self.identities = identities
        self.running, self.query, self.status = running, query, status

    def _set(self, key, html):
        if self._last.get(key) != html:
            self._targets[key].markdown(html, unsafe_allow_html=True)
            self._last[key] = html

    def refresh(self, sess):
        self._set("kpi", D.kpi_html(sess))
        self._set("roster", D.roster_html(sess, self.identities, self.running, self.query, self.status))

    def banner(self, kind, text):
        self._set("banner", D.banner_html(kind, text))


# =============================================================================== page : direct
def page_live(ctx):
    ss = st.session_state
    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    sess = get_session(store, settings)
    _notify()

    kpi_ph = st.empty()
    col_start, col_new, _ = st.columns([2, 2, 4])
    with col_start:
        if ss.running:
            st.button("Arrêter le contrôle", icon=":material/stop_circle:", on_click=_stop, type="secondary",
                      width="stretch", key="btn_stop")
        else:
            st.button("Démarrer le contrôle", icon=":material/play_circle:", on_click=_start, type="primary",
                      width="stretch", key="btn_start")
    with col_new:
        with st.popover("Nouvelle séance", icon=":material/restart_alt:", width="stretch", disabled=bool(ss.running)):
            st.write("L'ancienne séance sera effacée si elle n'est pas exportée.")
            st.button("Confirmer", icon=":material/check:", on_click=_reset_session, key="btn_reset")

    left, right = st.columns([5, 3], gap="large")
    with left:
        banner_ph = st.empty()
        video_ph = st.empty()
    with right:
        st.markdown(D.section_html("Liste de la séance", "users", "c-blue"), unsafe_allow_html=True)
        roster_ph = st.empty()

    panels = Panels(kpi_ph, banner_ph, roster_ph, identities, bool(ss.running))
    panels.refresh(sess)
    panels.banner("idle", "Prêt : lancez le contrôle quand les étudiants sont devant la caméra." if not ss.running
                  else "Démarrage")
    if not ss.running:
        video_ph.markdown(D.empty_video_html(False), unsafe_allow_html=True)
        section_overview(sess, identities)
        section_validation(sess, identities)
        section_export(sess)
    else:
        video_ph.markdown(D.empty_video_html(True), unsafe_allow_html=True)
        run_loop(sess, store, settings, identities, panels, video_ph)


def run_loop(sess, store, settings, identities, panels, video_ph):
    ss = st.session_state
    pipeline = build_pipeline(store, settings, settings.liveness)
    capture = open_capture(settings.camera)
    if capture is None:
        ss.running = False
        ss.notice = ("error", f"Impossible d'ouvrir la caméra {settings.camera}. Vérifiez qu'aucune autre application "
                              "ne l'utilise, ou changez le numéro de caméra dans le menu de gauche.")
        st.rerun()

    max_frames = int(os.environ.get(ENV_MAX_FRAMES, "0") or 0) or None
    stream = iter_live(capture, pipeline, sess, skip=settings.skip, identities=identities, max_frames=max_frames)
    try:
        for live in stream:
            video_ph.image(live.image, channels="BGR", output_format="JPEG", width="stretch")
            if live.analyzed:
                panels.banner(*D.describe_state(live.results, identities))
                panels.refresh(sess)
    finally:
        stream.close()

    ss.running = False
    sess.finish()
    ss.notice = ("info", "Le flux caméra s'est arrêté.")
    st.rerun()


# --------------------------------------------------------------------------- séance arrêtée
def _arrival_rows(sess, identities):
    """Pour chaque membre : (nom, secondes après le début ou None, heure d'arrivée)."""
    arrived = sorted((sess.arrivals[p].time, p) for p in sess.members if p in sess.arrivals and sess.is_present(p))
    rows = [(display_name(p, identities), max((when - sess.started_at).total_seconds(), 0.0), when.strftime("%H:%M:%S"))
            for when, p in arrived]
    rows += [(display_name(p, identities), None, "") for p in sess.members if not sess.is_present(p)]
    return rows


def section_overview(sess, identities):
    """Résultat de la séance : qui est présent ou absent, puis deux graphiques."""
    summary = sess.summary()
    if not sess.members:
        return
    st.divider()
    st.markdown(D.section_html("Résultat de la séance", "activity", "c-violet"), unsafe_allow_html=True)
    present = [display_name(p, identities) for p in sess.present()]
    absent = [display_name(p, identities) for p in sess.absent()]
    st.markdown(f"**Présents ({len(present)}) :** {', '.join(present) or 'personne'}  \n"
                f"**Absents ({len(absent)}) :** {', '.join(absent) or 'personne'}")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.caption("Présents et absents")
        st.altair_chart(C.presence_donut(summary["present"], summary["absent"]), width="stretch")
    with right:
        st.caption("Qui est arrivé, et à quelle heure")
        st.altair_chart(C.arrivals_by_person_chart(_arrival_rows(sess, identities)), width="stretch")


def _apply_decision(sess, person, key):
    """L'enseignant change le choix d'une personne : la séance est mise à jour et la confirmation retirée."""
    st.session_state.pop("confirmed_at", None)
    sess.set_decision(person, st.session_state[key])


def _confirm_list():
    st.session_state["confirmed_at"] = (st.session_state.get("serial", 0), datetime.now())


def _is_confirmed():
    done = st.session_state.get("confirmed_at")
    return bool(done) and done[0] == st.session_state.get("serial", 0)


def section_validation(sess, identities):
    """Confirmation de l'enseignant : vérifier la présence de chaque personne, corriger, puis confirmer la liste.

    « Automatique » garde la décision de la reconnaissance ; « Valider présent » et « Marquer absent »
    sont des corrections manuelles (colonne « source » = manuel dans le CSV).
    """
    if not sess.members:
        return
    ss = st.session_state
    serial = ss.get("serial", 0)
    st.divider()
    st.markdown(D.section_html("Confirmation de l'enseignant", "user-check", "c-green"), unsafe_allow_html=True)
    st.caption("Vérifiez la présence de chaque personne. Corrigez si besoin (« Valider présent » ou « Marquer absent »), "
               "puis confirmez la liste. « Automatique » garde la décision de la reconnaissance.")
    for person in sess.members:
        key = f"decision_{serial}_{person}"
        label = sess.decision_label(person)
        present = sess.is_present(person)
        detail = ("Présent" if present else "Absent") + ("" if label == S.DECISION_AUTO else " · corrigé par l'enseignant")
        with st.container(border=True):
            info, choice = st.columns([2, 3], gap="medium", vertical_alignment="center")
            tone = "ft-b-in" if present else "ft-b-out"
            info.markdown(f'<div class="ft-name">{escape(display_name(person, identities))}</div>'
                          f'<span class="ft-badge {tone}" style="margin-left:0">{detail}</span>', unsafe_allow_html=True)
            choice.radio(display_name(person, identities), S.DECISIONS, index=S.DECISIONS.index(label), key=key,
                         horizontal=True, label_visibility="collapsed", on_change=_apply_decision, args=(sess, person, key))
    if _is_confirmed():
        when = ss["confirmed_at"][1]
        st.success(f"Liste de présence confirmée par l'enseignant à {when:%H:%M:%S}.", icon=":material/verified:")
    else:
        st.button("Confirmer la liste de présence", icon=":material/verified:", type="primary",
                  on_click=_confirm_list, key="btn_confirm")


def section_export(sess):
    """Export CSV de la liste confirmée par l'enseignant : un seul bouton, sans tableau."""
    st.divider()
    st.markdown(D.section_html("Export de la séance", "target", "c-green"), unsafe_allow_html=True)
    locked = bool(sess.members) and not _is_confirmed()
    if locked:
        st.caption("Confirmez d'abord la liste de présence ci-dessus : le CSV contient la liste confirmée par l'enseignant.")
    else:
        st.caption("Liste confirmée par l'enseignant : le CSV contient les présences confirmées.")
    excel = st.toggle("Format pour Excel en français (séparateur « ; »)", value=True, key="csv_excel")
    sep = CSV_SEP_EXCEL if excel else CSV_SEP_STANDARD
    st.download_button("Télécharger le CSV", icon=":material/download:", data=sess.to_csv_bytes(sep),
                       file_name=sess.default_filename(), mime="text/csv", type="primary", key="btn_download",
                       disabled=locked)


# =============================================================================== page : photo
def _decode(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def page_photo(ctx):
    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    sess = get_session(store, settings)
    st.caption("Identifie les visages d'une ou plusieurs photos (par exemple une photo de groupe). "
               "Une photo ne permet pas de vérifier que la personne est vivante : l'anti-usurpation est désactivé.")
    files = st.file_uploader("Glissez-déposez des photos ici, ou parcourez vos fichiers (JPG, PNG, BMP, WEBP)",
                             type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True, key="photo_files")
    images = [(f.name, f.getvalue()) for f in files or []]
    if not images:
        st.info("Importez une photo pour lancer l'analyse.", icon=":material/upload:")
        return

    pipeline = build_pipeline(store, settings, liveness=False)
    recognized = []
    for name, data in images:
        frame = _decode(data)
        st.divider()
        st.markdown(f"**{name}**")
        if frame is None:
            st.error("Image invalide : le fichier ne peut pas être lu.", icon=":material/broken_image:")
            continue
        with st.spinner("Analyse en cours..."):
            results = pipeline.process(frame)
        recognized.extend(r for r in results if r.confirmed)
        col_img, col_res = st.columns([3, 2], gap="large")
        with col_img:
            annotated = annotate(frame.copy(), results, identities=identities)
            st.image(annotated, channels="BGR", output_format="JPEG", width="stretch")
        with col_res:
            if not results:
                st.warning("Aucun visage détecté (trop petit, de profil ou trop sombre ?).", icon=":material/face_retouching_off:")
            else:
                st.markdown(D.face_cards_html([
                    (display_name(r.name, identities) if r.known else config.UNKNOWN_LABEL, r.name, r.score, r.known)
                    for r in results]), unsafe_allow_html=True)

    names = sorted({r.name for r in recognized})
    if names:
        st.divider()
        st.write(f"{len(names)} personne(s) reconnue(s) : " + ", ".join(display_name(n, identities) for n in names))
        if st.button("Ajouter ces personnes à la séance en cours", icon=":material/person_add:", key="btn_add_photo",
                     help="À utiliser seulement si l'enseignant a vu les personnes présentes : une photo peut être une usurpation."):
            sess.observe(recognized)
            st.success("Ajoutées à la séance. Retournez sur « Contrôle en direct » pour exporter.",
                       icon=":material/check_circle:")


# =============================================================================== page : données
def _objective_items(result, settings):
    """Les trois objectifs essentiels du cahier des charges : précision, FAR, FRR."""
    idx = int(np.argmin(np.abs(result["thresholds"] - settings.threshold)))
    far, frr, accuracy = float(result["far"][idx]), float(result["frr"][idx]), result["accuracy"]
    return [
        ("Précision globale", "target", "c-green", f"{accuracy:.1%}", "> 90 %", accuracy > D.TARGET_ACCURACY, accuracy),
        ("FAR (inconnus acceptés)", "shield-alert", "c-amber", f"{far:.1%}", "< 5 %", far < D.TARGET_FAR, None),
        ("FRR (membres refusés)", "user-x", "c-red", f"{frr:.1%}", "< 5 %", frr < D.TARGET_FRR, None),
    ]


def page_data(ctx):
    from src.evaluation.evaluate import evaluate

    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    _notify()

    try:
        result = evaluate(store, settings.threshold)
    except ValueError as exc:
        st.info(f"{exc} Il faut des photos d'inscription et de test pour afficher l'évaluation.", icon=":material/info:")
        return

    st.markdown(D.objective_cards_html(_objective_items(result, settings)), unsafe_allow_html=True)
    st.caption(f"Mesures au seuil {settings.threshold:.2f} sur {result['n_test']} photos de test ; "
               f"imposteurs : {result['impostor_source']}.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Taux d'erreur selon le seuil** (FAR et FRR)")
        st.caption("Cliquez sur un point pour appliquer ce seuil à toute l'application.")
        event = st.altair_chart(C.threshold_chart(result, settings.threshold), width="stretch",
                                on_select="rerun", selection_mode=[C.PICK], key="chart_threshold")
        _apply_clicked_threshold(event, "threshold")
        if result["eer"] is not None:
            st.caption(f"Point d'égale erreur (EER) : {result['eer']:.1%} au seuil {result['eer_threshold']:.2f}.")
    with right:
        labels = result["labels"]
        names = [display_name(x, identities) if x != config.UNKNOWN_LABEL else x for x in labels]
        st.markdown("**Erreurs de reconnaissance** (qui est pris pour qui)")
        st.caption("Lignes : personne réelle. Colonnes : personne prédite. Cliquez sur une case pour la détailler.")
        event = st.altair_chart(C.confusion_chart(result["confusion"], labels, names), width="stretch",
                                on_select="rerun", selection_mode=[C.PICK], key="chart_confusion")
        _confusion_detail(analytics.selected_pair(event, C.PICK, "Réel", "Prédit"), result, labels, names)


def _confusion_detail(pair, result, labels, names):
    if pair is None:
        st.info("Aucune case sélectionnée.", icon=":material/touch_app:")
        return
    real, predicted = pair
    if real not in names or predicted not in names:
        return
    i, j = names.index(real), names.index(predicted)
    count = int(result["confusion"][i][j])
    total = int(result["confusion"][i].sum())
    share = (count / total) if total else 0.0
    if i == j:
        st.success(f"{count} photo(s) de {real} reconnue(s) correctement, soit {share:.0%} de ses {total} photos.",
                   icon=":material/check_circle:")
    elif count == 0:
        st.info(f"Aucune photo de {real} n'a été prise pour {predicted}.", icon=":material/check:")
    else:
        st.warning(f"{count} photo(s) de {real} prise(s) pour {predicted} ({share:.0%} de ses {total} photos). "
                   "Ajoutez des photos variées ou relevez le seuil.", icon=":material/warning:")


# =============================================================================== point d'entrée
_PAGES = {"direct": page_live, "photo": page_photo, "data": page_data}
_HEADERS = {
    "direct": ("Contrôle d'assiduité", "Reconnaissance faciale intelligente"),
    "photo": ("Analyse de photo", "Vérifiez l'identité d'un étudiant à partir d'une image."),
    "data": ("Données et évaluation", "Visualisez et analysez les statistiques de présence."),
}


def main(page=None):
    """Point d'entrée. `page` (direct, photo, data) sert aux tests : il contourne la navigation."""
    st.set_page_config(page_title="FaceTeam · Contrôle d'assiduité", page_icon=":material/face:", layout="wide",
                       initial_sidebar_state="expanded")
    ss = st.session_state
    ss.setdefault("running", False)
    ss.setdefault("session", None)
    ss.setdefault("serial", 0)
    st.markdown(D.CSS, unsafe_allow_html=True)

    box = {}                                   # le contexte est créé après la barre latérale ; les pages le lisent ici
    current = None
    if page is None:
        pages = [
            st.Page(lambda: page_live(box["ctx"]), title=LIVE_TITLE, icon=":material/videocam:", url_path="direct", default=True),
            st.Page(lambda: page_photo(box["ctx"]), title=PHOTO_TITLE, icon=":material/image_search:", url_path="photo"),
            st.Page(lambda: page_data(box["ctx"]), title=DATA_TITLE, icon=":material/monitoring:", url_path="data"),
        ]
        current = st.navigation(pages, position="hidden")
    sidebar_brand()
    if page is None:
        for item in pages:
            st.sidebar.page_link(item, label=item.title, icon=item.icon)

    settings = sidebar_settings()
    st.sidebar.html(D.sidebar_footer_html(), unsafe_allow_javascript=True)   # droits + mode clair/sombre
    box["ctx"] = Context(settings, team_identities())

    if page is None:
        key = current.url_path if current.url_path in _PAGES else "direct"
        on_live, runner = key == "direct", current.run
    else:
        key, on_live, runner = page, page == "direct", (lambda: _PAGES[page](box["ctx"]))

    if not on_live:
        ss.running = False                      # on quitte la page de contrôle : la caméra est relâchée
    title, subtitle = _HEADERS[key]
    st.markdown(D.hero_html(title, subtitle, bool(ss.running), settings.title), unsafe_allow_html=True)
    runner()
