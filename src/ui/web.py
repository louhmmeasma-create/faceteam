"""Interface web FaceTeam (Streamlit) : contrôle d'assiduité par reconnaissance faciale.

Lancement (depuis la racine du projet) :
    streamlit run src/ui/streamlit_app.py

Pages (barre de navigation en haut) :
    Contrôle en direct   : « Démarrer le contrôle », présents/absents en direct, validation par
                           l'enseignant, graphiques de séance, export CSV
    Analyse de photo     : identifier les visages d'une photo (photo de groupe)
    Données et évaluation: objectifs du cahier des charges, courbes FAR/FRR et ROC cliquables
                           (un clic règle le seuil), distribution des scores, matrice de confusion
    Aide                 : mode d'emploi, vie privée, limites

La logique (séance, flux vidéo, HTML, graphiques) est dans session.py, live.py, dashboard.py et
charts.py ; ce fichier ne fait que les relier à Streamlit. Aucun emoji : icônes SVG et Material.
"""
import io
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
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
HELP_TITLE = "Aide"

SRC_CAMERA = "Webcam"
SRC_VIDEO = "Fichier vidéo (démo)"
SEPARATORS = {"Virgule ( , )": ",", "Point-virgule ( ; ), pour Excel en français": ";"}
ENV_DB = "FACETEAM_DB"                    # chemin de la base (tests et démonstrations)
ENV_MAX_FRAMES = "FACETEAM_MAX_FRAMES"    # arrête le flux après N images (tests et démonstrations)
THRESHOLD_MIN, THRESHOLD_MAX = 0.30, 0.80


@dataclass
class Settings:
    db_path: str
    title: str
    threshold: float
    liveness: bool
    skip: int
    source: str
    camera: int
    video_path: str
    show_names: bool
    debug: bool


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
            "Ou indique un autre fichier `.faceteam` dans le menu de gauche.")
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
def _side(label, icon_name):
    st.sidebar.markdown(D.sidebar_label_html(label, icon_name), unsafe_allow_html=True)


def sidebar_settings():
    ss = st.session_state
    sb = st.sidebar
    if "pending_threshold" in ss:                 # seuil choisi par un clic sur un graphique
        ss["threshold"] = ss.pop("pending_threshold")

    _side("Séance", "clock")
    title = sb.text_input("Intitulé", value="Contrôle d'assiduité", key="title")

    _side("Base d'embeddings", "lock")
    db_path = sb.text_input("Fichier .faceteam", value=os.environ.get(ENV_DB, str(config.DB_PATH)), key="db_path")

    _side("Reconnaissance", "target")
    threshold = sb.slider(
        "Seuil de similarité", THRESHOLD_MIN, THRESHOLD_MAX, float(config.MATCH_THRESHOLD), 0.01, key="threshold",
        help="Plus haut = plus strict (moins d'inconnus acceptés, plus de membres refusés). "
             "Astuce : sur la page « Données et évaluation », un clic sur une courbe règle le seuil.")
    liveness = sb.toggle("Anti-usurpation (photo ou écran)", value=True, key="liveness",
                         help="Exige que le visage bouge de façon naturelle avant d'accepter la présence.")
    skip = sb.slider("Analyser 1 image sur", 1, 6, 2, key="skip",
                     help="Plus grand = plus fluide sur un PC lent, mais réaction plus lente.")

    _side("Source vidéo", "video")
    source = sb.radio("Source", [SRC_CAMERA, SRC_VIDEO], key="source", label_visibility="collapsed")
    camera, video_path = 0, ""
    if source == SRC_CAMERA:
        camera = int(sb.number_input("Numéro de caméra", 0, 5, 0, key="camera",
                                     help="0 = webcam du PC. Essayez 1 ou 2 pour une caméra externe."))
    else:
        video_path = sb.text_input("Chemin de la vidéo", key="video_path",
                                   help="Pour tester sans webcam (ex. une vidéo de test anti-usurpation).")

    _side("Affichage", "users")
    has_names = bool(load_identities())
    show_names = sb.toggle("Afficher les noms", value=has_names, disabled=not has_names, key="show_names",
                           help="Lit data/identites.csv (fichier local, jamais envoyé sur GitHub).")
    if not has_names:
        sb.caption("Pas de data/identites.csv : les identifiants anonymes sont affichés.")
    debug = sb.toggle("Mode calibrage", value=False, key="debug",
                      help="Affiche le score de mouvement sur la vidéo (réglage de l'anti-usurpation).")
    return Settings(db_path, title, threshold, liveness, skip, source, camera, video_path, show_names, debug)


# =============================================================================== utilitaires
def _start():
    ss = st.session_state
    ss.running = True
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
    if abs(value - float(ss.get("threshold", config.MATCH_THRESHOLD))) >= 0.005:
        ss["pending_threshold"] = value
        ss["toast"] = f"Seuil réglé à {value:.2f}"
        st.rerun()


class Panels:
    """Zones de la page mises à jour en direct (on ne redessine que ce qui change)."""

    def __init__(self, kpi, banner, roster, events, identities):
        self._targets = {"kpi": kpi, "banner": banner, "roster": roster, "events": events}
        self._last = {}
        self.identities = identities

    def _set(self, key, html):
        if self._last.get(key) != html:
            self._targets[key].markdown(html, unsafe_allow_html=True)
            self._last[key] = html

    def refresh(self, sess):
        self._set("kpi", D.kpi_html(sess))
        self._set("roster", D.roster_html(sess, self.identities))
        self._set("events", D.events_html(sess, self.identities))

    def banner(self, kind, text):
        self._set("banner", D.banner_html(kind, text))


# =============================================================================== page : direct
def page_live(ctx):
    ss = st.session_state
    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    sess = get_session(store, settings)
    _notify()

    kpi_ph = st.empty()
    col_start, col_new, col_hint = st.columns([2, 2, 5])
    with col_start:
        if ss.running:
            st.button("Arrêter le contrôle", icon=":material/stop_circle:", on_click=_stop, type="secondary",
                      width="stretch", key="btn_stop")
        else:
            st.button("Démarrer le contrôle", icon=":material/play_circle:", on_click=_start, type="primary",
                      width="stretch", key="btn_start")
    with col_new:
        with st.popover("Nouvelle séance", icon=":material/restart_alt:", width="stretch", disabled=bool(ss.running)):
            st.write("L'ancienne séance sera effacée si elle n'est pas enregistrée.")
            st.button("Confirmer", icon=":material/check:", on_click=_reset_session, key="btn_reset")
    with col_hint:
        st.caption("Les étudiants se placent devant la caméra, un par un. Changer un réglage à gauche "
                   "relance l'analyse sans perdre la séance." if ss.running else
                   "Réglez le seuil et la source à gauche, puis démarrez. "
                   "Après l'arrêt, validez la liste et exportez le CSV.")

    left, right = st.columns([5, 3], gap="large")
    with left:
        banner_ph = st.empty()
        video_ph = st.empty()
        latency_ph = st.empty()
    with right:
        st.markdown(D.section_html("Liste de la séance", "users", "c-blue"), unsafe_allow_html=True)
        roster_ph = st.empty()
        with st.expander("Journal des événements", expanded=True, icon=":material/history:"):
            events_ph = st.empty()

    panels = Panels(kpi_ph, banner_ph, roster_ph, events_ph, identities)
    panels.refresh(sess)
    panels.banner("idle", "Prêt : lancez le contrôle quand les étudiants sont devant la caméra." if not ss.running
                  else "Démarrage")
    if not ss.running:
        video_ph.markdown(D.empty_video_html(False), unsafe_allow_html=True)
        section_overview(sess)
        section_validation(sess, identities, panels)
        section_export(sess)
    else:
        video_ph.markdown(D.empty_video_html(True), unsafe_allow_html=True)
        run_loop(sess, store, settings, identities, panels, video_ph, latency_ph)


def run_loop(sess, store, settings, identities, panels, video_ph, latency_ph):
    ss = st.session_state
    pipeline = build_pipeline(store, settings, settings.liveness)
    source = settings.camera if settings.source == SRC_CAMERA else settings.video_path.strip().strip('"')
    capture = open_capture(source) if source != "" else None
    if capture is None:
        ss.running = False
        what = f"la caméra {settings.camera}" if settings.source == SRC_CAMERA else f"la vidéo « {source} »"
        ss.notice = ("error", f"Impossible d'ouvrir {what}. Vérifiez qu'aucune autre application ne l'utilise, "
                              "ou changez le numéro de caméra dans le menu de gauche.")
        st.rerun()

    max_frames = int(os.environ.get(ENV_MAX_FRAMES, "0") or 0) or None
    stream = iter_live(capture, pipeline, sess, skip=settings.skip, identities=identities,
                       debug=settings.debug, max_frames=max_frames,
                       loop_video=settings.source == SRC_VIDEO)
    last_latency = None
    try:
        for live in stream:
            video_ph.image(live.image, channels="BGR", output_format="JPEG", width="stretch")
            if live.analyzed:
                panels.banner(*D.describe_state(live.results, identities))
                panels.refresh(sess)
                shown = round(live.latency_ms / 10) * 10
                if shown != last_latency:
                    latency_ph.markdown(f'<div class="ft-muted">Analyse : {live.latency_ms:.0f} ms par image</div>',
                                        unsafe_allow_html=True)
                    last_latency = shown
    finally:
        stream.close()

    ss.running = False
    sess.finish()
    ss.notice = ("info", "Le flux vidéo est terminé." if settings.source == SRC_VIDEO
                 else "Le flux caméra s'est arrêté.")
    st.rerun()


# --------------------------------------------------------------------------- séance arrêtée
def section_overview(sess):
    summary = sess.summary()
    if not sess.has_activity() and not summary["present"]:
        return
    st.divider()
    st.markdown(D.section_html("Vue d'ensemble de la séance", "activity", "c-violet"), unsafe_allow_html=True)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.caption("Présents et absents")
        st.altair_chart(C.presence_donut(summary["present"], summary["absent"]), width="stretch")
    with right:
        st.caption("Arrivées au fil du temps")
        if sess.arrivals:
            st.altair_chart(C.arrivals_chart(sess.timeline()), width="stretch")
        else:
            st.info("Aucune arrivée enregistrée pour le moment.", icon=":material/hourglass_empty:")


def section_validation(sess, identities, panels):
    st.divider()
    st.markdown(D.section_html("Validation par l'enseignant", "pen-line", "c-blue"), unsafe_allow_html=True)
    st.caption("La reconnaissance propose une liste ; l'enseignant garde la décision finale. "
               "Corrigez si besoin (élève reconnu à tort, élève présent mais non détecté).")
    rows = sess.rows()
    frame = pd.DataFrame({
        "Étudiant": [display_name(r["identifiant"], identities) for r in rows],
        "Identifiant": [r["identifiant"] for r in rows],
        "Détection": [(f"à {r['heure']} (score {r['score']:.2f})" if r["detecte"] else "non détecté") for r in rows],
        "Décision": [r["decision"] for r in rows],
    })
    edited = st.data_editor(
        frame, hide_index=True, width="stretch", key=f"validation_{st.session_state.get('serial', 0)}",
        disabled=["Étudiant", "Identifiant", "Détection"],
        column_config={"Décision": st.column_config.SelectboxColumn(
            "Décision de l'enseignant", options=list(S.DECISIONS), required=True,
            help="Automatique = on garde le résultat de la reconnaissance.")})
    changed = False
    for identifier, decision in zip(edited["Identifiant"], edited["Décision"]):
        if sess.decision_label(identifier) != decision:
            sess.set_decision(identifier, decision)
            changed = True
    if changed:
        panels.refresh(sess)


def section_export(sess):
    st.divider()
    st.markdown(D.section_html("Export de la séance", "target", "c-green"), unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        label = st.selectbox("Séparateur du fichier CSV", list(SEPARATORS), key="csv_sep")
    sep = SEPARATORS[label]
    with c2:
        st.write("")
        st.download_button("Télécharger le CSV", icon=":material/download:", data=sess.to_csv_bytes(sep),
                           file_name=sess.default_filename(), mime="text/csv", type="primary",
                           width="stretch", key="btn_download")
    preview = pd.read_csv(io.StringIO(sess.to_csv(",")), dtype=str, keep_default_na=False)
    st.dataframe(preview, hide_index=True, width="stretch")
    if st.button("Enregistrer dans le dossier logs/sessions/", icon=":material/save:", key="btn_save"):
        path = sess.save(sep=sep)
        st.success(f"Séance enregistrée : `{path}`", icon=":material/check_circle:")


# =============================================================================== page : photo
def _decode(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def page_photo(ctx):
    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    sess = get_session(store, settings)
    st.markdown(D.section_html("Analyse de photo", "image", "c-blue"), unsafe_allow_html=True)
    st.caption("Identifie les visages d'une ou plusieurs photos (par exemple une photo de groupe). "
               "Une photo ne permet pas de vérifier que la personne est vivante : l'anti-usurpation est désactivé.")
    files = st.file_uploader("Importer des photos", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True, key="photo_files")
    with st.expander("Ou prendre une photo avec la caméra", icon=":material/photo_camera:"):
        shot = st.camera_input("Photo", key="photo_cam", label_visibility="collapsed")
    images = [(f.name, f.getvalue()) for f in files or []]
    if shot is not None:
        images.append(("photo caméra", shot.getvalue()))
    if not images:
        st.info("Importez une photo pour lancer l'analyse.", icon=":material/upload:")
        return

    pipeline = build_pipeline(store, settings, liveness=False)
    recognized = []
    for name, data in images:
        frame = _decode(data)
        st.markdown(f"**{name}**")
        if frame is None:
            st.error("Image illisible.", icon=":material/broken_image:")
            continue
        results = pipeline.process(frame)
        recognized.extend(r for r in results if r.confirmed)
        col_img, col_tab = st.columns([3, 2], gap="large")
        with col_img:
            annotated = annotate(frame.copy(), results, debug=settings.debug, identities=identities)
            st.image(annotated, channels="BGR", output_format="JPEG", width="stretch")
        with col_tab:
            if not results:
                st.warning("Aucun visage détecté (trop petit, de profil ou trop sombre ?).", icon=":material/face_retouching_off:")
            else:
                table = pd.DataFrame({
                    "Identité": [display_name(r.name, identities) if r.known else config.UNKNOWN_LABEL for r in results],
                    "Similarité": [float(r.score) for r in results],
                    "Verdict": ["Reconnu" if r.known else "Inconnu" for r in results],
                })
                st.dataframe(table, hide_index=True, width="stretch", column_config={
                    "Similarité": st.column_config.ProgressColumn("Similarité", min_value=0.0, max_value=1.0, format="%.2f")})

    names = sorted({r.name for r in recognized})
    if names:
        st.divider()
        st.write(f"{len(names)} personne(s) reconnue(s) : " + ", ".join(display_name(n, identities) for n in names))
        if st.button("Ajouter ces personnes à la séance en cours", icon=":material/person_add:", key="btn_add_photo",
                     help="À utiliser seulement si l'enseignant a vu les personnes présentes : une photo peut être une usurpation."):
            sess.observe(recognized)
            st.success("Ajoutées à la séance. Retournez sur « Contrôle en direct » pour valider et exporter.",
                       icon=":material/check_circle:")


# =============================================================================== page : données
def _objective_items(result, settings, sess):
    idx = int(np.argmin(np.abs(result["thresholds"] - settings.threshold)))
    far, frr, accuracy = float(result["far"][idx]), float(result["frr"][idx]), result["accuracy"]
    delay = sess.mean_delay_s()
    delay_value = "à mesurer" if delay is None else f"{delay:.1f} s"
    return [
        ("Précision globale", "target", "c-green", f"{accuracy:.1%}", "> 90 %", accuracy > D.TARGET_ACCURACY, accuracy),
        ("FAR", "shield-alert", "c-amber", f"{far:.1%}", "< 5 %", far < D.TARGET_FAR, None),
        ("FRR", "user-x", "c-red", f"{frr:.1%}", "< 5 %", frr < D.TARGET_FRR, None),
        ("Temps de reconnaissance", "timer", "c-violet", delay_value, "< 2 s",
         None if delay is None else delay < D.TARGET_DELAY_S, None),
        ("Usurpations bloquées", "lock", "c-blue", str(sess.spoof_count), "100 % bloquées", None, None),
    ]


def page_data(ctx):
    from src.evaluation.evaluate import evaluate

    store, settings, identities = ctx.store, ctx.settings, ctx.identities
    sess = get_session(store, settings)
    _notify()
    st.markdown(D.section_html("Données et évaluation", "activity", "c-blue"), unsafe_allow_html=True)

    counts = analytics.photo_counts(store, identities)
    unknown = int((store.names == config.UNKNOWN_FOLDER).sum())
    st.markdown(D.stat_cards_html([
        ("Personnes", "users", "c-blue", len(counts), "dans la base"),
        ("Inscription", "camera", "c-green", int(counts["Inscription"].sum()),
         f"cible {config.ENROLL_MIN} à {config.ENROLL_MAX} par personne"),
        ("Test", "image", "c-amber", int(counts["Test"].sum()),
         f"cible {config.TEST_MIN} à {config.TEST_MAX} par personne"),
        ("Inconnus", "circle-help", "c-gray", unknown, "pour mesurer le FAR"),
    ]), unsafe_allow_html=True)

    try:
        result = evaluate(store, settings.threshold)
    except ValueError as exc:
        st.info(str(exc), icon=":material/info:")
        result = None

    if result is not None:
        st.markdown(D.objective_cards_html(_objective_items(result, settings, sess)), unsafe_allow_html=True)
        st.caption(f"Mesures au seuil {settings.threshold:.2f} sur {result['n_test']} photos de test ; "
                   f"imposteurs : {result['impostor_source']}.")

    tab_curves, tab_scores, tab_errors, tab_data = st.tabs([
        ":material/tune: Seuil et ROC", ":material/bar_chart: Scores", ":material/grid_on: Erreurs",
        ":material/folder: Jeu de données"])

    with tab_curves:
        if result is None:
            st.info("Il faut des photos d'inscription et de test pour tracer les courbes.", icon=":material/info:")
        else:
            st.caption("Survolez pour lire les valeurs. Cliquez sur un point pour appliquer ce seuil à toute l'application.")
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("**Taux d'erreur selon le seuil** (FAR et FRR)")
                event = st.altair_chart(C.threshold_chart(result, settings.threshold), width="stretch",
                                        on_select="rerun", selection_mode=[C.PICK], key="chart_threshold")
                _apply_clicked_threshold(event, "threshold")
                if result["eer"] is not None:
                    st.caption(f"Point d'égale erreur (EER) : {result['eer']:.1%} au seuil {result['eer_threshold']:.2f}.")
            with right:
                st.markdown("**Courbe ROC** (zone verte : objectif du cahier des charges)")
                event = st.altair_chart(C.roc_chart(result, settings.threshold), width="stretch",
                                        on_select="rerun", selection_mode=[C.PICK], key="chart_roc")
                _apply_clicked_threshold(event, "roc")

    with tab_scores:
        distributions = analytics.score_distributions(store)
        if distributions is None:
            st.info("Il faut des photos d'inscription et de test.", icon=":material/info:")
        else:
            genuine, impostors, source = distributions
            st.caption("Plus les deux courbes sont séparées, plus le système distingue bien les personnes. "
                       "Le seuil (violet) doit tomber dans la vallée entre les deux.")
            st.altair_chart(C.score_chart(genuine, impostors, settings.threshold, source), width="stretch")
            c1, c2, c3 = st.columns(3)
            c1.metric("Similarité moyenne, bonne personne", f"{genuine.mean():.2f}")
            c2.metric(f"Similarité moyenne, imposteurs ({source})", f"{impostors.mean():.2f}")
            c3.metric("Écart entre les deux", f"{genuine.mean() - impostors.mean():.2f}")

    with tab_errors:
        if result is None:
            st.info("Il faut des photos d'inscription et de test.", icon=":material/info:")
        else:
            labels = result["labels"]
            names = [display_name(x, identities) if x != config.UNKNOWN_LABEL else x for x in labels]
            st.caption("Lignes : personne réelle. Colonnes : personne prédite. Cliquez sur une case pour la détailler.")
            left, right = st.columns([3, 2], gap="large")
            with left:
                event = st.altair_chart(C.confusion_chart(result["confusion"], labels, names), width="stretch",
                                        on_select="rerun", selection_mode=[C.PICK], key="chart_confusion")
            with right:
                pair = analytics.selected_pair(event, C.PICK, "Réel", "Prédit")
                _confusion_detail(pair, result, labels, names)

    with tab_data:
        st.caption("Cliquez sur une barre pour voir les résultats de la personne.")
        event = st.altair_chart(C.photos_chart(counts), width="stretch", on_select="rerun",
                                selection_mode=[C.PICK], key="chart_photos")
        chosen = analytics.selected_values(event, C.PICK, "Identifiant")
        if chosen and result is not None and chosen[0] in result["per_class"]:
            m = result["per_class"][chosen[0]]
            st.markdown(f"**{display_name(chosen[0], identities)}**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Précision", f"{m['precision']:.0%}")
            c2.metric("Rappel", f"{m['recall']:.0%}")
            c3.metric("F1", f"{m['f1']:.0%}")
            c4.metric("Photos de test", m["support"])
        st.dataframe(counts, hide_index=True, width="stretch", column_config={
            "Inscription": st.column_config.ProgressColumn("Inscription", min_value=0, max_value=config.ENROLL_MAX, format="%d"),
            "Test": st.column_config.ProgressColumn("Test", min_value=0, max_value=config.TEST_MAX, format="%d"),
            "Conforme": st.column_config.CheckboxColumn("Conforme au cahier")})

    report = config.FIGURES_DIR / "rapport_evaluation.txt"
    if report.is_file():
        with st.expander("Dernier rapport enregistré (python -m src.evaluation.evaluate)", icon=":material/description:"):
            st.code(report.read_text(encoding="utf-8"), language="text")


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


# =============================================================================== page : aide
def page_help(ctx=None):
    st.markdown(D.section_html("Aide", "circle-help", "c-blue"), unsafe_allow_html=True)
    st.markdown("""
#### Faire un contrôle
1. Dans le menu de gauche, vérifiez le fichier `.faceteam` et la source vidéo.
2. Cliquez sur **Démarrer le contrôle**. Les étudiants passent un par un devant la caméra, face à elle, à 50 cm – 1 m.
3. Un étudiant est compté présent quand il est reconnu **et** que son visage bouge naturellement (anti-usurpation).
4. Cliquez sur **Arrêter le contrôle**, corrigez si besoin dans le tableau de validation, puis téléchargez le CSV.

#### Choisir le seuil
Sur la page **Données et évaluation**, les courbes sont cliquables : un clic sur un point règle le seuil de toute l'application.
Visez FAR et FRR sous 5 % (zone verte de la courbe ROC).

#### Ce que contient le CSV
`date`, `heure`, `identifiant`, `statut` (present ou absent), `score`, `source` (auto ou manuel). Aucune image n'est enregistrée.

#### Vie privée
Les photos restent chez leur propriétaire ; seuls des vecteurs (`.faceteam`) sont partagés.
Les identifiants sont anonymes (`ID_01`, `ID_02`...) ; les noms viennent de `data/identites.csv`, un fichier local jamais envoyé sur GitHub.
Chaque personne photographiée, y compris les « inconnus », doit avoir donné son accord.

#### Limites à connaître
- L'anti-usurpation est une heuristique : elle bloque une photo tenue immobile, pas une vidéo rejouée.
- Les performances baissent avec une lumière faible, un fort angle du visage ou un masque.
- Avec peu de personnes, les chiffres de précision sont indicatifs.
""")


# =============================================================================== point d'entrée
_PAGES = {"direct": page_live, "photo": page_photo, "data": page_data, "help": page_help}


def main(page=None):
    """Point d'entrée. `page` (direct, photo, data, help) sert aux tests : il contourne la navigation."""
    st.set_page_config(page_title="FaceTeam · Contrôle d'assiduité", page_icon=":material/face:", layout="wide",
                       initial_sidebar_state="expanded")
    ss = st.session_state
    ss.setdefault("running", False)
    ss.setdefault("session", None)
    ss.setdefault("serial", 0)
    st.markdown(D.CSS, unsafe_allow_html=True)

    settings = sidebar_settings()
    ctx = Context(settings, load_identities() if settings.show_names else {})
    hero_ph = st.empty()

    if page is None:
        pages = [
            st.Page(lambda: page_live(ctx), title=LIVE_TITLE, icon=":material/videocam:", url_path="direct", default=True),
            st.Page(lambda: page_photo(ctx), title=PHOTO_TITLE, icon=":material/image_search:", url_path="photo"),
            st.Page(lambda: page_data(ctx), title=DATA_TITLE, icon=":material/monitoring:", url_path="data"),
            st.Page(lambda: page_help(ctx), title=HELP_TITLE, icon=":material/help:", url_path="aide"),
        ]
        current = st.navigation(pages, position="top")
        on_live, runner = current.title == LIVE_TITLE, current.run
    else:
        on_live, runner = page == "direct", (lambda: _PAGES[page](ctx))

    if not on_live:
        ss.running = False                      # on quitte la page de contrôle : la caméra est relâchée
    hero_ph.markdown(D.hero_html(settings.title, "Reconnaissance faciale · ENSA Fès · MTCNN + FaceNet",
                                 bool(ss.running)), unsafe_allow_html=True)
    runner()
