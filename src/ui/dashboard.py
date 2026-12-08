"""Éléments visuels de l'interface (HTML + CSS) : bandeau, indicateurs, liste de séance.

Toutes les fonctions retournent une chaîne HTML sur UNE ligne (pas d'indentation : en Markdown,
des lignes indentées deviendraient un bloc de code). Aucune émoticône : les pictogrammes sont des
SVG (src/ui/icons.py). Les couleurs s'adaptent au thème clair ou sombre grâce à `currentColor`.
Tout texte venant des données (noms, identifiants) est échappé.
"""
import math
import re
from html import escape

from src import config
from src.identities import display_name
from src.ui import session as S
from src.ui.icons import icon

# Objectifs du cahier des charges
TARGET_ACCURACY = 0.90   # précision > 90 %
TARGET_FAR = 0.05        # FAR < 5 %
TARGET_FRR = 0.05        # FRR < 5 %
TARGET_DELAY_S = 2.0     # temps de reconnaissance < 2 s
ROC_MIN, ROC_MAX = 0.30, 0.80   # plage de seuils étudiée

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
.block-container{padding-top:4.2rem;max-width:1400px}
.ft-hero{position:relative;overflow:hidden;border-radius:20px;padding:22px 28px;color:#fff;background:linear-gradient(120deg,#1e40af 0%,#4f46e5 55%,#7c3aed 100%);display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:14px;box-shadow:0 10px 30px -12px rgba(79,70,229,.55)}
.ft-hero:after{content:"";position:absolute;right:-60px;top:-80px;width:260px;height:260px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.22),transparent 70%)}
.ft-brand{display:flex;align-items:center;gap:16px;position:relative;z-index:1}
.ft-logo{width:50px;height:50px;border-radius:14px;display:grid;place-items:center;background:rgba(255,255,255,.18);backdrop-filter:blur(6px);border:1px solid rgba(255,255,255,.3)}
.ft-hero h1{margin:0;padding:0;font-size:1.6rem;font-weight:700;letter-spacing:-.02em;color:#fff;line-height:1.15}
.ft-hero p{margin:3px 0 0;font-size:.9rem;opacity:.9;color:#fff}
.ft-pill{position:relative;z-index:1;display:inline-flex;align-items:center;gap:8px;border-radius:999px;padding:7px 16px;font-weight:600;font-size:.8rem;letter-spacing:.06em;background:rgba(255,255,255,.2);color:#fff;border:1px solid rgba(255,255,255,.28)}
.ft-dot{width:9px;height:9px;border-radius:50%;background:#cbd5e1}
.ft-live .ft-dot{background:#f87171;animation:ft-pulse 1.3s infinite}
@keyframes ft-pulse{0%{box-shadow:0 0 0 0 rgba(248,113,113,.7)}100%{box-shadow:0 0 0 10px rgba(248,113,113,0)}}
.ft-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:6px 0 16px}
.ft-card{position:relative;border-radius:16px;padding:16px 18px;border:1px solid color-mix(in srgb,currentColor 13%,transparent);background:color-mix(in srgb,currentColor 4%,transparent);transition:transform .15s ease,box-shadow .15s ease}
.ft-card:hover{transform:translateY(-2px);box-shadow:0 10px 24px -14px rgba(0,0,0,.45)}
.ft-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.ft-label{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;opacity:.72;font-weight:600}
.ft-chip{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;flex:none}
.c-green{background:rgba(22,163,74,.15);color:#16a34a}.c-red{background:rgba(220,38,38,.14);color:#dc2626}
.c-blue{background:rgba(37,99,235,.15);color:#3b82f6}.c-violet{background:rgba(124,58,237,.16);color:#8b5cf6}
.c-amber{background:rgba(217,119,6,.16);color:#d97706}.c-gray{background:rgba(100,116,139,.18);color:#64748b}
.ft-value{font-size:2rem;font-weight:700;line-height:1.1;margin-top:10px;letter-spacing:-.02em}
.ft-sub{font-size:.8rem;opacity:.75;margin-top:4px}
.ft-ok{color:#16a34a}.ft-bad{color:#dc2626}.ft-warn{color:#d97706}
.ft-ring{position:absolute;right:16px;bottom:14px}
.ft-tag{display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:2px 9px;font-size:.72rem;font-weight:600;margin-top:6px}
.ft-tag.ok{background:rgba(22,163,74,.15);color:#16a34a}.ft-tag.bad{background:rgba(220,38,38,.14);color:#dc2626}
.ft-tag.todo{background:rgba(100,116,139,.18);color:inherit;opacity:.85}
.ft-bar{height:6px;border-radius:99px;background:color-mix(in srgb,currentColor 13%,transparent);margin-top:10px;overflow:hidden}
.ft-bar>span{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#16a34a,#22c55e);transition:width .4s ease}
.ft-banner{display:flex;align-items:center;gap:10px;border-radius:12px;padding:10px 14px;font-weight:600;margin-bottom:10px;border:1px solid transparent}
.ft-banner.idle{background:color-mix(in srgb,currentColor 6%,transparent);border-color:color-mix(in srgb,currentColor 14%,transparent)}
.ft-banner.ok{background:rgba(22,163,74,.14);border-color:rgba(22,163,74,.5)}
.ft-banner.warn{background:rgba(217,119,6,.14);border-color:rgba(217,119,6,.5)}
.ft-banner.alert{background:rgba(220,38,38,.14);border-color:rgba(220,38,38,.5)}
.ft-banner svg{flex:none}
.ft-empty{aspect-ratio:4/3;border-radius:18px;border:2px dashed color-mix(in srgb,currentColor 25%,transparent);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;text-align:center;padding:20px;background:radial-gradient(circle at 50% 35%,color-mix(in srgb,#6366f1 10%,transparent),transparent 65%)}
.ft-empty .ico{width:68px;height:68px;border-radius:20px;display:grid;place-items:center;background:rgba(99,102,241,.14);color:#6366f1}
.ft-empty .t{font-weight:700;font-size:1.1rem}
.ft-empty .s{opacity:.75;font-size:.9rem;max-width:36ch}
.ft-list{display:flex;flex-direction:column;gap:8px}
.ft-row{display:flex;align-items:center;gap:12px;padding:10px 12px;border-radius:14px;border:1px solid color-mix(in srgb,currentColor 12%,transparent);background:color-mix(in srgb,currentColor 3%,transparent);border-left:4px solid #94a3b8;transition:background .2s ease}
.ft-row.in{border-left-color:#16a34a;background:rgba(22,163,74,.07)}
.ft-avatar{width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.82rem;color:#fff;background:#64748b;flex:none}
.ft-row.in .ft-avatar{background:linear-gradient(135deg,#15803d,#22c55e)}
.ft-name{font-weight:600;line-height:1.2}
.ft-meta{font-size:.78rem;opacity:.72}
.ft-badge{margin-left:auto;display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:3px 11px;font-size:.74rem;font-weight:700;color:#fff;white-space:nowrap}
.ft-b-in{background:#15803d}.ft-b-out{background:#b91c1c}.ft-b-man{background:#1d4ed8}
.ft-ev{display:flex;align-items:center;gap:10px;font-size:.85rem;padding:7px 0;border-bottom:1px solid color-mix(in srgb,currentColor 9%,transparent)}
.ft-ev time{font-variant-numeric:tabular-nums;opacity:.6;flex:none;font-size:.8rem}
.ft-ev .ev-i{flex:none;display:grid;place-items:center}
.ft-ev .ev-ok{color:#16a34a}.ft-ev .ev-warn{color:#d97706}.ft-ev .ev-info{color:#3b82f6}.ft-ev .ev-gray{color:#64748b}
.ft-muted{opacity:.7;font-size:.85rem}
.ft-section{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.15rem;margin:6px 0 2px}
.ft-section .ft-chip{width:30px;height:30px}
.ft-side{display:flex;align-items:center;gap:8px;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;font-weight:700;opacity:.7;margin:14px 0 4px}
</style>
"""


# ----------------------------------------------------------------------------- textes
def initials(label):
    """Initiales pour l'avatar : 'ID_03' -> '03', 'Nom Prénom' -> 'NP', 'Asma' -> 'A'."""
    label = str(label).strip()
    match = re.fullmatch(r"(?i)id[_\- ]?(\d+)", label)
    if match:
        return match.group(1)[-2:].rjust(2, "0")
    words = [w for w in re.split(r"[\s_\-]+", label) if w]
    if not words:
        return "?"
    return "".join(w[0] for w in words[:2]).upper()


def describe_state(results, identities=None):
    """Résume la situation devant la caméra : (type de bandeau, texte)."""
    if not results:
        return "idle", "Aucun visage détecté : placez-vous face à la caméra."
    primary = max(results, key=lambda r: r.box[2] * r.box[3])
    if primary.liveness == "spoof":
        return "alert", "Photo ou écran détecté : présence refusée."
    if primary.liveness == "blurry":
        return "warn", "Image floue : approchez-vous ou améliorez la lumière."
    if not primary.known:
        return "warn", f"Visage inconnu (meilleure similarité {primary.score:.2f})."
    name = display_name(primary.name, identities)
    if primary.liveness == "collecting":
        return "warn", f"{name} : vérification de la vivacité, bougez légèrement la tête."
    if primary.confirmed:
        extra = f" (+{len(results) - 1} autre{'s' if len(results) > 2 else ''})" if len(results) > 1 else ""
        return "ok", f"{name} reconnu(e) : présence enregistrée, score {primary.score:.2f}{extra}."
    return "idle", f"{name} détecté(e)."


# ----------------------------------------------------------------------------- blocs HTML
def hero_html(title, subtitle, live):
    cls = "ft-pill ft-live" if live else "ft-pill"
    state = "EN DIRECT" if live else "ARRÊTÉ"
    return (f'<div class="ft-hero"><div class="ft-brand"><div class="ft-logo">{icon("scan-face", 28, 1.8)}</div>'
            f'<div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div></div>'
            f'<span class="{cls}"><span class="ft-dot"></span>{state}</span></div>')


def section_html(label, icon_name, color="c-blue"):
    return f'<div class="ft-section"><span class="ft-chip {color}">{icon(icon_name, 17)}</span>{escape(label)}</div>'


def sidebar_label_html(label, icon_name):
    return f'<div class="ft-side">{icon(icon_name, 15)}<span>{escape(label)}</span></div>'


def _card(label, icon_name, color, value, sub="", value_class="", extra=""):
    return (f'<div class="ft-card"><div class="ft-top"><div class="ft-label">{escape(label)}</div>'
            f'<span class="ft-chip {color}">{icon(icon_name, 18)}</span></div>'
            f'<div class="ft-value {value_class}">{value}</div><div class="ft-sub">{sub}</div>{extra}</div>')


def ring_html(rate, size=58):
    """Anneau de progression (SVG) pour le taux de présence."""
    radius = size / 2 - 6
    circumference = 2 * math.pi * radius
    offset = circumference * (1 - max(0.0, min(1.0, rate)))
    return (f'<svg class="ft-ring" width="{size}" height="{size}" viewBox="0 0 {size} {size}" aria-hidden="true">'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{radius}" fill="none" stroke="currentColor" stroke-opacity=".13" stroke-width="6"/>'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{radius}" fill="none" stroke="#3b82f6" stroke-width="6" stroke-linecap="round" '
            f'stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" transform="rotate(-90 {size / 2} {size / 2})" '
            f'style="transition:stroke-dashoffset .5s ease"/></svg>')


def _tag(kind, text):
    name = {"ok": "circle-check", "bad": "circle-x", "todo": "clock"}[kind]
    return f'<span class="ft-tag {kind}">{icon(name, 13, 2.2)}{escape(text)}</span>'


def kpi_html(session):
    """Cinq indicateurs : présents, absents, taux, délai de reconnaissance, alertes."""
    s = session.summary()
    delay = session.mean_delay_s()
    if delay is None:
        delay_value, delay_class, tag = "—", "", _tag("todo", "à mesurer")
    else:
        ok = delay < TARGET_DELAY_S
        delay_value, delay_class = f"{delay:.1f} s", "ft-ok" if ok else "ft-bad"
        tag = _tag("ok", "Objectif atteint") if ok else _tag("bad", "Objectif dépassé")
    cards = [
        _card("Présents", "user-check", "c-green", str(s["present"]), f'sur {s["total"]} attendus', "ft-ok"),
        _card("Absents", "user-x", "c-red", str(s["absent"]), "non détectés ou refusés", "ft-bad" if s["absent"] else ""),
        _card("Taux de présence", "percent", "c-blue", f'{s["rate"]:.0%}', "de la séance", extra=ring_html(s["rate"])),
        _card("Délai de reconnaissance", "timer", "c-violet", delay_value,
              f"objectif &lt; {TARGET_DELAY_S:g} s<br>{tag}", delay_class),
        _card("Anti-usurpation", "shield-alert", "c-amber", str(session.spoof_count),
              f"photo ou écran bloqué<br>{session.unknown_count} visage(s) inconnu(s)",
              "ft-warn" if session.spoof_count else ""),
    ]
    return '<div class="ft-kpis">' + "".join(cards) + "</div>"


def stat_cards_html(items):
    """Petites cartes d'information : items = [(libellé, icône, couleur, valeur, détail)]."""
    cards = [_card(label, icon_name, color, escape(str(value)), escape(detail)) for label, icon_name, color, value, detail in items]
    return '<div class="ft-kpis">' + "".join(cards) + "</div>"


def objective_cards_html(items):
    """Cartes « objectif du cahier des charges ».

    items : liste de (libellé, icône, couleur, valeur affichée, objectif affiché, état, progression 0-1)
    état : True (atteint), False (non atteint) ou None (à mesurer).
    """
    cards = []
    for label, icon_name, color, value, goal, state, progress in items:
        tag = _tag("todo", "à mesurer") if state is None else (_tag("ok", "Atteint") if state else _tag("bad", "Non atteint"))
        bar = ""
        if progress is not None:
            width = max(0.0, min(1.0, progress)) * 100
            fill = "linear-gradient(90deg,#16a34a,#22c55e)" if state else "linear-gradient(90deg,#dc2626,#f87171)"
            bar = f'<div class="ft-bar"><span style="width:{width:.0f}%;background:{fill}"></span></div>'
        cards.append(_card(label, icon_name, color, value, f"objectif {goal}<br>{tag}", extra=bar))
    return '<div class="ft-kpis">' + "".join(cards) + "</div>"


def banner_html(kind, text):
    name = {"idle": "scan-face", "ok": "circle-check", "warn": "triangle-alert", "alert": "shield-alert"}.get(kind, "scan-face")
    return f'<div class="ft-banner {escape(kind)}">{icon(name, 20)}<span>{escape(text)}</span></div>'


def empty_video_html(running=False):
    if running:
        name, title, sub = "timer", "Démarrage de la caméra", "Chargement des modèles lors du premier lancement."
    else:
        name, title, sub = "video", "Caméra arrêtée", "Cliquez sur « Démarrer le contrôle » pour lancer la reconnaissance."
    return (f'<div class="ft-empty"><div class="ico">{icon(name, 34, 1.7)}</div><div class="t">{title}</div>'
            f'<div class="s">{sub}</div></div>')


def roster_html(session, identities=None):
    """Liste de la séance : une ligne par personne, avec son statut."""
    rows = []
    for row in session.rows():
        person = row["identifiant"]
        name = display_name(person, identities)
        meta = escape(person) if name != person else ""
        if row["present"]:
            where = f'à {row["heure"]}'
            if row["score"] is not None:
                where += f' · score {row["score"]:.2f}'
            meta = (meta + " · " if meta else "") + escape(where)
            badge = (f'<span class="ft-badge ft-b-man">{icon("pen-line", 12, 2.4)}Présent (manuel)</span>'
                     if row["source"] == S.SOURCE_MANUAL
                     else f'<span class="ft-badge ft-b-in">{icon("circle-check", 12, 2.4)}Présent</span>')
            cls = "ft-row in"
        else:
            meta = (meta + " · " if meta else "") + ("refusé par l'enseignant" if row["source"] == S.SOURCE_MANUAL
                                                     else "non détecté")
            badge = f'<span class="ft-badge ft-b-out">{icon("circle-x", 12, 2.4)}Absent</span>'
            cls = "ft-row"
        rows.append(f'<div class="{cls}"><div class="ft-avatar">{escape(initials(name))}</div>'
                    f'<div><div class="ft-name">{escape(name)}</div><div class="ft-meta">{meta}</div></div>{badge}</div>')
    if not rows:
        return '<div class="ft-muted">Aucun étudiant dans la base d\'embeddings.</div>'
    return '<div class="ft-list">' + "".join(rows) + "</div>"


def events_html(session, identities=None, limit=12):
    """Journal des événements de la séance, du plus récent au plus ancien."""
    if not session.events:
        return '<div class="ft-muted">Aucun événement pour le moment.</div>'
    lines = []
    for event in reversed(session.events[-limit:]):
        when = event.time.strftime("%H:%M:%S")
        name = escape(display_name(event.person, identities)) if event.person else ""
        if event.kind == S.EVENT_ARRIVAL:
            glyph, tone, text = "circle-check", "ev-ok", f"{name} reconnu(e) (score {event.score:.2f})"
        elif event.kind == S.EVENT_SPOOF:
            glyph, tone = "shield-alert", "ev-warn"
            text = "Photo ou écran bloqué" + (f" (visage de {name})" if name else "")
        elif event.kind == S.EVENT_UNKNOWN:
            glyph, tone, text = "circle-help", "ev-gray", f"Visage {escape(config.UNKNOWN_LABEL.lower())} devant la caméra"
        else:
            verdict = "présent" if event.detail == S.CSV_PRESENT else "absent"
            glyph, tone, text = "pen-line", "ev-info", f"Enseignant : {name} marqué(e) {verdict}"
        lines.append(f'<div class="ft-ev"><time>{when}</time><span class="ev-i {tone}">{icon(glyph, 16)}</span>'
                     f'<span>{text}</span></div>')
    return "".join(lines)
