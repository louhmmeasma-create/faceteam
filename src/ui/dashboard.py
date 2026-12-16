"""Éléments visuels de l'interface (HTML + CSS) : bandeau, indicateurs, liste de séance.

Identité visuelle « Dusty Mauve & Sauge » : mauve poussiéreux, rose bois de rose, sauge, champagne,
fond ivoire. Toutes les fonctions retournent une chaîne HTML sur UNE ligne (pas d'indentation : en
Markdown, des lignes indentées deviendraient un bloc de code). Aucune émoticône : les pictogrammes
sont des SVG (src/ui/icons.py). Tout texte venant des données (noms, identifiants) est échappé.
"""
import math
import re
from datetime import datetime
from html import escape
from pathlib import Path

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

# Palette du cahier de design (identique aux variables CSS de CSS ci-dessous)
LIGHT = {"fond": "#F7F6FA", "carte": "#FFFFFF", "barre": "#11152E", "accent": "#7556A8", "rose": "#D98AA5",
         "texte": "#202238", "bordure": "#E7E4ED"}
DARK = {"fond": "#11121C", "carte": "#1D1C2B", "barre": "#17152B", "accent": "#A78BFA", "rose": "#E69AB5",
        "texte": "#F5F3FA", "bordure": "#343146", "panneau": "#252338", "texte2": "#AAA6BC"}

LOGO_PATH = Path(__file__).parent / "assets" / "logo.png"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
/* ============ thèmes : toutes les couleurs passent par ces variables ============ */
:root{--bg:#F7F6FA;--card:#FFFFFF;--panel:#F1EEF8;--side-bg:linear-gradient(180deg,#11152E 0%,#161339 100%);--accent:#7556A8;--accent2:#D98AA5;--btn:#6650A4;--btn-h:#54408C;--text:#202238;--muted:#6B6880;--border:#E7E4ED;--dash:rgba(117,86,168,.45);--soft:rgba(117,86,168,.12);--shadow:0 1px 2px rgba(32,34,56,.05),0 10px 26px -18px rgba(32,34,56,.25);--ok:#2E7D57;--ok-bg:rgba(46,125,87,.12);--ok-line:rgba(46,125,87,.35);--bad:#B04A66;--bad-bg:rgba(217,138,165,.18);--bad-line:rgba(217,138,165,.55);--warn:#8A6A1F;--warn-bg:rgba(214,170,80,.18);--warn-line:rgba(214,170,80,.5);--ease:cubic-bezier(.2,.7,.2,1)}
:root[data-theme="dark"]{--bg:#11121C;--card:#1D1C2B;--panel:#252338;--side-bg:linear-gradient(180deg,#17152B 0%,#1A1733 100%);--accent:#A78BFA;--accent2:#E69AB5;--btn:#7C5FD0;--btn-h:#6A4DBE;--text:#F5F3FA;--muted:#AAA6BC;--border:#343146;--dash:rgba(167,139,250,.5);--soft:rgba(167,139,250,.16);--shadow:0 1px 2px rgba(0,0,0,.4),0 12px 30px -18px rgba(0,0,0,.8);--ok:#6FD0A0;--ok-bg:rgba(111,208,160,.14);--ok-line:rgba(111,208,160,.4);--bad:#F0A0B8;--bad-bg:rgba(230,154,181,.14);--bad-line:rgba(230,154,181,.4);--warn:#E8C77A;--warn-bg:rgba(232,199,122,.14);--warn-line:rgba(232,199,122,.4)}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg);color:var(--text);font-family:'Inter','Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
.block-container{padding-top:1.4rem;max-width:1400px}
header[data-testid="stHeader"]{background:transparent;color:var(--text)}
h1,h2,h3,h4,[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,[data-testid="stMain"] [data-testid="stWidgetLabel"] *{color:var(--text)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted);opacity:1}
hr{border-color:var(--border)}
/* ============ barre latérale : bleu nuit, 280 px ============ */
section[data-testid="stSidebar"]{background:var(--side-bg);border-right:1px solid rgba(255,255,255,.06);color:#F5F3FA}
section[data-testid="stSidebar"][aria-expanded="true"]{width:280px!important;min-width:280px!important}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.6rem;overflow-x:hidden}
section[data-testid="stSidebar"] [data-testid="stImage"] img{border-radius:12px;animation:ft-glow 3.2s ease-in-out infinite}
section[data-testid="stSidebar"] [data-testid="stImage"]{pointer-events:none}
section[data-testid="stSidebar"] [data-testid="stElementToolbar"],section[data-testid="stSidebar"] [data-testid="stImage"] button,section[data-testid="stSidebar"] [data-testid="StyledFullScreenButton"],section[data-testid="stSidebar"] button[title="View fullscreen"]{display:none!important}
@keyframes ft-glow{0%,100%{filter:drop-shadow(0 0 4px rgba(217,138,165,.8)) drop-shadow(0 0 12px rgba(139,92,246,.55))}50%{filter:drop-shadow(0 0 8px rgba(255,170,205,1)) drop-shadow(0 0 22px rgba(167,139,250,.95))}}
.ft-brand-name{font-weight:700;font-size:1.3rem;letter-spacing:-.02em;color:#fff;line-height:1.1}
.ft-brand-sub{font-size:.78rem;color:#B9B6D0;margin-top:3px}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{border-radius:12px;padding:.55rem .8rem;transition:background .2s var(--ease),transform .2s var(--ease);color:#fff}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] *{color:#fff!important;font-weight:500}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover{background:rgba(255,255,255,.08);transform:translateX(2px)}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"]{background:rgba(139,111,200,.38);box-shadow:inset 3px 0 0 #C9B6F5}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] *{font-weight:700}
section[data-testid="stSidebar"] [data-testid="stExpander"]{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.12);border-radius:14px}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary{font-weight:600;font-size:.9rem}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary *,section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,section[data-testid="stSidebar"] label p,section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:#F5F3FA}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg{color:#B9B6D0}
section[data-testid="stSidebar"] [data-baseweb="input"],section[data-testid="stSidebar"] [data-baseweb="base-input"]{background:rgba(255,255,255,.08)!important;border-color:rgba(255,255,255,.18)!important}
section[data-testid="stSidebar"] input{color:#fff!important;-webkit-text-fill-color:#fff}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button{color:#fff;background:transparent}
section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"]{font-weight:700;color:#fff}
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"]{color:#B9B6D0}
.ft-copy{margin:26px 4px 6px;padding-top:12px;border-top:1px solid rgba(255,255,255,.12);font-size:.74rem;color:#B9B6D0;text-align:center}
/* ============ en-tête ============ */
.ft-hero{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;padding:4px 2px 16px;margin-bottom:14px;border-bottom:1px solid var(--border)}
.ft-hero h1{margin:0;padding:0;font-size:1.65rem;font-weight:700;letter-spacing:-.02em;color:var(--text);line-height:1.15}
.ft-hero p{margin:4px 0 0;font-size:.92rem;color:var(--muted)}
.ft-hero-right{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.ft-chipinfo{display:inline-flex;align-items:center;gap:7px;border-radius:999px;padding:6px 13px;font-size:.8rem;font-weight:500;background:var(--card);border:1px solid var(--border);color:var(--text)}
.ft-chipinfo svg{color:var(--accent)}
.ft-pill{display:inline-flex;align-items:center;gap:8px;border-radius:999px;padding:7px 15px;font-weight:700;font-size:.74rem;letter-spacing:.08em;background:var(--soft);color:var(--accent);border:1px solid var(--border)}
.ft-dot{width:9px;height:9px;border-radius:50%;background:var(--accent2)}
.ft-live{background:var(--bad-bg);color:var(--bad);border-color:var(--bad-line)}
.ft-live .ft-dot{background:var(--bad);animation:ft-pulse 1.3s infinite}
@keyframes ft-pulse{0%{box-shadow:0 0 0 0 var(--bad-line)}100%{box-shadow:0 0 0 10px transparent}}
.ft-theme-btn{display:inline-flex;align-items:center;justify-content:center;width:38px;height:38px;border-radius:12px;cursor:pointer;background:var(--card);border:1px solid var(--border);color:var(--accent);transition:background .2s var(--ease),transform .2s var(--ease)}
.ft-theme-btn:hover{background:var(--soft);transform:translateY(-1px)}
.ft-theme-btn .ft-moon{display:none}
:root[data-theme="dark"] .ft-theme-btn .ft-sun{display:none}
:root[data-theme="dark"] .ft-theme-btn .ft-moon{display:inline}
/* ============ cartes ============ */
.ft-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:6px 0 16px}
.ft-card{position:relative;border-radius:16px;padding:16px 18px;border:1px solid var(--border);background:var(--card);box-shadow:var(--shadow);transition:transform .18s var(--ease)}
.ft-card:hover{transform:translateY(-2px)}
.ft-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.ft-label{font-size:.7rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:700}
.ft-chip{width:36px;height:36px;border-radius:11px;display:grid;place-items:center;flex:none}
.c-green{background:var(--ok-bg);color:var(--ok)}.c-red{background:var(--bad-bg);color:var(--bad)}
.c-blue,.c-violet{background:var(--soft);color:var(--accent)}.c-amber{background:var(--warn-bg);color:var(--warn)}.c-gray{background:var(--panel);color:var(--muted)}
.ft-value{font-size:2.1rem;font-weight:700;line-height:1.1;margin-top:10px;letter-spacing:-.02em;color:var(--text)}
.ft-sub{font-size:.8rem;color:var(--muted);margin-top:4px}
.ft-ok{color:var(--ok)!important}.ft-bad{color:var(--bad)!important}.ft-warn{color:var(--warn)!important}
.ft-ring{position:absolute;right:16px;bottom:14px}
.ft-ring-bg{stroke:var(--border)}.ft-ring-fg{stroke:var(--accent)}
.ft-tag{display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:2px 9px;font-size:.72rem;font-weight:600;margin-top:6px}
.ft-tag.ok{background:var(--ok-bg);color:var(--ok)}.ft-tag.bad{background:var(--bad-bg);color:var(--bad)}.ft-tag.todo{background:var(--panel);color:var(--muted)}
.ft-bar{height:6px;border-radius:99px;background:var(--panel);margin-top:10px;overflow:hidden}
.ft-bar>span{display:block;height:100%;border-radius:99px;transition:width .4s var(--ease)}
/* ============ bandeau d'état et caméra ============ */
.ft-banner{display:flex;align-items:center;gap:10px;border-radius:12px;padding:10px 14px;font-weight:600;margin-bottom:10px;border:1px solid transparent;color:var(--text)}
.ft-banner.idle{background:var(--card);border-color:var(--border)}
.ft-banner.ok{background:var(--ok-bg);border-color:var(--ok-line)}
.ft-banner.warn{background:var(--soft);border-color:var(--dash)}
.ft-banner.alert{background:var(--bad-bg);border-color:var(--bad-line)}
.ft-banner svg{flex:none}
[data-testid="stImage"] img{border-radius:16px}
.ft-empty{aspect-ratio:4/3;border-radius:18px;border:1.5px dashed var(--dash);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;text-align:center;padding:20px;background:var(--panel)}
.ft-empty .ico{width:68px;height:68px;border-radius:20px;display:grid;place-items:center;background:var(--soft);color:var(--accent)}
.ft-empty.busy .ico{animation:ft-breathe 1.6s ease-in-out infinite}
@keyframes ft-breathe{0%,100%{transform:scale(1)}50%{transform:scale(1.08)}}
.ft-empty .t{font-weight:700;font-size:1.1rem;color:var(--text)}
.ft-empty .s{color:var(--muted);font-size:.9rem;max-width:36ch}
.ft-shimmer{height:6px;width:140px;border-radius:99px;background:linear-gradient(90deg,var(--panel),var(--accent),var(--panel));background-size:200% 100%;animation:ft-slide 1.4s linear infinite}
@keyframes ft-slide{0%{background-position:200% 0}100%{background-position:-200% 0}}
/* ============ liste de la séance ============ */
.ft-list{display:flex;flex-direction:column;gap:8px}
.ft-row{display:flex;align-items:center;gap:12px;padding:10px 12px;border-radius:14px;border:1px solid var(--border);background:var(--card);box-shadow:var(--shadow);border-left:4px solid var(--border)}
.ft-row.in{border-left-color:var(--ok);background:var(--ok-bg)}
.ft-row.wait{border-left-color:var(--accent);background:var(--soft)}
.ft-row.out{border-left-color:var(--accent2);background:var(--bad-bg)}
.ft-avatar{width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.82rem;color:#fff;background:var(--accent);flex:none}
.ft-row.in .ft-avatar{background:var(--ok)}
.ft-row.out .ft-avatar{background:var(--accent2)}
.ft-row.wait .ft-avatar{background:var(--accent)}
:root[data-theme="dark"] .ft-avatar{color:#11121C}
.ft-name{font-weight:600;line-height:1.2;color:var(--text)}
.ft-meta{font-size:.78rem;color:var(--muted)}
.ft-badge{margin-left:auto;display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:3px 11px;font-size:.74rem;font-weight:700;white-space:nowrap;border:1px solid transparent}
.ft-b-in{background:var(--ok-bg);color:var(--ok);border-color:var(--ok-line)}
.ft-b-out{background:var(--bad-bg);color:var(--bad);border-color:var(--bad-line)}
.ft-b-man{background:var(--soft);color:var(--accent);border-color:var(--border)}
.ft-b-wait{background:var(--soft);color:var(--accent);border-color:var(--dash)}
.ft-ev{display:flex;align-items:center;gap:10px;font-size:.85rem;padding:7px 0;border-bottom:1px solid var(--border);color:var(--text)}
.ft-ev time{font-variant-numeric:tabular-nums;color:var(--muted);flex:none;font-size:.8rem}
.ft-muted{color:var(--muted);font-size:.85rem}
.ft-section{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.12rem;margin:6px 0 2px;color:var(--text)}
.ft-section .ft-chip{width:30px;height:30px}
.ft-face{display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:14px;background:var(--card);border:1px solid var(--border);box-shadow:var(--shadow);margin-bottom:8px}
.ft-face .bar{height:6px;border-radius:99px;background:var(--panel);margin-top:6px;overflow:hidden;width:150px}
.ft-face .bar>span{display:block;height:100%;border-radius:99px}
/* ============ boutons et champs (clair et sombre) ============ */
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;transition:all .18s var(--ease)}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:var(--btn);border-color:var(--btn);color:#fff}
.stButton>button[kind="primary"] *,.stDownloadButton>button[kind="primary"] *{color:#fff!important;font-weight:600}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button[kind="primary"]:hover{background:var(--btn-h);border-color:var(--btn-h);transform:translateY(-1px);box-shadow:0 10px 20px -12px var(--btn)}
.stButton>button[kind="secondary"],[data-testid="stPopover"]>button{background:var(--card);border:1px solid var(--border);color:var(--text)}
.stButton>button[kind="secondary"]:hover,[data-testid="stPopover"]>button:hover{background:var(--soft);border-color:var(--accent);color:var(--text)}
[data-testid="stMain"] [data-baseweb="input"],[data-testid="stMain"] [data-baseweb="base-input"],[data-testid="stFileUploaderDropzone"]{background:var(--card);border-color:var(--border);color:var(--text)}
[data-testid="stMain"] input{color:var(--text)}
[data-testid="stFileUploaderDropzone"] *{color:var(--text)}
[data-testid="stExpander"]{border-radius:14px;border-color:var(--border)}
[data-testid="stMain"] [data-testid="stExpander"]{background:var(--card)}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--border)!important;border-radius:14px}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]{background:var(--card)}
[data-testid="stAlert"]{border-radius:12px}
:root[data-theme="dark"] [data-testid="stAlert"]{background:var(--panel);color:var(--text)}
:root[data-theme="dark"] [data-testid="stAlert"] *{color:var(--text)}
div[data-baseweb="popover"]>div,[data-testid="stPopoverBody"],[data-testid="stToast"]{background:var(--card);color:var(--text);border:1px solid var(--border)}
div[data-baseweb="popover"] *,[data-testid="stToast"] *{color:var(--text)}
[data-testid="stVegaLiteChart"]{border-radius:14px}
/* ============ petits écrans ============ */
@media (max-width:900px){.ft-hero{flex-direction:column;align-items:flex-start}.ft-value{font-size:1.7rem}.block-container{padding-left:1rem;padding-right:1rem}}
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
def brand_text_html():
    """Nom du produit à côté du logo (le logo lui-même est affiché par st.image : il est toujours visible)."""
    return ('<div><div class="ft-brand-name">FaceTeam</div>'
            '<div class="ft-brand-sub">Reconnaissance faciale</div></div>')


THEME_SCRIPT = """<script>
(function(){
  var KEY='faceteam-theme', root=document.documentElement;
  function apply(t){root.setAttribute('data-theme', t);}
  var saved=null; try{saved=window.localStorage.getItem(KEY);}catch(e){}
  apply(saved==='dark'?'dark':'light');
  if(!window.__ftThemeBound){
    window.__ftThemeBound=true;
    function toggle(){
      var next=root.getAttribute('data-theme')==='dark'?'light':'dark';
      apply(next); try{window.localStorage.setItem(KEY,next);}catch(e){}
    }
    document.addEventListener('click',function(e){ if(e.target.closest&&e.target.closest('.ft-theme-btn')) toggle(); });
    document.addEventListener('keydown',function(e){ if((e.key==='Enter'||e.key===' ')&&e.target.closest&&e.target.closest('.ft-theme-btn')){e.preventDefault();toggle();} });
  }
})();
</script>"""


def sidebar_footer_html():
    """Mention de droits en bas de la barre latérale, suivie du script qui gère le mode clair/sombre."""
    return f'<div class="ft-copy">&copy; {datetime.now().year} FaceTeam. Tous droits réservés.</div>' + THEME_SCRIPT


def hero_html(title, subtitle, live, session_title="", now=None):
    """En-tête de page : titre et description à gauche, date et état à droite."""
    now = now or datetime.now()
    cls = "ft-pill ft-live" if live else "ft-pill"
    state = "EN DIRECT" if live else "ARRÊTÉ"
    return (f'<div class="ft-hero"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
            f'<div class="ft-hero-right">'
            f'<span class="ft-chipinfo">{icon("clock", 15)}{now.strftime("%d/%m/%Y")} · {now.strftime("%H:%M")}</span>'
            f'<span class="{cls}"><span class="ft-dot"></span>{state}</span>'
            f'<span class="ft-theme-btn" role="button" tabindex="0" title="Mode clair / sombre" aria-label="Changer de thème">'
            f'<span class="ft-sun">{icon("sun", 18)}</span><span class="ft-moon">{icon("moon", 18)}</span></span></div></div>')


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
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{radius}" fill="none" class="ft-ring-bg" stroke-width="6"/>'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{radius}" fill="none" class="ft-ring-fg" stroke-width="6" stroke-linecap="round" '
            f'stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" transform="rotate(-90 {size / 2} {size / 2})" '
            f'style="transition:stroke-dashoffset .5s ease"/></svg>')


def _tag(kind, text):
    name = {"ok": "circle-check", "bad": "circle-x", "todo": "clock"}[kind]
    return f'<span class="ft-tag {kind}">{icon(name, 13, 2.2)}{escape(text)}</span>'


def kpi_html(session):
    """Trois indicateurs essentiels : présents, absents, taux de présence."""
    s = session.summary()
    cards = [
        _card("Présents", "user-check", "c-green", str(s["present"]), f'sur {s["total"]} attendus', "ft-ok"),
        _card("Absents", "user-x", "c-red", str(s["absent"]), "non détectés ou refusés", "ft-bad" if s["absent"] else ""),
        _card("Taux de présence", "percent", "c-blue", f'{s["rate"]:.0%}', "de la séance", extra=ring_html(s["rate"])),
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
            fill = "linear-gradient(90deg,#A1AA98,#7C8872)" if state else "linear-gradient(90deg,#C47D83,#D9A0A5)"
            bar = f'<div class="ft-bar"><span style="width:{width:.0f}%;background:{fill}"></span></div>'
        cards.append(_card(label, icon_name, color, value, f"objectif {goal}<br>{tag}", extra=bar))
    return '<div class="ft-kpis">' + "".join(cards) + "</div>"


def banner_html(kind, text):
    name = {"idle": "scan-face", "ok": "circle-check", "warn": "triangle-alert", "alert": "shield-alert"}.get(kind, "scan-face")
    return f'<div class="ft-banner {escape(kind)}">{icon(name, 20)}<span>{escape(text)}</span></div>'


def empty_video_html(running=False, error=False):
    """Panneau caméra : arrêtée, en initialisation ou en erreur."""
    if error:
        name, title, sub, extra, cls = "triangle-alert", "Erreur caméra", "Vérifiez qu'aucune autre application n'utilise la caméra.", "", ""
    elif running:
        name, title, sub = "timer", "Initialisation de la caméra", "Chargement des modèles lors du premier lancement."
        extra, cls = '<div class="ft-shimmer"></div>', " busy"
    else:
        name, title, sub = "video", "Caméra arrêtée", "Cliquez sur « Démarrer le contrôle » pour lancer la reconnaissance."
        extra, cls = "", ""
    return (f'<div class="ft-empty{cls}"><div class="ico">{icon(name, 34, 1.7)}</div><div class="t">{title}</div>'
            f'<div class="s">{sub}</div>{extra}</div>')


ROSTER_FILTERS = ("Tous", "Présents", "Absents")


def roster_html(session, identities=None, running=False, query="", status="Tous"):
    """Liste de la séance : une ligne par personne, avec son statut.

    running : séance en cours -> les personnes non encore reconnues sont « En attente » (et non « Absent »).
    query   : texte cherché dans le nom ou l'identifiant ; status : Tous, Présents ou Absents.
    """
    rows = []
    needle = str(query or "").strip().lower()
    for row in session.rows():
        person = row["identifiant"]
        name = display_name(person, identities)
        if needle and needle not in name.lower() and needle not in person.lower():
            continue
        if status == "Présents" and not row["present"]:
            continue
        if status == "Absents" and row["present"]:
            continue
        meta = ""                                   # on n'affiche que le nom, jamais l'identifiant
        if row["present"]:
            where = f'à {row["heure"]}'
            if row["score"] is not None:
                where += f' · score {row["score"]:.2f}'
            meta = (meta + " · " if meta else "") + escape(where)
            badge = (f'<span class="ft-badge ft-b-man">{icon("pen-line", 12, 2.4)}Présent (manuel)</span>'
                     if row["source"] == S.SOURCE_MANUAL
                     else f'<span class="ft-badge ft-b-in">{icon("circle-check", 12, 2.4)}Présent</span>')
            cls = "ft-row in"
        elif running and row["source"] != S.SOURCE_MANUAL:
            meta = (meta + " · " if meta else "") + "pas encore reconnu(e)"
            badge = f'<span class="ft-badge ft-b-wait">{icon("clock", 12, 2.4)}En attente</span>'
            cls = "ft-row wait"
        else:
            meta = (meta + " · " if meta else "") + ("refusé par l'enseignant" if row["source"] == S.SOURCE_MANUAL
                                                     else "non détecté")
            badge = f'<span class="ft-badge ft-b-out">{icon("circle-x", 12, 2.4)}Absent</span>'
            cls = "ft-row out"
        rows.append(f'<div class="{cls}"><div class="ft-avatar">{escape(initials(name))}</div>'
                    f'<div><div class="ft-name">{escape(name)}</div><div class="ft-meta">{meta}</div></div>{badge}</div>')
    if not rows:
        return '<div class="ft-muted">Aucun étudiant ne correspond.</div>' if (needle or status != "Tous") \
            else '<div class="ft-muted">Aucun étudiant dans la base d\'embeddings.</div>'
    return '<div class="ft-list">' + "".join(rows) + "</div>"


def face_cards_html(items):
    """Résultats d'une photo : items = [(nom, identifiant, score, reconnu)]."""
    cards = []
    for name, person, score, known in items:
        color = "#7C8872" if known else "#C47D83"
        badge = (f'<span class="ft-badge ft-b-in">{icon("circle-check", 12, 2.4)}Identité reconnue</span>' if known
                 else f'<span class="ft-badge ft-b-out">{icon("circle-help", 12, 2.4)}Visage inconnu</span>')
        meta = ""
        width = max(0.0, min(1.0, float(score))) * 100
        cards.append(f'<div class="ft-face"><div class="ft-avatar" style="background:{color}">{escape(initials(name))}</div>'
                     f'<div><div class="ft-name">{escape(name)}</div><div class="ft-meta">{meta}{" · " if meta else ""}'
                     f'similarité {float(score):.2f}</div><div class="bar"><span style="width:{width:.0f}%;background:{color}"></span></div></div>{badge}</div>')
    return "".join(cards)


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
