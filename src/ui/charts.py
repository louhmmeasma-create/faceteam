"""Graphiques interactifs (Altair) : survol, zoom, clic.

Altair est installé avec Streamlit (rien à ajouter). Couleurs vives et chaudes (violet, corail, vert,
orange), avec un texte gris moyen lisible aussi bien en thème clair qu'en thème sombre.
Les noms des paramètres de sélection (`pick`) sont lus par web.py pour réagir au clic.
"""
import altair as alt
import numpy as np
import pandas as pd

from src import config
from src.ui.dashboard import ROC_MAX, ROC_MIN, TARGET_FAR, TARGET_FRR

MAUVE, ROSE, PALE, SAGE, SAGE_D = "#8B5CF6", "#F472B6", "#EFE7FB", "#22A06B", "#1FA36B"
RED, CHAMPAGNE, INK, GRAY = "#F0476A", "#F59E0B", "#6B6785", "#9A96AD"
# noms historiques utilisés plus bas : courbe principale, réussite, alerte, repère, neutre
BLUE, GREEN, AMBER, VIOLET = MAUVE, SAGE_D, CHAMPAGNE, "#F97316"
PICK = "pick"       # nom du paramètre « clic » lu par l'interface


def _style(chart, height):
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure(font="Inter, system-ui, sans-serif", background="rgba(0,0,0,0)")
            .configure_axis(grid=True, gridColor="rgba(140,135,165,.28)", gridOpacity=1, domain=False, tickSize=0, labelPadding=6,
                            titlePadding=10, labelFontSize=12, titleFontSize=12, titleFontWeight=600,
                            labelColor=INK, titleColor=INK)
            .configure_legend(orient="top", title=None, symbolType="circle", labelFontSize=12, padding=0, labelColor=INK)
            .configure_title(fontSize=14, anchor="start", color=INK))


def _range_mask(thresholds, lo, hi):
    return (thresholds >= lo) & (thresholds <= hi)


# ----------------------------------------------------------------------------- seuil : FAR / FRR
def threshold_chart(result, current, lo=ROC_MIN, hi=ROC_MAX, height=360):
    """Courbes FAR et FRR selon le seuil. Survol = valeurs, clic = choisir ce seuil.

    L'axe vertical est étiré près de 0 (échelle symlog) pour que le FRR et la zone « objectif < 5 % »
    restent lisibles. Les valeurs au seuil actuel et le point d'égale erreur sont écrits sur le graphique.
    """
    t = np.asarray(result["thresholds"])
    far_all, frr_all = np.asarray(result["far"]) * 100, np.asarray(result["frr"]) * 100
    mask = _range_mask(t, lo, hi)
    far_label, frr_label = "FAR (inconnu accepté)", "FRR (membre refusé)"
    frame = pd.concat([
        pd.DataFrame({"Seuil": t[mask], "Taux": far_all[mask], "Courbe": far_label}),
        pd.DataFrame({"Seuil": t[mask], "Taux": frr_all[mask], "Courbe": frr_label}),
    ])
    colors = alt.Scale(domain=[far_label, frr_label], range=[RED, BLUE])
    pick = alt.selection_point(name=PICK, fields=["Seuil"], on="click", nearest=True, toggle=False, empty=False)
    hover = alt.selection_point(name="hover", fields=["Seuil"], on="mouseover", nearest=True, clear="mouseout", empty=False)

    y_scale = alt.Scale(type="symlog", constant=2, domain=[0, 100], nice=False)
    x = alt.X("Seuil:Q", scale=alt.Scale(domain=[lo, hi], nice=False, zero=False),
              axis=alt.Axis(format=".2f", title="Seuil de similarité", values=[round(v, 2) for v in np.arange(lo, hi + 1e-9, 0.05)]))
    y = alt.Y("Taux:Q", scale=y_scale,
              axis=alt.Axis(title="Taux d'erreur (%), échelle étirée près de 0", format=".0f", values=[0, 1, 2, 5, 10, 20, 50, 100]))
    base = alt.Chart(frame).encode(x=x, y=y)

    band = alt.Chart(pd.DataFrame({"a": [0], "b": [TARGET_FAR * 100]})).mark_rect(color=SAGE, opacity=0.25).encode(
        y=alt.Y("a:Q", scale=y_scale), y2="b:Q")
    band_label = alt.Chart(pd.DataFrame({"Seuil": [lo], "Taux": [TARGET_FAR * 100], "Libellé": ["Objectif : moins de 5 %"]})).mark_text(
        align="left", baseline="bottom", dx=6, dy=-3, fontSize=12, fontWeight=700, color=SAGE_D).encode(
        x="Seuil:Q", y=alt.Y("Taux:Q", scale=y_scale), text="Libellé:N")
    lines = base.mark_line(strokeWidth=3.5, interpolate="linear").encode(color=alt.Color("Courbe:N", scale=colors))
    hit = base.mark_point(size=260, opacity=0).encode(color=alt.Color("Courbe:N", scale=colors)).add_params(pick, hover)
    dots = base.mark_point(filled=True, size=90, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color("Courbe:N", scale=colors), opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("Courbe:N"), alt.Tooltip("Seuil:Q", format=".2f"), alt.Tooltip("Taux:Q", format=".1f", title="Taux (%)")])
    guide = base.mark_rule(color=GRAY, strokeDash=[3, 3]).encode(opacity=alt.condition(hover, alt.value(0.8), alt.value(0)))

    # seuil actuel : trait orange, valeur du FAR et du FRR écrites à côté
    idx = int(np.argmin(np.abs(t - current)))
    far_now, frr_now = float(far_all[idx]), float(frr_all[idx])
    right_side = current > hi - 0.12                          # écrire à gauche du trait seulement près du bord droit
    now = alt.Chart(pd.DataFrame({"Seuil": [current], "Libellé": [f"seuil actuel {current:.2f}"]}))
    now_rule = now.mark_rule(color=VIOLET, strokeWidth=2, strokeDash=[6, 4]).encode(x="Seuil:Q")
    now_text = now.mark_text(color=VIOLET, align="right", dx=-6, dy=-4,
                             baseline="bottom", fontWeight=700, fontSize=12).encode(x="Seuil:Q", y=alt.value(14), text="Libellé:N")
    stretch = lambda v: np.log1p(v / 2.0) / np.log1p(50.0)       # même étirement que l'axe vertical
    close = abs(stretch(far_now) - stretch(frr_now)) < 0.12     # deux valeurs trop proches : l'une au-dessus, l'autre dessous
    far_top = far_now >= frr_now
    dy_far = (-14 if far_top else 17) if close else -12
    dy_frr = (17 if far_top else -14) if close else -12
    values = pd.DataFrame({
        "Seuil": [t[idx], t[idx]], "Taux": [far_now, frr_now], "Courbe": [far_label, frr_label],
        "Libellé": [f"FAR {far_now:.1f} %", f"FRR {frr_now:.1f} %"], "dy": [dy_far, dy_frr]})
    now_points = alt.Chart(values).mark_point(filled=True, size=120, stroke="white", strokeWidth=2).encode(
        x="Seuil:Q", y=alt.Y("Taux:Q", scale=y_scale), color=alt.Color("Courbe:N", scale=colors, legend=None))
    label_side = dict(align="right" if right_side else "left", dx=-10 if right_side else 10, fontWeight=700, fontSize=12)
    now_labels = [
        alt.Chart(values.iloc[[row]]).mark_text(dy=float(values.iloc[row]["dy"]), **label_side).encode(
            x="Seuil:Q", y=alt.Y("Taux:Q", scale=y_scale), text="Libellé:N", color=alt.Color("Courbe:N", scale=colors, legend=None))
        for row in (0, 1)]
    layers = [band, band_label, lines, guide, now_rule, now_text, hit, dots, now_points, *now_labels]
    if result.get("eer") is not None and lo <= result["eer_threshold"] <= hi:
        eer = pd.DataFrame({"Seuil": [result["eer_threshold"]], "Taux": [result["eer"] * 100],
                            "Point": [f"EER {result['eer']:.1%}"]})
        layers.append(alt.Chart(eer).mark_point(shape="diamond", size=190, filled=True, color=AMBER, stroke="white", strokeWidth=1.5).encode(
            x="Seuil:Q", y=alt.Y("Taux:Q", scale=y_scale), tooltip=["Point:N", alt.Tooltip("Seuil:Q", format=".2f")]))
    return _style(alt.layer(*layers), height)


# ----------------------------------------------------------------------------- ROC
def roc_chart(result, current, lo=ROC_MIN, hi=ROC_MAX, height=330):
    """Courbe ROC (taux d'acceptation correcte selon le taux de fausses acceptations)."""
    t = np.asarray(result["thresholds"])
    mask = _range_mask(t, lo, hi)
    far = np.asarray(result["far"])[mask] * 100
    frr = np.asarray(result["frr"])[mask] * 100
    frame = pd.DataFrame({"Seuil": t[mask], "FAR": far, "FRR": frr, "TAR": 100 - frr})
    pick = alt.selection_point(name=PICK, fields=["Seuil"], on="click", nearest=True, toggle=False, empty=False)
    x = alt.X("FAR:Q", scale=alt.Scale(domain=[0, 100], nice=False), axis=alt.Axis(title="FAR : inconnus acceptés à tort (%)", format=".0f"))
    y = alt.Y("TAR:Q", scale=alt.Scale(domain=[0, 100], nice=False), axis=alt.Axis(title="Membres acceptés (%)", format=".0f"))
    tooltip = [alt.Tooltip("Seuil:Q", format=".2f"), alt.Tooltip("FAR:Q", format=".1f", title="FAR (%)"),
               alt.Tooltip("FRR:Q", format=".1f", title="FRR (%)")]

    target = alt.Chart(pd.DataFrame({"x0": [0], "x1": [TARGET_FAR * 100], "y0": [(1 - TARGET_FRR) * 100], "y1": [100]})).mark_rect(
        color=SAGE, opacity=0.30).encode(x="x0:Q", x2="x1:Q", y="y0:Q", y2="y1:Q")
    diagonal = alt.Chart(pd.DataFrame({"a": [0, 100], "b": [0, 100]})).mark_line(color=GRAY, strokeDash=[4, 4], opacity=0.6).encode(
        x="a:Q", y="b:Q")
    curve = alt.Chart(frame).mark_line(strokeWidth=3, color=BLUE, interpolate="monotone").encode(x=x, y=y, order="Seuil:Q")
    points = alt.Chart(frame).mark_point(filled=True, size=70, stroke="white", strokeWidth=1).encode(
        x=x, y=y, color=alt.Color("Seuil:Q", scale=alt.Scale(range=[ROSE, MAUVE], domain=[lo, hi]), legend=None),
        tooltip=tooltip).add_params(pick)
    idx = int(np.argmin(np.abs(frame["Seuil"].to_numpy() - current)))
    here = alt.Chart(frame.iloc[[idx]]).mark_point(shape="circle", size=260, filled=False, color=VIOLET, strokeWidth=3).encode(
        x=x, y=y, tooltip=tooltip)
    return _style(alt.layer(target, diagonal, curve, points, here), height)


# ----------------------------------------------------------------------------- matrice de confusion
def confusion_chart(matrix, labels, names=None, height=400):
    """Matrice de confusion cliquable (réel en ligne, prédit en colonne).

    Vert = personne bien reconnue (diagonale), corail = erreur, case claire = aucune photo.
    La couleur dépend de la part de la ligne : 10 photos sur 10 = vert plein, qu'il y ait 10 ou 40 photos.
    """
    names = names or list(labels)
    totals = np.asarray(matrix).sum(axis=1)
    rows = []
    for i, real in enumerate(names):
        for j, predicted in enumerate(names):
            count = int(matrix[i][j])
            share = (count / totals[i]) if totals[i] else 0.0
            if count == 0:
                tone = 0.0
            elif i == j:
                tone = 0.35 + 0.65 * share                    # bien reconnu : du vert clair au vert plein
            else:
                tone = -(0.8 + 0.2 * share)                   # erreur : toujours bien visible
            rows.append({"Réel": real, "Prédit": predicted, "Nombre": count, "Part": share * 100, "Ton": tone})
    frame = pd.DataFrame(rows)
    pick = alt.selection_point(name=PICK, fields=["Réel", "Prédit"], on="click", toggle=False, empty=False)
    order = list(names)
    scale = alt.Scale(domain=[-1, 0, 1], range=[RED, "#F3EEF8", SAGE_D], clamp=True)
    base = alt.Chart(frame).encode(
        x=alt.X("Prédit:N", sort=order, axis=alt.Axis(orient="top", labelAngle=0, title="Personne prédite par le système", labelFontSize=12, labelFontWeight=600)),
        y=alt.Y("Réel:N", sort=order, axis=alt.Axis(title="Personne réelle", labelFontSize=12, labelFontWeight=600)))
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Ton:Q", scale=scale, legend=None),
        stroke=alt.condition(pick, alt.value(MAUVE), alt.value("white")),
        strokeWidth=alt.condition(pick, alt.value(4), alt.value(2)),
        tooltip=["Réel:N", "Prédit:N", alt.Tooltip("Nombre:Q", title="Photos"), alt.Tooltip("Part:Q", format=".0f", title="Part de la ligne (%)")]
    ).add_params(pick)
    text = base.mark_text(fontWeight=700, fontSize=15).encode(
        text=alt.condition(alt.datum.Nombre > 0, "Nombre:Q", alt.value("")),
        color=alt.condition("abs(datum.Ton) > 0.5", alt.value("white"), alt.value("#3A2A5E")))
    return _style(alt.layer(cells, text), height).configure_axis(grid=False, domain=False, tickSize=0, labelFontSize=12, labelColor=INK,
                                                                  titleFontSize=12, titleFontWeight=700, titleColor=INK, labelPadding=8)


# ----------------------------------------------------------------------------- distribution des scores
def score_chart(genuine, impostors, threshold, impostor_label="imposteurs", height=300):
    """Histogramme lissé des scores : membres reconnus contre imposteurs, avec le seuil."""
    edges = np.linspace(0.0, 1.0, 41)
    centers = (edges[:-1] + edges[1:]) / 2
    frames = []
    for values, label in ((genuine, "Bonne personne"), (impostors, f"Imposteurs ({impostor_label})")):
        counts, _ = np.histogram(np.asarray(values, dtype=float), bins=edges)
        frames.append(pd.DataFrame({"Similarité": centers, "Photos": counts, "Groupe": label}))
    frame = pd.concat(frames)
    domain = [f.iloc[0]["Groupe"] for f in frames]
    colors = alt.Scale(domain=domain, range=[GREEN, RED])
    base = alt.Chart(frame).encode(
        x=alt.X("Similarité:Q", scale=alt.Scale(domain=[0, 1], nice=False), axis=alt.Axis(format=".1f", title="Similarité cosinus")),
        y=alt.Y("Photos:Q", axis=alt.Axis(title="Nombre de photos", tickMinStep=1)))
    area = base.mark_area(opacity=0.35, interpolate="monotone").encode(color=alt.Color("Groupe:N", scale=colors))
    line = base.mark_line(strokeWidth=2.5, interpolate="monotone").encode(
        color=alt.Color("Groupe:N", scale=colors),
        tooltip=["Groupe:N", alt.Tooltip("Similarité:Q", format=".2f"), "Photos:Q"])
    rule = alt.Chart(pd.DataFrame({"Seuil": [threshold], "Libellé": [f"seuil {threshold:.2f}"]}))
    marker = rule.mark_rule(color=VIOLET, strokeWidth=2, strokeDash=[6, 4]).encode(x="Seuil:Q")
    caption = rule.mark_text(color=VIOLET, align="left", dx=6, baseline="top", fontWeight=600, fontSize=11).encode(
        x="Seuil:Q", y=alt.value(4), text="Libellé:N")
    return _style(alt.layer(area, line, marker, caption), height)


# ----------------------------------------------------------------------------- séance
def presence_donut(present, absent, height=270):
    """Anneau présents / absents avec le taux au centre."""
    total = present + absent
    rate = (present / total) if total else 0.0
    frame = pd.DataFrame({"Statut": ["Présents", "Absents"], "Nombre": [present, absent]})
    colors = alt.Scale(domain=["Présents", "Absents"], range=[SAGE, ROSE])
    arcs = alt.Chart(frame).mark_arc(innerRadius=68, outerRadius=100, cornerRadius=8, padAngle=0.03).encode(
        theta=alt.Theta("Nombre:Q", stack=True), color=alt.Color("Statut:N", scale=colors),
        tooltip=["Statut:N", "Nombre:Q"])
    center = alt.Chart(pd.DataFrame({"t": [f"{rate:.0%}"]})).mark_text(fontSize=34, fontWeight=700, color=MAUVE).encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["de présence"]})).mark_text(fontSize=12, dy=26, color="#5B5460").encode(text="t:N")
    return (alt.layer(arcs, center, sub).properties(height=height)
            .configure_view(strokeWidth=0).configure(font="Inter, system-ui, sans-serif", background="rgba(0,0,0,0)")
            .configure_legend(orient="bottom", title=None, symbolType="circle", labelColor=INK))


def arrivals_by_person_chart(rows):
    """Une barre par personne : quand elle est arrivée (présente) ou « Absent » (rouge).

    rows : [(nom, secondes depuis le début ou None, heure « HH:MM:SS » ou "")].
    """
    frame = pd.DataFrame(rows, columns=["Étudiant", "Secondes", "Heure"])
    present = frame["Secondes"].notna()
    longest = float(frame["Secondes"].max()) if present.any() else 0.0
    in_minutes = longest > 180
    unit, title = (60.0, "Minutes après le début du contrôle") if in_minutes else (1.0, "Secondes après le début du contrôle")
    frame["Valeur"] = frame["Secondes"].fillna(0.0) / unit
    frame["Statut"] = np.where(present, "Présent", "Absent")
    frame["Libellé"] = np.where(present, "à " + frame["Heure"], "Absent")
    order = list(frame["Étudiant"])
    top = max(float(frame["Valeur"].max()), 1.0) * 1.35
    colors = alt.Scale(domain=["Présent", "Absent"], range=[SAGE_D, RED])
    base = alt.Chart(frame).encode(
        y=alt.Y("Étudiant:N", sort=order, axis=alt.Axis(title=None, labelFontSize=12, labelLimit=140)),
        x=alt.X("Valeur:Q", scale=alt.Scale(domain=[0, top], nice=False),
                axis=alt.Axis(title=title, format=".0f" if not in_minutes else ".1f", tickMinStep=1 if not in_minutes else 0.5)))
    bars = base.mark_bar(cornerRadiusEnd=6, size=18).encode(
        color=alt.Color("Statut:N", scale=colors, legend=None),
        tooltip=["Étudiant:N", "Statut:N", alt.Tooltip("Libellé:N", title="Détail")])
    labels = base.mark_text(align="left", dx=8, fontWeight=700, fontSize=12).encode(
        text="Libellé:N", color=alt.Color("Statut:N", scale=colors, legend=None))
    return _style(alt.layer(bars, labels), max(150, 44 * len(frame) + 56))


def arrivals_chart(points, height=230):
    """Arrivées cumulées pendant la séance (minutes depuis le début)."""
    frame = pd.DataFrame(points, columns=["Minutes", "Présents"])
    base = alt.Chart(frame).encode(
        x=alt.X("Minutes:Q", axis=alt.Axis(title="Minutes depuis le début", format=".1f")),
        y=alt.Y("Présents:Q", axis=alt.Axis(title="Étudiants présents", tickMinStep=1), scale=alt.Scale(domainMin=0)))
    area = base.mark_area(opacity=0.25, color=BLUE, interpolate="step-after")
    line = base.mark_line(color=BLUE, strokeWidth=3, interpolate="step-after")
    dots = base.mark_point(filled=True, color=BLUE, size=70, stroke="white", strokeWidth=1.5).encode(
        tooltip=[alt.Tooltip("Minutes:Q", format=".1f"), "Présents:Q"])
    return _style(alt.layer(area, line, dots), height)


# ----------------------------------------------------------------------------- jeu de données
def photos_chart(counts, height=300):
    """Photos d'inscription et de test par personne. Un clic sélectionne la personne."""
    long = counts.melt(id_vars=["Identifiant", "Étudiant"], value_vars=["Inscription", "Test"],
                       var_name="Séance", value_name="Photos")
    pick = alt.selection_point(name=PICK, fields=["Identifiant"], on="click", toggle=False, empty=False)
    colors = alt.Scale(domain=["Inscription", "Test"], range=[MAUVE, CHAMPAGNE])
    order = list(counts["Étudiant"])
    bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Étudiant:N", sort=order, axis=alt.Axis(labelAngle=0, title=None)),
        xOffset=alt.XOffset("Séance:N", sort=["Inscription", "Test"]),
        y=alt.Y("Photos:Q", axis=alt.Axis(title="Photos utilisables", tickMinStep=1)),
        color=alt.Color("Séance:N", scale=colors),
        opacity=alt.condition(pick, alt.value(1), alt.value(0.55)),
        tooltip=["Étudiant:N", "Séance:N", "Photos:Q"]).add_params(pick)
    rules = alt.Chart(pd.DataFrame({
        "Photos": [config.ENROLL_MIN, config.TEST_MIN],
        "Libellé": [f"minimum inscription ({config.ENROLL_MIN})", f"minimum test ({config.TEST_MIN})"],
        "Séance": ["Inscription", "Test"]}))
    lines = rules.mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(y="Photos:Q", color=alt.Color("Séance:N", scale=colors, legend=None))
    return _style(alt.layer(bars, lines), height)
