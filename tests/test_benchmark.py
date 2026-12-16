from src.detection.benchmark import best_face_stats, build_report, count_faces, summarize

# Chaque photo : liste de (confiance, taille du visage en pixels)
PHOTOS = [
    [(0.95, 120)],                 # visage net, grand
    [(0.72, 110)],                 # confiance moyenne (ex. faible lumière)
    [(0.90, 45)],                  # petit visage (ex. loin)
    [],                            # aucun visage
    [(0.93, 130), (0.40, 25)],     # un vrai visage + un faux, petit et peu sûr
]


def test_count_faces_applies_both_thresholds():
    faces = [(0.95, 120), (0.40, 25)]
    assert count_faces(faces, score=0.85, min_size=60) == 1
    assert count_faces(faces, score=0.3, min_size=20) == 2
    assert count_faces(faces, score=0.99, min_size=0) == 0


def test_summarize_with_strict_settings():
    stats = summarize(PHOTOS, score=0.85, min_size=60)
    assert stats["photos"] == 5
    assert stats["detection"] == 2 / 5        # photos 1 et 5 seulement
    assert stats["doublons"] == 0.0


def test_lower_score_and_size_detect_more_but_add_false_faces():
    stats = summarize(PHOTOS, score=0.3, min_size=20)
    assert stats["detection"] == 4 / 5        # tout sauf la photo vide
    assert stats["doublons"] == 1 / 5         # le faux visage de la photo 5 passe
    assert stats["moyenne"] == 5 / 5


def test_summarize_empty_folder():
    assert summarize([], 0.85, 60)["photos"] == 0


def test_best_face_stats_ignores_photos_without_face():
    stats = best_face_stats(PHOTOS)
    assert stats["conf_min"] == 0.72
    assert stats["taille_min"] == 45
    assert best_face_stats([[], []]) is None


def test_report_marks_current_settings_and_groups():
    results = {"normal": PHOTOS[:2], "groupe_6": [[(0.9, 80)] * 6]}
    report = build_report(results, [0.7, 0.85], [40, 60], current_score=0.85, current_size=60)
    assert "score 0.85 *" in report
    assert "min 60px *" in report
    assert "6.0 vis." in report               # dossier groupe : nombre moyen de visages
    assert "| normal | 100% | 50% |" in report  # à 0.85, la photo à 0.72 est perdue
