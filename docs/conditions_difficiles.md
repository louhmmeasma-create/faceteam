# Tests en conditions difficiles (ID_04)

Base utilisée : `data/embeddings/ID_04.faceteam`. Seuil : `MATCH_THRESHOLD = 0.50` (`src/config.py`).
5 photos par condition, prises avec `capture_webcam --mode test --raw-dir data/conditions`,
testées une par une avec `predict_image --db data/embeddings/ID_04.faceteam`.

| Condition      | Photos | Reconnue ID_04 | Inconnu | Aucun visage | Score moyen |
|----------------|--------|----------------|---------|--------------|-------------|
| Lumière faible | 5      | 5              | 0       | 0            | 0.742       |
| Contre-jour    | 5      | 4              | 0       | 1            | 0.702*      |
| Lunettes       | 5      | 5              | 0       | 0            | 0.877       |
| Angle (profil) | 5      | 5              | 0       | 0            | 0.765       |
| **Total**      | 20     | 19 (95 %)      | 0       | 1            |             |

\* moyenne sur les 4 photos où un visage a été détecté.

Scores détaillés :
- Lumière faible : 0.776, 0.762, 0.676, 0.749, 0.748
- Contre-jour : 0.775, 0.809, aucun visage, 0.649, 0.576
- Lunettes : 0.888, 0.915, 0.796, 0.897, 0.889
- Angle (profil) : 0.787, 0.745, 0.753, 0.761, 0.778

Conclusion : le système reste fiable dans les 4 conditions (19/20). Le contre-jour est la
condition la plus difficile : 1 visage non détecté et le score le plus bas (0.576), encore
au-dessus du seuil. Les lunettes ne gênent pas la reconnaissance (meilleur score moyen).

Limite : la base ne contient qu'ID_04, donc ce test mesure si ID_04 est reconnue, pas la
confusion avec les autres membres de l'équipe (voir `evaluate` avec `db.faceteam`).
