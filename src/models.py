"""Téléchargement des modèles ONNX (détection YuNet + embeddings SFace).

Usage :  python -m src.models
Les modèles sont aussi téléchargés automatiquement au premier lancement.
"""
import urllib.request

from src import config


def ensure_model(filename):
    """Retourne le chemin du modèle, en le téléchargeant s'il est absent."""
    path = config.MODELS_DIR / filename
    min_size = config.MODEL_MIN_SIZE[filename]
    if path.exists() and path.stat().st_size >= min_size:
        return path

    url = config.MODEL_URLS[filename]
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    print(f"Téléchargement de {filename} ...")
    try:
        urllib.request.urlretrieve(url, partial)
    except Exception as exc:  # réseau, proxy, etc.
        raise RuntimeError(
            f"Téléchargement impossible ({exc}).\n"
            f"Télécharge le fichier à la main depuis :\n  {url}\n"
            f"et place-le ici :\n  {path}"
        ) from exc

    if partial.stat().st_size < min_size:
        partial.unlink()
        raise RuntimeError(
            f"Fichier téléchargé incomplet pour {filename}. "
            f"Télécharge-le à la main depuis {url} et place-le dans {config.MODELS_DIR}."
        )
    partial.replace(path)
    print(f"  -> {path}")
    return path


def main():
    try:
        for filename in config.MODEL_URLS:
            ensure_model(filename)
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    print("Modèles prêts.")


if __name__ == "__main__":
    main()
