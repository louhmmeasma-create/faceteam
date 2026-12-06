"""Chargement des modèles MTCNN (détection) et FaceNet (embeddings) de facenet-pytorch.

Usage :  python -m src.models
Vérifie l'installation et télécharge à l'avance les poids de FaceNet (~107 Mo).
Sinon, ils sont téléchargés automatiquement au premier usage.

Les modèles sont chargés une seule fois par programme (cache), sur CPU.
"""
from src import config

INSTALL_HELP = (
    "Installation (deux commandes, dans l'environnement virtuel) :\n"
    "  pip install -r requirements.txt\n"
    "  pip install facenet-pytorch==2.6.0 --no-deps"
)
FACENET_WEIGHTS_URL = (
    "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
)

_cache = {}


def check_installation():
    """Vérifie que torch et facenet-pytorch sont importables, sinon message clair."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"PyTorch n'est pas installé ({exc}).\n{INSTALL_HELP}") from exc
    try:
        import facenet_pytorch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"facenet-pytorch n'est pas installé ou incomplet ({exc}).\n{INSTALL_HELP}") from exc


def load_mtcnn():
    """Détecteur MTCNN (tous les visages de l'image, petite taille minimale interne)."""
    if "mtcnn" not in _cache:
        check_installation()
        from facenet_pytorch import MTCNN
        _cache["mtcnn"] = MTCNN(
            keep_all=True,
            min_face_size=config.MTCNN_MIN_FACE_SIZE,
            thresholds=list(config.MTCNN_THRESHOLDS),
            post_process=False,
            device=config.DEVICE,
        )
    return _cache["mtcnn"]


def load_facenet():
    """Réseau FaceNet (InceptionResnetV1) pré-entraîné, en mode évaluation."""
    if "facenet" not in _cache:
        check_installation()
        from facenet_pytorch import InceptionResnetV1
        try:
            model = InceptionResnetV1(pretrained=config.FACENET_PRETRAINED, device=config.DEVICE)
        except Exception as exc:  # réseau, proxy, fichier corrompu...
            import os
            import torch.hub
            folder = os.path.join(os.path.dirname(torch.hub.get_dir()), "checkpoints")
            raise RuntimeError(
                f"Impossible de charger les poids de FaceNet ({exc}).\n"
                f"Télécharge le fichier à la main depuis :\n  {FACENET_WEIGHTS_URL}\n"
                f"et place-le dans :\n  {folder}\n"
                "(si un fichier incomplet s'y trouve déjà, supprime-le d'abord)."
            ) from exc
        _cache["facenet"] = model.eval()
    return _cache["facenet"]


def main():
    try:
        print("Vérification de l'installation ...")
        check_installation()
        print("Chargement de MTCNN ...")
        load_mtcnn()
        print("Chargement de FaceNet (téléchargement des poids au premier lancement) ...")
        load_facenet()
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    print(f"Modèles prêts (MTCNN + FaceNet {config.FACENET_PRETRAINED}, {config.EMBEDDING_DIM} dimensions, "
          f"{config.DEVICE}).")


if __name__ == "__main__":
    main()
