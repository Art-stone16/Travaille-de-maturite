"""Interface web locale pour tester tous les modèles avec la webcam.

Le navigateur filme et envoie une image à ce petit serveur Python, qui la
passe dans la même chaîne que les autres scripts : détection des chiffres,
préparation 28 x 28, puis prédiction du modèle choisi. Tout reste sur
l'ordinateur : le serveur n'écoute que sur 127.0.0.1.

Lancement :
    .venv/bin/python scripts/webcam/interface_web.py

La page s'ouvre toute seule sur http://localhost:8000. Sur un Mac, l'iPhone
apparaît dans la liste des caméras grâce à Continuity Camera.
"""

from __future__ import annotations

# Permet aussi le lancement direct depuis n'importe quel répertoire.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from scripts import _bootstrap  # noqa: F401


import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from reconnaissance_chiffres import config as env_config

import cv2
import numpy as np

from reconnaissance_chiffres import detection
from reconnaissance_chiffres.modeles import charger_modele


DOSSIER_MODELES = env_config.MODELES_VALIDES
MODELE_PAR_DEFAUT = "best_relu_10xcascade"
PAGE = Path(__file__).resolve().parent / "interface_web" / "index.html"
TAILLE_MAX_IMAGE = 8 * 1024 * 1024

_modeles_charges = {}
_verrou = threading.Lock()


def modeles_disponibles() -> list[str]:
    """Noms des modèles actifs qui possèdent un best_model.keras."""
    return sorted(
        (chemin.parent.name for chemin in DOSSIER_MODELES.glob("*/best_model.keras")),
        key=str.lower,
    )


def obtenir_modele(nom: str):
    """Charge un modèle une seule fois, puis le garde en mémoire."""
    if nom not in modeles_disponibles():
        raise ValueError(f"Modèle inconnu : {nom}")
    if nom not in _modeles_charges:
        modele = charger_modele(DOSSIER_MODELES / nom / "best_model.keras")
        modele(np.zeros((1, 28, 28, 1), dtype=np.float32), training=False)
        _modeles_charges[nom] = modele
    return _modeles_charges[nom]


def analyser_image(octets: bytes, nom_modele: str) -> dict:
    """Détecte et reconnaît les chiffres d'une image JPEG ou PNG."""
    image = cv2.imdecode(np.frombuffer(octets, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image illisible.")

    debut = time.perf_counter()
    with _verrou:
        modele = obtenir_modele(nom_modele)
        rectangles = detection.detecter_chiffres(image).rectangles
        chiffres = []
        if rectangles:
            lot = np.concatenate(
                [
                    detection.preparer_chiffre_avec_details(image, r).tenseur_modele
                    for r in rectangles
                ],
                axis=0,
            )
            # Appel direct : plus rapide que predict() pour un petit lot en direct.
            probabilites = np.asarray(modele(lot, training=False))
            for (x, y, largeur, hauteur), p in zip(rectangles, probabilites):
                chiffre = int(np.argmax(p))
                chiffres.append(
                    {
                        "x": int(x),
                        "y": int(y),
                        "largeur": int(largeur),
                        "hauteur": int(hauteur),
                        "chiffre": chiffre,
                        "confiance": float(p[chiffre]),
                    }
                )

    return {
        "modele": nom_modele,
        "largeur": int(image.shape[1]),
        "hauteur": int(image.shape[0]),
        "duree_ms": round((time.perf_counter() - debut) * 1000),
        "chiffres": chiffres,
    }


class Gestionnaire(BaseHTTPRequestHandler):
    def _repondre(self, code: int, contenu: bytes, type_contenu: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", type_contenu)
        self.send_header("Content-Length", str(len(contenu)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contenu)

    def _json(self, code: int, donnees: dict) -> None:
        self._repondre(
            code,
            json.dumps(donnees, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self):
        chemin = urlparse(self.path).path
        if chemin in ("/", "/index.html"):
            self._repondre(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif chemin == "/api/modeles":
            self._json(
                200,
                {"modeles": modeles_disponibles(), "par_defaut": MODELE_PAR_DEFAUT},
            )
        else:
            self._json(404, {"erreur": "Introuvable"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/analyser":
            self._json(404, {"erreur": "Introuvable"})
            return
        nom_modele = parse_qs(url.query).get("modele", [MODELE_PAR_DEFAUT])[0]
        taille = int(self.headers.get("Content-Length", 0))
        if not 0 < taille <= TAILLE_MAX_IMAGE:
            self._json(400, {"erreur": "Image absente ou trop grande."})
            return
        try:
            self._json(200, analyser_image(self.rfile.read(taille), nom_modele))
        except ValueError as exc:
            self._json(400, {"erreur": str(exc)})
        except Exception as exc:  # message lisible dans la page
            print(f"Erreur pendant l'analyse : {exc}")
            self._json(500, {"erreur": f"Erreur du serveur : {exc}"})

    def log_message(self, *_):
        pass  # garde le terminal lisible


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Ouvrir l'interface web de reconnaissance par webcam."
    )
    parser.add_argument("--port", type=int, default=8000, help="port local")
    parser.add_argument(
        "--sans-navigateur",
        action="store_true",
        help="ne pas ouvrir la page automatiquement",
    )
    args = parser.parse_args(argv)

    print(f"{len(modeles_disponibles())} modèles trouvés dans {DOSSIER_MODELES}")
    serveur = ThreadingHTTPServer(("127.0.0.1", args.port), Gestionnaire)
    adresse = f"http://localhost:{args.port}"
    print(f"Interface prête : {adresse}  (Ctrl+C pour arrêter)")
    if not args.sans_navigateur:
        threading.Timer(0.8, webbrowser.open, args=(adresse,)).start()
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        serveur.server_close()
        print("\nServeur arrêté.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
