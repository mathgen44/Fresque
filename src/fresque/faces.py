"""Analyse des visages sur CPU : détection (YuNet) et ressemblance (SFace).

Modèles du dépôt officiel opencv/opencv_zoo (licence Apache 2.0), exécutés par
OpenCV sans PyTorch ; téléchargés au premier usage dans `models/faces/` et vérifiés
par leur empreinte SHA-256.

Ressemblance : similarité cosinus entre les descripteurs SFace de deux visages
alignés. Au-delà de 0,363 (seuil publié avec le modèle), il s'agit probablement de
la même personne.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

log = logging.getLogger("fresque.faces")

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "detector": (
        "face_detection_yunet_2023mar.onnx",
        f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "recognizer": (
        "face_recognition_sface_2021dec.onnx",
        f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
SAME_PERSON = 0.363  # seuil cosinus publié avec SFace
DETECT_MAX_SIDE = 1280  # images plus grandes réduites pour la détection
MIN_SCORE = 0.8  # confiance minimale d'un visage détecté


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(directory: Path) -> dict[str, Path]:
    """Chemins des deux modèles, téléchargés et vérifiés s'ils manquent."""
    import httpx

    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, (name, url, digest) in MODELS.items():
        path = directory / name
        if not path.is_file():
            log.info("téléchargement de %s", name)
            tmp = path.with_suffix(".part")
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            if _sha256(tmp) != digest:
                tmp.unlink()
                raise RuntimeError(f"{name} : empreinte inattendue, fichier rejeté")
            tmp.replace(path)
        elif _sha256(path) != digest:
            raise RuntimeError(f"{path} : empreinte inattendue (fichier modifié ?)")
        paths[role] = path
    return paths


class FaceAnalyzer:
    def __init__(self, directory: Path):
        import cv2

        paths = ensure_models(Path(directory))
        self.paths = paths
        self._detector = cv2.FaceDetectorYN.create(
            str(paths["detector"]), "", (320, 320), MIN_SCORE, 0.3, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(paths["recognizer"]), "")
        self._lock = threading.Lock()  # objets OpenCV non partageables entre fils

    @staticmethod
    def _decode(data: bytes):
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("image illisible")
        h, w = image.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
        return image, scale

    def _faces(self, image):
        h, w = image.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(image)
        if faces is None:
            return []
        # Le plus grand visage d'abord.
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def boxes(self, image) -> list[tuple[float, ...]]:
        """Visages d'une image PIL, du plus grand au plus petit, en pixels d'origine :
        cadre (x, y, w, h) puis 5 points (œil droit, œil gauche, nez, coins droit et
        gauche de la bouche), en (x, y)."""
        import cv2
        import numpy as np

        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)),
                             interpolation=cv2.INTER_AREA)
        with self._lock:
            faces = self._faces(bgr)
        return [tuple(float(v) / scale for v in f[:14]) for f in faces]

    def similarity(self, image_a, face_a, image_b, face_b) -> float:
        """Ressemblance (cosinus SFace) entre un visage de chaque image PIL ; visages
        donnés comme par `boxes` (cadre puis 5 points, en pixels)."""
        import cv2
        import numpy as np

        def feature(image, face):
            bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            return self._feature(bgr, np.float32([*face[:14], 1.0]))

        with self._lock:
            return float(self._recognizer.match(feature(image_a, face_a),
                                                feature(image_b, face_b),
                                                cv2.FaceRecognizerSF_FR_COSINE))

    def _feature(self, image, face):
        return self._recognizer.feature(self._recognizer.alignCrop(image, face))

    def analyze(self, image_data: bytes, reference_data: bytes | None = None) -> dict:
        """Visages de l'image (cadres en pixels d'origine) ; avec une référence,
        ressemblance de chacun avec le plus grand visage de la référence."""
        import cv2

        with self._lock:
            image, scale = self._decode(image_data)
            faces = self._faces(image)
            result = {
                "faces": [
                    {"box": [round(float(v) / scale) for v in f[:4]],
                     "confidence": round(float(f[14]), 3)}
                    for f in faces
                ],
                "threshold": SAME_PERSON,
            }
            if reference_data is None:
                return result
            ref_image, _ = self._decode(reference_data)
            ref_faces = self._faces(ref_image)
            result["reference_faces"] = len(ref_faces)
            if not ref_faces or not faces:
                result["similarity"] = None
                result["same_person"] = None
                return result
            ref = self._feature(ref_image, ref_faces[0])
            for entry, face in zip(result["faces"], faces, strict=True):
                score = self._recognizer.match(ref, self._feature(image, face),
                                               cv2.FaceRecognizerSF_FR_COSINE)
                entry["similarity"] = round(float(score), 3)
            best = max(e["similarity"] for e in result["faces"])
            result["similarity"] = best
            result["same_person"] = best >= SAME_PERSON
            return result
