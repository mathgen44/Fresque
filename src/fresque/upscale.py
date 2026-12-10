"""Agrandissement d'une image sans la détériorer (nœud « Agrandissement »).

Deux temps :

1. **Super-résolution** : un réseau ESRGAN (RRDBNet, ×4) reconstruit les détails, par
   tuiles avec une marge de contexte rognée (aucun raccord visible), puis l'image est
   ramenée au facteur voulu (×1,5, ×2, ×4) par un filtre de Lanczos. Le réseau ne fait
   qu'affiner ce qui existe : pas de motif inventé, visages inchangés.
2. **Raffinage** (facultatif) : chaque tuile de l'image agrandie repasse dans FLUX.2
   Klein en img2img à faible débruitage, avec un prompt neutre, pour des textures plus
   naturelles. Les tuiles se recouvrent et sont fondues ; seules les hautes fréquences
   du raffinage sont gardées (couleurs et formes restent celles de l'étape 1) et les
   visages, protégés par défaut, gardent le résultat de la super-résolution.

Le réseau RRDBNet est réécrit ici en PyTorch pur (architecture ESRGAN, Wang et al.
2018) ; il lit les deux formats de poids courants (ESRGAN d'origine « model.N… » et
BasicSR / Real-ESRGAN « conv_first… »), en .pth ou .safetensors, déposés dans le dossier
`upscale_models/` d'un dossier de modèles (même rangement que ComfyUI).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("fresque.upscale")

FACTORS = ("1.5", "2", "4")
MODELS_DIR = "upscale_models"
SUFFIXES = (".pth", ".safetensors")
# Modèle choisi par défaut, dans cet ordre (nom de fichier, sans la casse).
PREFERRED = ("4x-ultrasharp", "realesrgan_x4plus")

REFINE_PROMPT = ("high resolution photo, sharp focus, fine natural detail and texture, "
                 "same content")
REFINE_TILE = 1024  # tuile du raffinage : la résolution native de Klein
REFINE_OVERLAP = 192  # recouvrement des tuiles du raffinage (fondu)


# --- Modèles présents ----------------------------------------------------------------


def find_models(roots: list[Path]) -> dict[str, Path]:
    """{nom (fichier sans extension): chemin} des modèles de super-résolution trouvés
    dans `<racine>/upscale_models/` (premier trouvé pour un même nom)."""
    found: dict[str, Path] = {}
    for root in roots:
        folder = Path(root) / MODELS_DIR
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in SUFFIXES and path.is_file() and path.stat().st_size:
                found.setdefault(path.stem, path)
    return found


def default_model(names) -> str | None:
    names = sorted(names)
    for wanted in PREFERRED:
        for n in names:
            if n.lower() == wanted:
                return n
    return names[0] if names else None


# --- Réseau RRDBNet (ESRGAN) ----------------------------------------------------------


def _network(num_in: int, num_out: int, num_feat: int, num_block: int, num_grow: int,
             num_up: int):
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    class DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(5):
                setattr(self, f"conv{i + 1}", nn.Conv2d(
                    num_feat + i * num_grow, num_feat if i == 4 else num_grow, 3, 1, 1))
            self.act = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            feats = [x]
            for i in range(4):
                feats.append(self.act(getattr(self, f"conv{i + 1}")(torch.cat(feats, 1))))
            return self.conv5(torch.cat(feats, 1)) * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(num_in, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB() for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.ups = nn.ModuleList(nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                                     for _ in range(num_up))
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out, 3, 1, 1)
            self.act = nn.LeakyReLU(0.2, inplace=True)
            self.unshuffle = {3: 1, 12: 2, 48: 4}[num_in]  # variantes ×2 et ×1

        def forward(self, x):
            if self.unshuffle > 1:
                x = F.pixel_unshuffle(x, self.unshuffle)
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            for up in self.ups:
                feat = self.act(up(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.act(self.conv_hr(feat)))

    return RRDBNet()


_OLD_BLOCK = re.compile(r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0\.(weight|bias)")


def convert_state_dict(sd: dict) -> dict:
    """Poids ESRGAN (ancien format « model.N… » ou BasicSR « conv_first… ») → noms du
    RRDBNet de ce module."""
    for key in ("params_ema", "params", "state_dict"):
        if key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    out = {}
    if "model.0.weight" in sd:
        convs = sorted({int(k.split(".")[1]) for k in sd if re.fullmatch(
            r"model\.\d+\.weight", k)})
        # 0 : conv_first, puis un conv par agrandissement ×2, enfin conv_hr et conv_last.
        names = {convs[0]: "conv_first", convs[-2]: "conv_hr", convs[-1]: "conv_last"}
        for i, idx in enumerate(convs[1:-2]):
            names[idx] = f"ups.{i}"
        for k, v in sd.items():
            m = _OLD_BLOCK.fullmatch(k)
            if m:
                out[f"body.{m[1]}.rdb{m[2]}.conv{m[3]}.{m[4]}"] = v
            elif re.fullmatch(r"model\.1\.sub\.\d+\.(weight|bias)", k):
                out[f"conv_body.{k.rsplit('.', 1)[1]}"] = v
            else:
                idx, kind = k.split(".")[1], k.rsplit(".", 1)[1]
                if int(idx) in names:
                    out[f"{names[int(idx)]}.{kind}"] = v
        return out
    for k, v in sd.items():
        m = re.fullmatch(r"conv_up(\d)\.(weight|bias)", k)
        out[f"ups.{int(m[1]) - 1}.{m[2]}" if m else k] = v
    return out


class Upscaler:
    """Réseau de super-résolution chargé : `run(image)` → image `scale` fois plus grande."""

    def __init__(self, path: Path, device: str = "cpu"):
        import torch

        path = Path(path)
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            raw = load_file(str(path))
        else:
            raw = torch.load(str(path), map_location="cpu", weights_only=True)
        sd = convert_state_dict(raw)
        if "conv_first.weight" not in sd or "body.0.rdb1.conv1.weight" not in sd:
            raise ValueError(f"{path.name} : architecture non reconnue (ESRGAN attendu)")
        num_in = sd["conv_first.weight"].shape[1]
        num_feat = sd["conv_first.weight"].shape[0]
        num_grow = sd["body.0.rdb1.conv1.weight"].shape[0]
        num_block = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("body."))
        num_up = sum(1 for k in sd if re.fullmatch(r"ups\.\d+\.weight", k))
        net = _network(num_in, sd["conv_last.weight"].shape[0], num_feat, num_block,
                       num_grow, num_up)
        net.load_state_dict(sd, strict=True)
        self.name = path.stem
        self.scale = 2 ** num_up // net.unshuffle
        self.device = torch.device(device)
        # FP16 sur le GPU : deux fois moins de mémoire, sans écart visible.
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.net = net.eval().to(self.device, self.dtype)

    def run(self, image, *, tile: int = 512, pad: int = 24,
            progress: Callable[[float], None] | None = None):
        """Image PIL → image `scale` fois plus grande. Tuiles de `tile` px, chacune
        calculée avec `pad` px de contexte autour, rognés ensuite : pas de raccord."""
        import numpy as np
        import torch
        from PIL import Image

        alpha = image.getchannel("A") if image.mode in ("RGBA", "LA") else None
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        _, _, h, w = x.shape
        s = self.scale
        out = torch.empty((3, h * s, w * s), dtype=torch.uint8)
        boxes = [(y, xx) for y in range(0, h, tile) for xx in range(0, w, tile)]
        with torch.inference_mode():
            for n, (y0, x0) in enumerate(boxes):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
                py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
                part = x[:, :, py0:py1, px0:px1].to(self.device, self.dtype)
                res = self.net(part).float().clamp_(0, 1)[0]
                res = res[:, (y0 - py0) * s:(y1 - py0) * s, (x0 - px0) * s:(x1 - px0) * s]
                out[:, y0 * s:y1 * s, x0 * s:x1 * s] = (res * 255).round_().byte().cpu()
                if progress is not None:
                    progress((n + 1) / len(boxes))
        result = Image.fromarray(out.permute(1, 2, 0).numpy())
        if alpha is not None:
            result.putalpha(alpha.resize(result.size, Image.Resampling.LANCZOS))
        return result


def target_size(size: tuple[int, int], factor: float) -> tuple[int, int]:
    return max(1, round(size[0] * factor)), max(1, round(size[1] * factor))


def super_resolve(image, upscaler: Upscaler | None, factor: float, *,
                  progress: Callable[[float], None] | None = None):
    """Image agrandie `factor` fois : réseau de super-résolution puis Lanczos jusqu'à la
    taille voulue (sans réseau : Lanczos seul)."""
    from PIL import Image

    size = target_size(image.size, factor)
    big = image
    while upscaler is not None and big.size[0] < size[0]:  # ×4 puis ×4… si besoin
        big = upscaler.run(big, progress=progress)
    if big.size != size:
        big = big.resize(size, Image.Resampling.LANCZOS)
    return big


# --- Raffinage par tuiles --------------------------------------------------------------


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Débuts des tuiles couvrant `length` px, recouvrement d'au moins `overlap` px."""
    if length <= tile:
        return [0]
    count = -(-(length - overlap) // (tile - overlap))  # arrondi supérieur
    step = (length - tile) / (count - 1)
    return [round(i * step) for i in range(count)]


def _ramp(n: int, before: int, after: int):
    """Poids 1D d'une tuile : montée linéaire sur `before` px, descente sur `after`."""
    import numpy as np

    w = np.ones(n, dtype=np.float32)
    if before:
        w[:before] = np.linspace(0, 1, before + 2, dtype=np.float32)[1:-1]
    if after:
        w[n - after:] = np.linspace(1, 0, after + 2, dtype=np.float32)[1:-1]
    return w


def face_mask(size: tuple[int, int], boxes, grow: float = 1.6):
    """Masque (0 → 1) des visages, agrandi de `grow` et adouci : 1 = garder la
    super-résolution telle quelle."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for x, y, w, h in boxes:
        cx, cy, r = x + w / 2, y + h / 2, max(w, h) * grow / 2
        draw.ellipse((cx - r, cy - r * 1.15, cx + r, cy + r * 1.15), fill=255)
    if not boxes:
        return None
    blur = max(4, round(min(max(b[2], b[3]) for b in boxes) * 0.15))
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(mask, dtype=np.float32)[..., None] / 255.0


def refine(image, generate: Callable, *, tile: int = REFINE_TILE,
           overlap: int = REFINE_OVERLAP, faces=(), keep_low: float = 3.0,
           progress: Callable[[float], None] | None = None):
    """Raffine `image` (déjà agrandie) tuile par tuile : `generate(tuile PIL, index)` →
    tuile raffinée de même taille. Les tuiles se recouvrent et sont fondues ; on garde
    les basses fréquences de `image` (flou gaussien de rayon `keep_low` px) et les
    hautes fréquences du raffinage ; les zones de `faces` (x, y, l, h) restent celles
    de `image`."""
    import numpy as np
    from PIL import Image, ImageFilter

    rgb = image.convert("RGB")
    width, height = rgb.size
    # Tuiles en multiples de 16 (exigence de Klein), au plus la taille de l'image.
    tw, th = min(tile, width) // 16 * 16, min(tile, height) // 16 * 16
    if tw < 256 or th < 256:
        return image  # trop petite pour un raffinage utile
    xs, ys = tile_starts(width, tw, overlap), tile_starts(height, th, overlap)
    acc = np.zeros((height, width, 3), dtype=np.float32)
    weight = np.zeros((height, width, 1), dtype=np.float32)
    total = len(xs) * len(ys)
    n = 0
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            part = rgb.crop((x, y, x + tw, y + th))
            done = generate(part, n).convert("RGB")
            if done.size != part.size:
                done = done.resize(part.size, Image.Resampling.LANCZOS)
            # Fondu seulement là où une voisine recouvre la tuile.
            ov_l = xs[ix - 1] + tw - x if ix else 0
            ov_r = x + tw - xs[ix + 1] if ix + 1 < len(xs) else 0
            ov_t = ys[iy - 1] + th - y if iy else 0
            ov_b = y + th - ys[iy + 1] if iy + 1 < len(ys) else 0
            wgt = (_ramp(th, ov_t, ov_b)[:, None] * _ramp(tw, ov_l, ov_r)[None, :])[..., None]
            acc[y:y + th, x:x + tw] += np.asarray(done, dtype=np.float32) * wgt
            weight[y:y + th, x:x + tw] += wgt
            n += 1
            if progress is not None:
                progress(n / total)
    refined = acc / np.maximum(weight, 1e-6)
    base = np.asarray(rgb, dtype=np.float32)
    if keep_low > 0:
        def low(a):
            img = Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))
            return np.asarray(img.filter(ImageFilter.GaussianBlur(keep_low)), dtype=np.float32)

        refined = refined - low(refined) + low(base)
    mask = face_mask((width, height), list(faces)) if faces else None
    if mask is not None:
        refined = refined * (1 - mask) + base * mask
    out = Image.fromarray(np.clip(refined, 0, 255).round().astype(np.uint8))
    if image.mode in ("RGBA", "LA"):
        out.putalpha(image.getchannel("A"))
    return out
