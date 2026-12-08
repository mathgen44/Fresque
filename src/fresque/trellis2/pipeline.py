"""Image → modèle 3D texturé avec TRELLIS.2 (Microsoft, MIT), en PyTorch pur.

Reprend le déroulé de ``Trellis2ImageTo3DPipeline`` (code MIT de Microsoft)
avec les adaptations de Fresque :

- aucune extension CUDA : convolution creuse, attention et extraction du
  maillage sont en PyTorch (voir ``modules/sparse/conv/conv.py`` et
  ``voxels.py``) ;
- l'arrière-plan est retiré par le BiRefNet de Fresque (MIT) au lieu de
  RMBG-2.0 (licence non commerciale) ;
- les poids viennent soit du dépôt officiel ``microsoft/TRELLIS.2-4B``, soit
  des fichiers réempaquetés par Comfy-Org (mêmes tenseurs, préfixés, INT8
  « convrot » décompressé au chargement) ;
- un seul modèle à la fois sur le GPU ;
- plusieurs vues du même objet : à chaque pas, la prédiction du modèle est la
  moyenne de ses prédictions pour chaque vue (le mode « multidiffusion » de
  TRELLIS, premier du nom).
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("fresque.trellis2")

# --- Configurations des checkpoints (ckpts/*.json du dépôt microsoft/TRELLIS.2-4B) ---

_FLOW = dict(
    model_channels=1536,
    cond_channels=1024,
    num_blocks=30,
    num_heads=12,
    mlp_ratio=5.3334,
    pe_mode="rope",
    share_mod=True,
    initialization="scaled",
    qk_rms_norm=True,
    qk_rms_norm_cross=True,
    dtype="bfloat16",
)
_UNET = dict(
    model_channels=[1024, 512, 256, 128, 64],
    latent_channels=32,
    num_blocks=[4, 16, 8, 4, 0],
    block_type=["SparseConvNeXtBlock3d"] * 5,
    up_block_type=["SparseResBlockC2S3d"] * 4,
    block_args=[{}] * 5,
    use_fp16=True,
)

CONFIGS = {
    "ss_flow": (
        "SparseStructureFlowModel",
        dict(resolution=16, in_channels=8, out_channels=8, **_FLOW),
    ),
    "ss_dec": (
        "SparseStructureDecoder",
        dict(
            out_channels=1,
            latent_channels=8,
            num_res_blocks=2,
            num_res_blocks_middle=2,
            channels=[512, 128, 32],
            use_fp16=True,
        ),
    ),
    "shape_flow_512": (
        "SLatFlowModel",
        dict(resolution=32, in_channels=32, out_channels=32, **_FLOW),
    ),
    "shape_flow_1024": (
        "SLatFlowModel",
        dict(resolution=64, in_channels=32, out_channels=32, **_FLOW),
    ),
    "tex_flow_1024": (
        "SLatFlowModel",
        dict(resolution=64, in_channels=64, out_channels=32, **_FLOW),
    ),
    "shape_dec": ("FlexiDualGridVaeDecoder", dict(resolution=256, **_UNET)),
    "tex_dec": ("SparseUnetVaeDecoder", dict(out_channels=6, pred_subdiv=False, **_UNET)),
}

# Fichiers du dépôt officiel (un modèle par fichier, tenseurs sans préfixe).
OFFICIAL_FILES = {
    "ss_flow": "ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "ss_dec": "ss_dec_conv3d_16l8_fp16.safetensors",
    "shape_flow_512": "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "shape_flow_1024": "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "tex_flow_1024": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "shape_dec": "shape_dec_next_dc_f16c32_fp16.safetensors",
    "tex_dec": "tex_dec_next_dc_f16c32_fp16.safetensors",
}

# Fichiers Comfy-Org : (motif du nom de fichier, préfixe des tenseurs).
COMFY_PREFIXES = {
    "ss_flow": ("trellis_2", "model.structure_model."),
    "shape_flow_512": ("trellis_2", "model.img2shape_512."),
    "shape_flow_1024": ("trellis_2", "model.img2shape."),
    "tex_flow_1024": ("trellis_2", "model.shape2txt."),
    "ss_dec": ("shape_vae", "struct_dec."),
    "shape_dec": ("shape_vae", "shape_dec."),
    "tex_dec": ("texture_vae", "txt_dec."),
}

# Échantillonneurs (pipeline.json officiel).
SAMPLER_PARAMS = {
    "ss": dict(
        steps=12,
        guidance_strength=7.5,
        guidance_rescale=0.7,
        guidance_interval=[0.6, 1.0],
        rescale_t=5.0,
    ),
    "shape": dict(
        steps=12,
        guidance_strength=7.5,
        guidance_rescale=0.5,
        guidance_interval=[0.6, 1.0],
        rescale_t=3.0,
    ),
    "tex": dict(
        steps=12,
        guidance_strength=1.0,
        guidance_rescale=0.0,
        guidance_interval=[0.6, 0.9],
        rescale_t=3.0,
    ),
}
SHAPE_NORM = dict(
    mean=[
        0.781296,
        0.018091,
        -0.495192,
        -0.558457,
        1.060530,
        0.093252,
        1.518149,
        -0.933218,
        -0.732996,
        2.604095,
        -0.118341,
        -2.143904,
        0.495076,
        -2.179512,
        -2.130751,
        -0.996944,
        0.261421,
        -2.217463,
        1.260067,
        -0.150213,
        3.790713,
        1.481266,
        -1.046058,
        -1.523667,
        -0.059621,
        2.220780,
        1.621212,
        0.877230,
        0.567247,
        -3.175944,
        -3.186688,
        1.578665,
    ],
    std=[
        5.972266,
        4.706852,
        5.445010,
        5.209927,
        5.320220,
        4.547237,
        5.020802,
        5.444004,
        5.226681,
        5.683095,
        4.831436,
        5.286469,
        5.652043,
        5.367606,
        5.525084,
        4.730578,
        4.805265,
        5.124013,
        5.530808,
        5.619001,
        5.103930,
        5.417670,
        5.269677,
        5.547194,
        5.634698,
        5.235274,
        6.110351,
        5.511298,
        6.237273,
        4.879207,
        5.347008,
        5.405691,
    ],
)
TEX_NORM = dict(
    mean=[
        3.501659,
        2.212398,
        2.226094,
        0.251093,
        -0.026248,
        -0.687364,
        0.439898,
        -0.928075,
        0.029398,
        -0.339596,
        -0.869527,
        1.038479,
        -0.972385,
        0.126042,
        -1.129303,
        0.455149,
        -1.209521,
        2.069067,
        0.544735,
        2.569128,
        -0.323407,
        2.293000,
        -1.925608,
        -1.217717,
        1.213905,
        0.971588,
        -0.023631,
        0.106750,
        2.021786,
        0.250524,
        -0.662387,
        -0.768862,
    ],
    std=[
        2.665652,
        2.743913,
        2.765121,
        2.595319,
        3.037293,
        2.291316,
        2.144656,
        2.911822,
        2.969419,
        2.501689,
        2.154811,
        3.163343,
        2.621215,
        2.381943,
        3.186697,
        3.021588,
        2.295916,
        3.234985,
        3.233086,
        2.260140,
        2.874801,
        2.810596,
        3.292720,
        2.674999,
        2.680878,
        2.372054,
        2.451546,
        2.353556,
        2.995195,
        2.379849,
        2.786195,
        2.775190,
    ],
)
PBR_LAYOUT = {
    "base_color": slice(0, 3),
    "metallic": slice(3, 4),
    "roughness": slice(4, 5),
    "alpha": slice(5, 6),
}

# DINOv3 ViT-L/16 (facebook/dinov3-vitl16-pretrain-lvd1689m).
DINO_CONFIG = dict(
    hidden_size=1024,
    intermediate_size=4096,
    num_hidden_layers=24,
    num_attention_heads=16,
    num_register_tokens=4,
    patch_size=16,
)


# --- Chargement des poids ---


@contextlib.contextmanager
def _no_init():
    """Construit un module sans initialisation aléatoire (les poids sont chargés ensuite)."""
    names = (
        "normal_",
        "uniform_",
        "xavier_uniform_",
        "xavier_normal_",
        "kaiming_uniform_",
        "kaiming_normal_",
        "constant_",
        "zeros_",
        "ones_",
        "trunc_normal_",
    )
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda t, *a, **k: t)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


def read_tensors(path: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    """Tenseurs d'un safetensors (préfixe retiré), INT8 de ComfyUI décompressé en FP32."""
    from safetensors import safe_open

    from fresque.pipelines.sources import _comfy_quant, dequantize_int8

    out = {}
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        for key in keys:
            if not key.startswith(prefix) or key.endswith((".comfy_quant", ".weight_scale")):
                continue
            t = f.get_tensor(key)
            if t.dtype == torch.int8:
                stem = key.removesuffix(".weight")
                q = _comfy_quant(f, keys, stem)
                t = dequantize_int8(
                    t,
                    f.get_tensor(f"{stem}.weight_scale"),
                    convrot_groupsize=int(q.get("convrot_groupsize", 256))
                    if q.get("convrot")
                    else None,
                )
            out[key[len(prefix) :]] = t
    return out


def build_model(name: str, state: dict[str, torch.Tensor]) -> torch.nn.Module:
    from .models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from .models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from .models.sparse_structure_flow import SparseStructureFlowModel
    from .models.sparse_structure_vae import SparseStructureDecoder
    from .models.structured_latent_flow import SLatFlowModel

    classes = {
        c.__name__: c
        for c in (
            FlexiDualGridVaeDecoder,
            SparseUnetVaeDecoder,
            SparseStructureFlowModel,
            SparseStructureDecoder,
            SLatFlowModel,
        )
    }
    cls, args = CONFIGS[name]
    with _no_init():
        model = classes[cls](**args)
    expected = model.state_dict()
    computed = {n for n, _ in model.named_buffers()}  # ex. rope_phases, calculés à la construction
    missing = set(expected) - set(state) - computed
    unexpected = set(state) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"{name} : poids incompatibles (manquants {sorted(missing)[:5]}, "
            f"en trop {sorted(unexpected)[:5]})"
        )
    model.load_state_dict(
        {k: v.to(expected[k].dtype) for k, v in state.items()}, strict=False, assign=True
    )
    return model.eval().requires_grad_(False)


@dataclass
class WeightFiles:
    """Où trouver chaque modèle : {nom: (fichier, préfixe)}, plus DINOv3."""

    models: dict[str, tuple[Path, str]]
    dino: Path

    @classmethod
    def find(cls, roots: list[Path]) -> WeightFiles:
        """Cherche les poids officiels puis ceux de Comfy-Org dans ``roots`` (récursif)."""
        files = [p for r in roots if r.exists() for p in r.rglob("*.safetensors")]
        by_name = {p.name: p for p in files}
        models: dict[str, tuple[Path, str]] = {}
        for name, fname in OFFICIAL_FILES.items():
            if fname in by_name:
                models[name] = (by_name[fname], "")
        for name, (pattern, prefix) in COMFY_PREFIXES.items():
            if name in models:
                continue
            match = sorted(p for p in files if p.name.startswith("trellis") and pattern in p.name)
            if match:
                models[name] = (match[0], prefix)
        dino = next(
            (
                p
                for p in files
                if "dinov3" in p.name.lower().replace("_", "")
                and "vitl" in p.name.lower().replace("_", "")
                or p.name.startswith("dino_v3_L")
            ),
            None,
        )
        if dino is None and "model.safetensors" in by_name:
            dino = next(
                (p for p in files if p.name == "model.safetensors" and "dinov3" in str(p).lower()),
                None,
            )
        missing = [n for n in CONFIGS if n not in models] + (
            ["DINOv3 ViT-L"] if dino is None else []
        )
        if missing:
            raise FileNotFoundError("poids TRELLIS.2 introuvables : " + ", ".join(missing))
        return cls(models, dino)


# --- Conditionnement par l'image ---


class DinoFeatures:
    """Jetons DINOv3 ViT-L/16 normalisés (comme ``DinoV3FeatureExtractor`` de TRELLIS.2)."""

    def __init__(self, path: Path):
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        state = {k: v for k, v in read_tensors(path).items() if not k.startswith("naf.")}
        state = {k.removeprefix("model."): v for k, v in state.items()}
        with _no_init():
            self.model = DINOv3ViTModel(DINOv3ViTConfig(**DINO_CONFIG))
        expected = self.model.state_dict()
        # transformers 5 range les couches sous « model.layer » (fichiers : « layer »).
        state = {(k if k in expected else f"model.{k}"): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if k in expected}
        missing = [k for k in expected if k not in state and not k.startswith("norm.")]
        if missing:
            raise ValueError(f"DINOv3 : poids manquants {missing[:5]}")
        self.model.load_state_dict(state, strict=False, assign=True)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, image, size: int, device) -> torch.Tensor:
        from PIL import Image

        img = image.resize((size, size), Image.Resampling.LANCZOS)
        x = torch.from_numpy(np.asarray(img.convert("RGB"), np.float32) / 255).permute(2, 0, 1)[
            None
        ]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = ((x - mean) / std).to(device)
        m = self.model
        x = x.to(m.embeddings.patch_embeddings.weight.dtype)
        h = m.embeddings(x, bool_masked_pos=None)
        h = m.model(h, position_embeddings=m.rotary_emb(x)).last_hidden_state
        # TRELLIS.2 normalise sans la couche « norm » apprise de DINOv3.
        return torch.nn.functional.layer_norm(h.float(), h.shape[-1:])


def prepare_image(image, mask_fn: Callable | None):
    """Sujet détouré, recadré au carré sur fond noir (comme ``preprocess_image``)."""
    from PIL import Image

    image = image.copy()
    scale = min(1.0, 1024 / max(image.size))
    if scale < 1:
        image = image.resize(
            (int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS
        )
    alpha = None
    if image.mode == "RGBA":
        a = np.asarray(image)[:, :, 3]
        if not np.all(a == 255):
            alpha = a.astype(np.float32) / 255
    if alpha is None:
        if mask_fn is None:
            raise ValueError("image sans transparence et pas de détourage disponible")
        m = Image.fromarray((np.clip(mask_fn(image), 0, 1) * 255).astype(np.uint8)).resize(
            image.size, Image.Resampling.BICUBIC
        )
        alpha = np.asarray(m, np.float32) / 255
    rgb = np.asarray(image.convert("RGB"), np.float32) / 255
    ys, xs = np.nonzero(alpha > 0.8)
    if len(xs) == 0:
        raise ValueError("aucun sujet détecté dans l'image")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    box = (int(cx - size // 2), int(cy - size // 2), int(cx + size // 2), int(cy + size // 2))
    out = Image.fromarray((rgb * alpha[..., None] * 255).astype(np.uint8)).crop(box)
    return out


# --- Pipeline ---

MAX_VIEWS = 4


class AveragedViews:
    """Modèle de flux conditionné par plusieurs vues : appelé avec une liste de
    conditionnements, il renvoie la moyenne de ses prédictions pour chacun."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x, t, cond, **kwargs):
        if not isinstance(cond, list):
            return self.model(x, t, cond, **kwargs)
        out = self.model(x, t, cond[0], **kwargs)
        for c in cond[1:]:
            out = out + self.model(x, t, c, **kwargs)
        return out / len(cond)



@dataclass
class Result:
    vertices: torch.Tensor  # (V, 3), espace [-0,5 ; 0,5]³, axe z vers le haut
    faces: torch.Tensor  # (F, 3)
    voxel_coords: torch.Tensor  # (N, 3) voxels de texture
    voxel_attrs: torch.Tensor  # (N, 6) couleur, métal, rugosité, alpha dans [0, 1]
    resolution: int  # taille de la grille des voxels
    timings: dict = field(default_factory=dict)


class Trellis2:
    """Pipeline image → 3D. Les modèles restent sur le CPU entre deux étapes."""

    def __init__(self, weights: WeightFiles, device="cuda", mask_fn: Callable | None = None):
        self.weights = weights
        self.device = torch.device(device)
        self.mask_fn = mask_fn
        self._models: dict[str, torch.nn.Module] = {}
        self._dino: DinoFeatures | None = None
        self._tensors: dict[Path, dict[str, torch.Tensor]] = {}

    # Chargement paresseux : un fichier Comfy-Org regroupe plusieurs modèles.
    def model(self, name: str) -> torch.nn.Module:
        if name not in self._models:
            path, prefix = self.weights.models[name]
            t0 = time.perf_counter()
            state = read_tensors(path, prefix)
            self._models[name] = build_model(name, state)
            log.info("TRELLIS.2 %s chargé en %.1f s", name, time.perf_counter() - t0)
        return self._models[name]

    @contextlib.contextmanager
    def on_gpu(self, name: str):
        m = self.model(name).to(self.device)
        try:
            yield m
        finally:
            m.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def dino(self) -> DinoFeatures:
        if self._dino is None:
            self._dino = DinoFeatures(self.weights.dino)
        return self._dino

    @torch.no_grad()
    def run(
        self,
        image,
        views=(),
        seed: int = 42,
        resolution: int = 1024,
        max_tokens: int = 49152,
        steps: dict | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> Result:
        from .modules.sparse import SparseTensor
        from .pipelines.samplers import FlowEulerGuidanceIntervalSampler

        say = progress or (lambda s: None)
        timings: dict[str, float] = {}
        clock = time.perf_counter()

        def lap(name):
            nonlocal clock
            now = time.perf_counter()
            timings[name] = round(now - clock, 2)
            clock = now

        sampler = FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
        params = {k: dict(v) for k, v in SAMPLER_PARAMS.items()}
        for k, n in (steps or {}).items():
            params[k]["steps"] = n
        dev = self.device

        # `views` : autres photos du même objet (de dos, de côté…), en plus de `image`.
        images = [image, *views]
        if len(images) > MAX_VIEWS:
            raise ValueError(f"au plus {MAX_VIEWS} vues")
        say("préparation de l'image" if len(images) == 1 else f"{len(images)} vues")
        images = [prepare_image(im, self.mask_fn) for im in images]
        dino = self.dino()
        dino.model.to(dev)
        feats = {r: [dino(im, r, dev) for im in images] for r in (512, 1024)}
        dino.model.to("cpu")
        conds = {
            r: {"cond": c if len(c) > 1 else c[0], "neg_cond": torch.zeros_like(c[0])}
            for r, c in feats.items()
        }
        lap("conditionnement")

        torch.manual_seed(seed)
        say("structure")
        with self.on_gpu("ss_flow") as flow:
            noise = torch.randn(
                1, flow.in_channels, flow.resolution, flow.resolution, flow.resolution
            ).to(dev)
            z = sampler.sample(
                AveragedViews(flow), noise, **conds[512], **params["ss"], verbose=False
            ).samples
        with self.on_gpu("ss_dec") as dec:
            occ = dec(z) > 0
        occ = torch.nn.functional.max_pool3d(occ.float(), 2, 2, 0) > 0.5  # 64 → 32
        coords = torch.argwhere(occ)[:, [0, 2, 3, 4]].int()
        lap("structure")

        shape_std = torch.tensor(SHAPE_NORM["std"], device=dev)[None]
        shape_mean = torch.tensor(SHAPE_NORM["mean"], device=dev)[None]

        say("forme (512)")
        with self.on_gpu("shape_flow_512") as flow:
            noise = SparseTensor(
                feats=torch.randn(coords.shape[0], flow.in_channels).to(dev), coords=coords
            )
            slat = sampler.sample(
                AveragedViews(flow), noise, **conds[512], **params["shape"], verbose=False
            ).samples
        slat = slat * shape_std + shape_mean
        with self.on_gpu("shape_dec") as dec:
            hr = dec.upsample(slat, upsample_times=4)
        hr_res = resolution
        while True:
            q = torch.cat([hr[:, :1], ((hr[:, 1:] + 0.5) / 512 * (hr_res // 16)).int()], dim=1)
            coords = q.unique(dim=0)
            if coords.shape[0] < max_tokens or hr_res == 1024:
                break
            hr_res -= 128
        lap("forme 512")

        say(f"forme ({hr_res})")
        with self.on_gpu("shape_flow_1024") as flow:
            noise = SparseTensor(
                feats=torch.randn(coords.shape[0], flow.in_channels).to(dev), coords=coords
            )
            slat = sampler.sample(
                AveragedViews(flow), noise, **conds[1024], **params["shape"], verbose=False
            ).samples
        shape_slat = slat * shape_std + shape_mean
        lap("forme haute résolution")

        say("texture")
        with self.on_gpu("tex_flow_1024") as flow:
            normed = (shape_slat - shape_mean) / shape_std
            noise = normed.replace(
                feats=torch.randn(
                    normed.coords.shape[0], flow.in_channels - normed.feats.shape[1]
                ).to(dev)
            )
            tex = sampler.sample(
                AveragedViews(flow),
                noise,
                concat_cond=normed,
                **conds[1024],
                **params["tex"],
                verbose=False,
            ).samples
        tex = (
            tex * torch.tensor(TEX_NORM["std"], device=dev)[None]
            + torch.tensor(TEX_NORM["mean"], device=dev)[None]
        )
        lap("texture")

        say("décodage")
        with self.on_gpu("shape_dec") as dec:
            dec.set_resolution(hr_res)
            meshes, subs = dec(shape_slat, return_subs=True)
        with self.on_gpu("tex_dec") as dec:
            vox = dec(tex, guide_subs=subs) * 0.5 + 0.5
        mesh = meshes[0]
        lap("décodage")
        return Result(
            mesh.vertices,
            mesh.faces,
            vox.coords[:, 1:],
            vox.feats.float().clamp(0, 1),
            hr_res,
            timings,
        )
