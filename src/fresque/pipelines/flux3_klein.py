"""FLUX 3 Image Klein, avec les mêmes étapes que FLUX.2 Klein (encode, denoise, decode).

Ce qui change par rapport à FLUX.2 (voir `flux2_klein.py`, dont le chargement, la
quantification et la gestion de la VRAM sont repris) :

  - encodeur de texte : Qwen3-VL 4B (sa partie texte), 8 couches empilées (4, 8… 32),
    prompt mis dans le gabarit de conversation puis complété à un multiple de 80 jetons ;
  - transformer : blocs par mode (image, références, texte) puis blocs communs ;
  - planificateur : décalage constant (6,93) ; le modèle « base » s'utilise avec un
    guidage sans classifieur (≈ 50 étapes, guidage 3,5 : deux passes par étape) et le
    modèle distillé (« flow map ») sans guidage, en 4 à 16 étapes ;
  - VAE : celui de FLUX.2.

Les LoRA FLUX 3 s'appliquent comme ceux de FLUX.2 (crochets sur les couches). L'identité
du visage, la morphologie et le détail du visage de Fresque sont propres à FLUX.2 :
refusés ici avec un message clair.
"""

from __future__ import annotations

import math
import time

from fresque.embedding_cache import cache_key
from fresque.pipelines.flux2_klein import Flux2Klein, StageTimings, latent_preview

TEXT_ENCODER_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
# `hidden_states[32]` est l'entrée de la couche 32 : on garde les couches 0 à 32 (voir
# la remarque sur TEXT_ENCODER_KEEP_LAYERS de FLUX.2).
TEXT_ENCODER_KEEP_LAYERS = max(TEXT_ENCODER_LAYERS) + 1
QWEN3_VL_ROPE_THETA = 5_000_000  # base du RoPE de la partie texte de Qwen3-VL
PAD_MULTIPLE = 80  # le texte est complété à un multiple de 80 jetons (recette du modèle)
MAX_SEQUENCE_LENGTH = 2048
SHIFT = 6.93  # décalage constant du calendrier de bruit
IMAGE_ROPE_SCALE = 0.5  # positions des jetons d'image (hauteur, largeur) × 0,5
LATENT_CHANNELS = 128  # latents du VAE de FLUX.2, empaquetés 2 × 2

DEFAULT_STEPS = 50  # modèle « base »
DEFAULT_GUIDANCE = 3.5
DISTILLED_STEPS = 16

# Prompt vide du guidage : toujours une seule fenêtre de 80 jetons.
NEGATIVE_TOKENS = PAD_MULTIPLE

CHAT_TEMPLATE = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

FLUX2_ONLY = ("Identité du visage", "Morphologie", "Détail du visage")


class Flux2OnlyError(ValueError):
    """Fonction de Fresque propre à FLUX.2, demandée avec FLUX 3."""


def flux2_only(what: str) -> Flux2OnlyError:
    return Flux2OnlyError(f"« {what} » ne fonctionne qu'avec FLUX.2 Klein : choisir un "
                          "modèle FLUX.2, ou retirer ce nœud pour FLUX 3")


def sigmas(steps: int, strength: float = 1.0) -> list[float]:
    """Niveaux de bruit de chaque étape, puis 0. De 1 à 1/steps avec le décalage du
    modèle ; en img2img (`strength` < 1), de `strength` à 0 sans décalage (le bruit
    ajouté à l'image de départ est exactement celui du premier niveau)."""
    if strength < 1.0:
        return [strength * (1 - i / steps) for i in range(steps)] + [0.0]
    out = []
    for i in range(steps):
        s = 1.0 - i * (1.0 - 1.0 / steps) / max(1, steps - 1)
        out.append(SHIFT * s / (1 + (SHIFT - 1) * s))
    return out + [0.0]


def image_ids(height: int, width: int, l_coord: int = 0):
    """Positions (t, h, w, l) des jetons d'une grille d'image : 0 pour l'image produite,
    −1, −2… pour les références."""
    import torch

    ids = torch.cartesian_prod(torch.arange(1), torch.arange(height), torch.arange(width),
                               torch.tensor([l_coord])).float()
    ids[:, 1:3] *= IMAGE_ROPE_SCALE
    return ids


def text_ids(length: int):
    """Positions du texte : il avance sur l'axe l."""
    import torch

    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1),
                                torch.arange(length)).float()


def patchify(latents):
    """(B, C, H, W) → (B, 4C, H/2, W/2), comme le pipeline de FLUX 3."""
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def edit_framing(size: tuple[int, int], width: int, height: int) -> str | None:
    """Une référence unique a-t-elle le cadrage de l'image produite (même proportions, à
    un jeton ou 3 % près) ? « crop » : elle la dépasse de moins d'un jeton et il suffit de
    la recadrer au centre ; « resize » : elle doit être mise à l'échelle puis recadrée ;
    None : autre cadrage, la référence garde son prétraitement ordinaire.

    Le modèle recopie une référence position par position (RoPE) : quand ses jetons
    n'ont pas l'échelle de ceux de l'image produite, la personne et le décor sortent
    zoomés et décalés (essais, sortie de 2,6 Mpx : SSIM du décor 0,73 au lieu de 0,89)."""
    rw, rh = size
    scale = max(width / rw, height / rh)  # couvrir l'image produite
    cw, ch = rw * scale, rh * scale  # avant le recadrage
    if cw - width > max(16, 0.03 * width) or ch - height > max(16, 0.03 * height):
        return None
    if width <= rw < width + 16 and height <= rh < height + 16:
        return "crop"
    return "resize"


def fit_to_output(image, width: int, height: int):
    """Référence au cadrage de l'image produite, mise exactement à sa taille."""
    from PIL import Image

    if edit_framing(image.size, width, height) == "resize":
        scale = max(width / image.width, height / image.height)
        image = image.resize((max(width, round(image.width * scale)),
                              max(height, round(image.height * scale))),
                             Image.Resampling.LANCZOS)
    left, top = (image.width - width) // 2, (image.height - height) // 2
    return image.crop((left, top, left + width, top + height))


def unpatchify(latents):
    b, c, h, w = latents.shape
    latents = latents.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


class Flux3Parts:
    """Composants de FLUX 3, rangés comme un pipeline diffusers pour le code commun
    avec FLUX.2 (résidence en VRAM, décodage, aperçus)."""

    vae_scale_factor = 8

    def __init__(self, scheduler, vae, tokenizer, text_encoder, transformer):
        from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor

        self.scheduler, self.vae, self.tokenizer = scheduler, vae, tokenizer
        self.text_encoder, self.transformer = text_encoder, transformer
        self.image_processor = Flux3ImageProcessor()
        self.fresque_device = None

    @property
    def _execution_device(self):
        import torch

        return self.fresque_device or torch.device("cpu")

    _unpatchify_latents = staticmethod(unpatchify)

    def enable_sequential_cpu_offload(self):
        raise ValueError("FLUX 3 : stratégie « sequential » non prise en charge "
                         "(utiliser gpu, offload ou cpu)")


class Flux3Klein(Flux2Klein):
    family = "flux3"
    supports_flux2_only = False

    @staticmethod
    def _make_pipe(scheduler, tokenizer, loaded: dict, source):
        return Flux3Parts(scheduler, loaded["vae"], tokenizer, loaded.get("text_encoder"),
                          loaded.get("transformer"))

    @property
    def distilled(self) -> bool:
        return bool(self.source.distilled)

    # --- Encodage -------------------------------------------------------------

    def _embed(self, prompt: str, device):
        """États cachés empilés de Qwen3-VL pour un prompt : (1, jetons, 8 × 2560)."""
        import torch

        tok = self.pipe.tokenizer
        text = CHAT_TEMPLATE.format(prompt=prompt)
        real = len(tok(text, truncation=True, max_length=MAX_SEQUENCE_LENGTH)["input_ids"])
        padded = min(math.ceil(real / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_SEQUENCE_LENGTH)
        inputs = tok(text, return_tensors="pt", padding="max_length", padding_side="right",
                     truncation=True, max_length=padded)
        ids = inputs["input_ids"].to(device)
        mask = inputs["attention_mask"].to(device)
        # Le modèle voit aussi le remplissage : position 1 pour ces jetons, comme à
        # l'entraînement (transformers 4.57).
        positions = torch.arange(padded, device=device)[None].masked_fill(mask == 0, 1)
        out = self.pipe.text_encoder(input_ids=ids, attention_mask=mask, position_ids=positions,
                                     output_hidden_states=True, use_cache=False)
        stacked = torch.stack([out.hidden_states[k] for k in TEXT_ENCODER_LAYERS], dim=1)
        b, n, length, hidden = stacked.shape
        return stacked.permute(0, 2, 1, 3).reshape(b, length, n * hidden).to(torch.bfloat16)

    def encode(self, prompt: str, timings: StageTimings):
        """Embeddings du prompt ; pour le modèle « base », suivis de ceux du prompt vide
        (NEGATIVE_TOKENS jetons) qui servent au guidage."""
        import torch

        t0 = time.perf_counter()
        negative = not self.distilled
        key = cache_key(**self._model_tag, prompt=prompt, family="flux3", negative=negative,
                        max_sequence_length=MAX_SEQUENCE_LENGTH,
                        layers=list(TEXT_ENCODER_LAYERS))
        embeds = self.cache.get(key)
        timings.encode_cached = embeds is not None
        if embeds is None:
            if self.text_encoder_on_cpu:
                device = torch.device("cpu")
            else:
                self._ensure("text_encoder")
                device = self.device
            with torch.inference_mode():
                embeds = self._embed(prompt, device)
                if negative:
                    empty = self._embed("", device)
                    if empty.shape[1] != NEGATIVE_TOKENS:
                        raise RuntimeError(f"prompt vide : {empty.shape[1]} jetons")
                    embeds = torch.cat([embeds, empty], dim=1)
            self.cache.put(key, embeds)
        if self.text_encoder_on_cpu:
            timings.encode_s = time.perf_counter() - t0
            return embeds.to(torch.bfloat16)
        embeds = embeds.to(self.device, torch.bfloat16)
        self._sync()
        timings.encode_s = time.perf_counter() - t0
        return embeds

    # --- Débruitage -----------------------------------------------------------

    def _vae_tokens(self, pixels):
        """Image prétraitée (1, 3, H, W) dans [−1, 1] → jetons normalisés (1, n, 128)."""
        import torch

        vae = self.pipe.vae
        with torch.inference_mode():
            latents = vae.encode(pixels.to(self.device, vae.dtype)).latent_dist.mode()
        latents = patchify(latents)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
                         ).to(latents.device, latents.dtype)
        latents = (latents - mean) / std
        return latents, latents.flatten(2).transpose(1, 2)

    def _references(self, images, width: int | None = None, height: int | None = None):
        """Références : chacune ramenée sous 1 Mpx (grille de 16 px), encodée, placée sur
        l'axe l (−1, −2…). Une référence unique au cadrage de l'image produite (édition)
        est encodée exactement à sa taille, même au-delà de 1 Mpx, pour que ses jetons
        tombent sur ceux de l'image produite (voir `edit_framing`)."""
        import torch
        from diffusers.image_processor import VaeImageProcessor

        aligned = (width is not None and len(images) == 1
                   and edit_framing(images[0].size, width, height) is not None)
        tokens, ids = [], []
        for index, image in enumerate(images):
            if aligned:
                pixels = VaeImageProcessor.preprocess(
                    self.pipe.image_processor,
                    fit_to_output(image.convert("RGB"), width, height),
                    height=height, width=width)
            else:
                pixels, _ = self.pipe.image_processor.preprocess(image.convert("RGB"),
                                                                 resize_mode="crop")
            latents, packed = self._vae_tokens(pixels)
            tokens.append(packed)
            ids.append(image_ids(*latents.shape[-2:], l_coord=-(1 + index)))
        return (torch.cat(tokens, dim=1).to(torch.bfloat16),
                torch.cat(ids, dim=0).to(self.device))

    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings: StageTimings,
                progress=None, images=None, loras=None, identity=None, init_image=None,
                strength: float = 1.0):
        """Même contrat que `Flux2Klein.denoise` ; renvoie les latents du VAE."""
        import torch

        if identity is not None:
            raise flux2_only("Identité du visage")
        if width % 16 or height % 16:
            raise ValueError("largeur et hauteur : multiples de 16")
        t0 = time.perf_counter()
        if images and self.residency:
            self.residency.evict("text_encoder")
        self._ensure("transformer")
        self._apply_loras(loras)
        if images or init_image is not None:
            self._ensure("vae")
        if images and len(images) == 1 and edit_framing(images[0].size, width, height):
            # Référence d'édition : mise à la taille de l'image produite, jamais réduite
            # (réduite, elle ne tombe plus sur sa grille : sortie zoomée et décalée).
            images = [fit_to_output(images[0].convert("RGB"), width, height)]
        elif images:
            images = self._fit_references(images, width, height)
        self._check_vram(width, height, images)
        transformer = self.pipe.transformer
        dtype = torch.bfloat16
        embeds = embeds.to(self.device, dtype)
        negative = None
        if not self.distilled:
            embeds, negative = embeds[:, :-NEGATIVE_TOKENS], embeds[:, -NEGATIVE_TOKENS:]
        use_cfg = negative is not None and guidance > 1.0
        h, w = height // 16, width // 16
        generator = torch.Generator("cpu").manual_seed(seed)

        extra = {"img_ids": image_ids(h, w).to(self.device)}
        if images:
            cond, cond_ids = self._references(images, width, height)
            extra |= {"image_cond_hidden_states": cond.to(self.device),
                      "image_cond_ids": cond_ids}
        txt = text_ids(embeds.shape[1]).to(self.device)
        neg_txt = text_ids(negative.shape[1]).to(self.device) if use_cfg else None

        noise = torch.randn((1, LATENT_CHANNELS, h, w), generator=generator,
                            dtype=torch.float32).flatten(2).transpose(1, 2)
        levels = sigmas(steps, strength if init_image is not None else 1.0)
        if init_image is not None and strength < 1.0:
            if init_image.size != (width, height):
                raise ValueError(f"image de départ {init_image.size} ≠ {width}×{height}")
            from diffusers.image_processor import VaeImageProcessor

            # Prétraitement ordinaire (redimensionnement à la taille demandée) : celui de
            # FLUX 3 ne sert qu'aux références.
            pixels = VaeImageProcessor.preprocess(self.pipe.image_processor,
                                                  init_image.convert("RGB"), height=height,
                                                  width=width)
            _, clean = self._vae_tokens(pixels)
            latents = (1 - strength) * clean.float() + strength * noise.to(clean.device)
        else:
            latents = noise
        latents = latents.to(self.device, torch.float32)

        def velocity(sigma: float, nxt: float, context, ids):
            kwargs = {"target_timestep": torch.full((1,), nxt, device=self.device,
                                                    dtype=dtype)} \
                if transformer.config.flow_map else {}
            return transformer(hidden_states=latents.to(dtype), encoder_hidden_states=context,
                               txt_ids=ids, timestep=torch.full((1,), sigma, device=self.device,
                                                                dtype=dtype),
                               return_dict=False, **extra, **kwargs)[0].float()

        with torch.inference_mode():
            for i in range(steps):
                sigma, nxt = levels[i], levels[i + 1]
                v = velocity(sigma, nxt, embeds, txt)
                if use_cfg:
                    v_neg = velocity(sigma, nxt, negative, neg_txt)
                    v = v_neg + guidance * (v - v_neg)
                if progress is not None:
                    preview = None
                    if i + 1 < steps:
                        try:
                            preview = latent_preview(latents - sigma * v, width, height)
                        except Exception:  # un aperçu raté ne doit pas faire échouer l'étape
                            preview = None
                latents = latents + (nxt - sigma) * v
                if progress is not None:
                    progress((i + 1) / steps, preview)
            out = self._unpack(latents.to(dtype), h, w)
        self._sync()
        timings.denoise_s = time.perf_counter() - t0
        return out
