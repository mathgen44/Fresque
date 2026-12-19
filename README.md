# Fresque

**Local image generation with a node editor, tuned to your hardware.**

*[Version française](README.fr.md)*

Fresque runs FLUX.2 Klein and FLUX 3 Image Klein on your own PC. It is a lightweight alternative to ComfyUI:

- one app to start: no Python setup, no custom nodes to hunt down;
- a planner that picks the right format and memory layout for your graphics card.

You build workflows in a node editor in your browser. Fresque also does image editing, multi-subject composition, virtual try-on, LoRAs and face checks. Other machines on your network can join in and share the work.

![Node editor with a live preview of the image being generated](docs/images/editor-preview.png)

> The user interface is in French for now. The node names are translated in the
> [Nodes](#nodes) table below.

## Features

- **Node editor** in the browser (LiteGraph). Each node shows its status, the machine running it and its progress. Fresque also has tabs, undo/redo, workflows saved as JSON in `workflows/`, and drag-and-drop or paste of images.
- **Live preview** of the image while it is being denoised, shown in the **Débruitage** (denoise) node that produces it: with chained denoises, each one shows its own.
- **Image editing and references**: edit an image from an instruction (“the same scene in winter”), or combine up to 4 images in one prompt.
- **Batch processing**: put a series of photos in an *image batch* node and they are all edited the same way, one after another.
- **Live machine load**: CPU, RAM, GPU and VRAM of each machine, with a short history, updated while you generate.
- **Chained denoising**: generate several images, each with its own model and LoRAs, then pass them as references to another denoise that combines or edits them; the **Aperçu de l'image** (image preview) node shows the intermediate images without saving them.
- **FLUX 3 Image Klein**: denoising (text to image, editing, references) and upscale refinement; nodes that only work with FLUX.2 carry **(FLUX.2)** in their title.
- **Prompt enhancement** (FLUX 3 prompt upsampler): a short request, in French or English, is first rewritten into the detailed English caption FLUX 3 was trained on; for an edit, it looks at the reference images. Runs from llama.cpp GGUF files, quantized in NF4 (~7 GB of VRAM, freed before denoising).
- **Image format**: sizes ready for FLUX.2 and FLUX 3 Klein (square, landscape, portrait; 1:1 to 21:9), to connect to the Denoise node.
- **Multi-subject composition** and **virtual try-on**: ready-made nodes that number your images in the prompt for you.
- **FLUX 3 LoRA training**: pick an image folder, have the FLUX 3 prompt upsampler caption the images, tick the ones to keep, then train on your own GPU (transformer frozen in INT8, 8-bit AdamW); the LoRA lands in the LoRA (FLUX 3) node. On this PC or on another machine that joined the app, while the others keep generating; the LoRA comes back here. Also from the command line (`fresque train-lora`).
- **LoRA** support:
  - drop `.safetensors` files into `models/loras/`;
  - chain several with a strength from −4 to 4;
  - formats: ComfyUI / ai-toolkit, kohya and diffusers.
- **Face identity**: the generated person keeps the face of a reference photo as closely as possible, in other clothes and another pose. The face is guided during denoising, with no pasting.
- **Body shape**: the person keeps the shape of their body in a new pose, through a 3D body model (SAM 3D Body + MHR) fitted to their photo.
- **Face detail**: the face of the generated image is regenerated as a close-up and pasted back, for more detail and, with a reference face, a closer likeness.
- **Image to 3D** (TRELLIS.2, node editor and command line): a textured 3D model (GLB, PBR materials, normal map and ambient occlusion) from one image, in about 1.5 minutes and 3.5 GB of VRAM, with no compiled CUDA extension.
- **Upscaling** (×1.5, ×2, ×4): generate at a medium size, then enlarge with no blur and no invented patterns. An ESRGAN super-resolution network (e.g. 4x-UltraSharp) works tile by tile, with an optional low-denoise refinement by the model (FLUX.2 or FLUX 3); faces stay untouched.
- **Background removal** (BiRefNet, on the CPU): a real transparent PNG, for a generated image or a loaded photo (or a batch).
- **Face analysis** on the CPU (OpenCV YuNet + SFace): counts the faces and checks that the person in the result is the one in the reference.
- **Gallery**:
  - every image with its prompt, seed, model, references and LoRAs;
  - search;
  - “reuse parameters” rebuilds the graph (model, text encoder, LoRA…) and gives the same image again;
  - “retouch” makes the image a reference.
- **Automatic hardware planning**:
  - picks BF16, INT8, native FP8 or NF4 for each component;
  - chooses GPU, offload or CPU text encoding;
  - sizes the reference images to the free VRAM;
  - quantized weights are cached on disk, so later starts are fast.
- **Parallel encoding**: while the GPU denoises, the CPU encodes the next prompt.
- **Shared-PC mode**: when a game or another app needs the GPU, Fresque pauses and frees its VRAM, then resumes.
- **Multiple machines**: other PCs on the network can join as workers. The scheduler plans the whole queue and gives each job to the machine that will finish it first. Each machine can be switched on or off from the editor.
- **Updates from GitHub** in one click from the editor, for both the portable version and a git clone.
- **HTTP API** with OpenAPI docs at `/docs`.
- **MCP server** (`fresque mcp`): an AI agent such as Claude Code can generate images, sprites with transparency and 3D props, or run your saved workflows, and drop the files straight into a game project.

## Screenshots

| | |
|---|---|
| ![Batch processing](docs/images/editor-batch.png) **Batch processing**: three photos turned into watercolors with one prompt; the machine panel shows the GPU at work. | ![Virtual try-on](docs/images/editor-try-on.png) **Virtual try-on**: a person and a garment; the face check confirms it is the same person (0.95). |
| ![Multi-subject composition](docs/images/editor-composition.png) **Composition**: a woman and a dog, placed together in a new scene. | ![Gallery](docs/images/gallery.png) **Gallery**: every image with its parameters, ready to reuse or retouch. |

## Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10/11 or Linux | |
| GPU | NVIDIA, 8 GB VRAM, Turing (RTX 20) or newer, driver ≥ 580 | 16 GB VRAM, Ada / Blackwell (RTX 40 / 50) for native FP8 |
| RAM | 16 GB (Klein 4B) | 32 GB (Klein 9B with the encoder on the CPU) |
| Disk | ~20 GB for Klein 4B | +~20 GB for Klein 9B, plus the quantized cache |

Without an NVIDIA GPU, Fresque runs on the CPU, but that is very slow.

## Installation

### Windows, portable version (simplest)

1. Download `Fresque-<version>-windows-x64` from the [Releases](https://github.com/mathgen44/Fresque/releases) page and extract it anywhere (Windows 11 opens `.7z` files directly; otherwise use [7-Zip](https://www.7-zip.org/)).
2. Double-click **`Fresque.bat`**. The editor opens in your browser.

Everything is inside the folder, including Python and PyTorch: nothing is installed on the PC. To uninstall, delete the folder. The same build runs with or without an NVIDIA GPU.

### Windows, from the source code

1. Download or clone the repository:
   ```powershell
   git clone https://github.com/mathgen44/Fresque.git
   ```
2. **Double-click `fresque.bat`.**
3. Open **http://localhost:8420**.

On the first launch, `fresque.bat`:

- offers to install [uv](https://docs.astral.sh/uv/) if it is missing (uv manages Python and the dependencies);
- installs its own Python and dependencies in `.venv/` and never touches your system Python;
- picks the CUDA build of PyTorch if `nvidia-smi` is found, otherwise the CPU build (force one with `FRESQUE_TORCH=cu132` or `cpu`).

The default model, FLUX.2 Klein 4B, is downloaded from Hugging Face on the first generation (about 16 GB).

### Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/mathgen44/Fresque.git && cd Fresque
uv sync --extra cu132 --extra inference --extra quant --extra server --extra mesh3d   # NVIDIA GPU
# uv sync --extra cpu --extra inference --extra server --extra mesh3d                 # no NVIDIA GPU
uv run fresque serve
```

`uv run fresque hw` shows the hardware Fresque detected and warns if PyTorch does not match your GPU.

## Updating

When a new version is published on GitHub, a green **⬆ Fresque x.y.z** button appears at the top of the editor. Click it and confirm: Fresque stops, installs the update and starts again by itself; the page reloads when it is back. Generations in progress are interrupted.

- **Portable version**: only the Fresque code is downloaded (a few MB). The dependencies are synchronized with the new version, so PyTorch is downloaded again only when it changes. Your models, images, LoRAs, settings and workflows are kept; new example workflows are added without overwriting yours.
- **Git clone**: `git pull` on the `main` branch, then `uv run` installs the new dependencies at restart. The update is refused if you changed tracked files locally.
- One-click updates need Fresque to be started with `Fresque.bat` / `fresque.bat`. From a terminal: `fresque update` checks, `fresque update --apply` installs.
- The check contacts the GitHub API at most every 6 hours. To turn it off, set `update: {check: false}` in `config.local.yaml`.
- Other machines that joined as workers are updated separately.

## Models and LoRAs

The folders work like ComfyUI: drop a file in the right folder and it appears in the editor within 30 seconds.

```
models/
  diffusion_models/   e.g. flux-2-klein-9b-fp8.safetensors
  text_encoders/      e.g. qwen_3_8b_fp8mixed.safetensors
  vae/                optional (the FLUX.2 VAE is used by default)
  loras/              LoRA files, subfolders allowed
  upscale_models/     ESRGAN super-resolution networks (.pth, .safetensors)
  prompt_upsamplers/  FLUX 3 prompt upsampler (GGUF) and its vision (mmproj), optional
```

Fresque recognizes each file by its content:

- architecture and size (4B or 9B);
- BFL or diffusers layout;
- ComfyUI FP8 / NVFP4 / INT8 checkpoints (including `int8_convrot`), which are decompressed and quantized again to suit your GPU.

It also pairs the model with a compatible text encoder: preferably a text-only Qwen3 (e.g. `qwen_3_8b_fp8mixed`), unquantized if one is available. Qwen3-VL encoders (e.g. `qwen3vl_8b_int8_convrot`, meant for other models in ComfyUI) are only a last resort, loaded without their vision part, because FLUX.2 Klein was trained with text-only Qwen3. FLUX 3 Image Klein, on the contrary, only takes a Qwen3-VL encoder.

When several encoders fit (e.g. the same Qwen3 in BF16 and FP8), `fresque models` lists them all ("au choix aussi : …") and the editor's "Modèle" node offers a **text encoder** choice: "automatique" (default, the most faithful one) or any encoder compatible with the chosen model — the list follows the model, based on the text dimension and the family (Qwen3 for FLUX.2, Qwen3-VL for FLUX 3). Switching encoders only reloads the encoder, not the transformer; an incompatible encoder is refused on the node, with the list of those that fit. Older workflows stay in automatic mode. On the command line: `--text-encoder <name>`; through the API: the request's `text_encoder` field.

**GGUF text encoders** (llama.cpp): a Qwen3 or Qwen3-VL `.gguf` file dropped into `text_encoders/` is recognized like the others. Accepted formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 and F32; the others (Q2_K, Q3_K, IQ…) are listed as ignored by `fresque models`. Weights are decompressed on load, then quantized again to suit the GPU: a GGUF saves disk space, not VRAM, and a Q4 is slightly less accurate than a Q8 or FP8. It is mostly useful for encoders only available as GGUF (modified, "abliterated" versions…). A GGUF is never picked automatically over a `.safetensors`: choose it on the "Modèle" node. A Qwen3-VL GGUF only holds its text part, the only one used here. Test (FLUX 3, same seed): with `Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf`, the image is almost identical to the one from `qwen3vl_4b_int8_convrot`; the first switch to the GGUF encoder takes about 17 s. GGUF diffusion models are not supported, and diffusers repositories (e.g. Klein 4B downloaded from Hugging Face) keep their built-in encoder.

To use the models of an existing ComfyUI install without copying them, add their folder to `config.local.yaml`:

```yaml
models:
  extra_paths:
    - D:/ComfyUI/models
```

`fresque.bat models` lists the models and LoRAs it found. For each file it skips, it gives the reason (for example, a LoRA made for another base model).

**Supported:**

- FLUX.2 Klein 4B and 9B, with their Qwen3 text encoders;
- FLUX 3 Image Klein (base and distilled), with its Qwen3-VL 4B text encoder (see below);
- FLUX.2 Klein and FLUX 3 Image Klein LoRAs (LoKr is not supported).

**Model licenses:** FLUX.2 Klein 4B is released under Apache 2.0. Klein 9B is under a non-commercial license, FLUX 3 Image Klein under the FLUX Kommunity License. Check each model card on Hugging Face before using its images.

### FLUX 3 Image Klein

Fresque also runs **FLUX 3 Image Klein** (5.6 billion parameters, Black Forest Labs, October 2026) for **Débruitage** (denoise: text to image, editing and references) and the **Agrandissement refinement** (upscale). It needs two files:

- the model, in `diffusion_models/` (e.g. `flux3-image-klein-base-int8-convrot.safetensors` or `flux3-image-klein-int8-convrot.safetensors` from the `black-forest-labs/flux-3-image-klein-comfy` repository);
- its **Qwen3-VL 4B** text encoder, in `text_encoders/` (e.g. `qwen3vl_4b_int8_convrot.safetensors`, same repository). The Qwen3 encoders of FLUX.2 do not fit it.

The VAE is the FLUX.2 one, already there. Fresque recognizes the model by its weights and tells the two versions apart:

| Version | Denoise settings | Note |
|---|---|---|
| **distilled** (`flux3-image-klein-…`) | ~16 steps, guidance 1 | recommended: about 6 times faster |
| **base** (`flux3-image-klein-base-…`) | ~50 steps, guidance 3.5 | two passes per step (classifier-free guidance); mostly meant for LoRA training |

ComfyUI FP8, NVFP4, INT8 (`int8_convrot`) and mixed files are accepted: they are decompressed, then quantized again to suit your GPU (FP8 on an RTX 5070 Ti).

**LoRAs.** FLUX 3 LoRAs go through the **LoRA (FLUX 3)** node, FLUX.2 LoRAs through **LoRA (FLUX.2)**: each node only lists the LoRAs of its family, recognized from the file's layers. Files trained with ai-toolkit or saved by ComfyUI (original BFL layer names) and diffusers files are accepted. A LoRA used with a model of the other family is rejected at once with a clear message.

**FLUX.2 only.** Nodes whose title ends with **(FLUX.2)** only work with FLUX.2 Klein: **LoRA (FLUX.2)**, **Identité du visage** (face identity), **Morphologie** (body shape) and **Détail du visage** (face detail). With a FLUX 3 model they stop at once with a clear message. The other nodes (image format, multi-subject composition, virtual try-on, background removal, image to 3D…) work with both families.

Tests on an RTX 5070 Ti (transformer in FP8):

| Test | Distilled (`flux3-image-klein-int8-convrot`) | Base (`flux3-image-klein-base-nvfp4-bdb`) |
|---|---|---|
| Text to image, 768 × 768 | 7.5 s (16 steps, guidance 1) | 25 s (28 steps, guidance 3.5) |
| Editing with one reference image, 768 × 768 | — | 36 s (28 steps) |
| Portrait at 768 × 1024, then Agrandissement ×2 with refinement 0.25 → 1536 × 2048 | 8.6 s + 27 s (refinement in 6 steps) | 25 s + 69 s (refinement in 10 steps) |
| Text to image, 1024 × 768, without then with a LoRA (rank 128, 258 layers) | 9.8 s → 11.3 s | — |

The example workflow *FLUX 3 portrait agrandi* (distilled version) chains the portrait and the upscale.

#### Editing an image with FLUX 3 (pose, hair, outfit…)

Connect the image to a **référence** input of the **Débruitage** (denoise) node, a single reference, and describe the change. Recommended settings with the distilled model:

- **4 steps, guidance 1** (the Débruitage default). 16 steps, BFL's setting for text to image, adds almost nothing to an edit and takes 3.5 times longer.
- **taille de la référence** (reference size) ticked: the output keeps the framing of the starting image, under 1 MP. To keep its resolution (up to ~4 MP), untick it and enter its size: Fresque then encodes the reference at exactly that size. A 1440 × 1792 photo is edited in ~21 s (4 steps).
- **prompt**: an imperative instruction that names what changes and into what, then what stays. For example: *"Change her hair color to bright red. Keep her face, identity, expression, the background, the lighting and the framing exactly unchanged."* A more detailed instruction (50 to 150 words, like BFL's prompt upsampler writes: the exact pose, how the clothes fold…) makes pose changes follow the request more closely.
- **avoid**: starting from the image itself (partial denoise, img2img). Even at 0.95 the edit is no longer made: the pose and hair stay as in the original.

Measured on synthetic people (6 edits × 2 seeds: hair, pose, outfit). Identity is the SFace similarity to the starting face. Background is the SSIM of the image frame (18% of each edge).

| Setting | Identity | Background | Time |
|---|---|---|---|
| 4 steps | 0.881 | 0.921 | 7.3 s |
| 8 steps | 0.876 | 0.907 | 13.7 s |
| 16 steps | 0.893 | 0.905 | 25.8 s |
| 16 steps, with "Keep … exactly unchanged" | 0.895 | 0.913 | 23.6 s |
| Output 1440 × 1792 / 1600 × 1600: reference reduced to 1 MP (before) | 0.809 | 0.735 | 12.4 s |
| Same, reference at the output size (now) | 0.851 | 0.896 | 20.9 s |

Before this fix, the reference was reduced to 1 MP even when a larger output was requested. Its tokens no longer lined up with those of the output, and the person came out zoomed and shifted by 4 px on average (0.5 px now). Edits under 1 MP are unchanged, bit for bit.

Speed: dynamic FP8 (chosen by default) is a little faster than INT8 weight-only (6.6 s against 7.0 s of denoising), at the same quality. BF16 does not fit in 16 GB with a reference. torch.compile needs Triton, which is missing on Windows. NVFP4 needs another weight file. The gains NVIDIA reports (Cache-DiT, FP8 attention, CUDA Graphs) go through TensorRT-LLM, which Fresque does not use.

#### Prompt enhancement (FLUX 3 prompt upsampler)

FLUX 3 was trained on long, precise captions. Black Forest Labs' **prompt upsampler** ("pup", a Qwen3.5 9B with a vision tower) turns a short request into such a caption: it fills in what was left open (framing, light, materials, a few ordinary details) without changing what was asked. For an edit, it looks at the reference images and describes the image to produce. Fresque runs it from two llama.cpp GGUF files, without the official 18.8 GB BF16 model:

- the text model, architecture `qwen35` (e.g. `FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf`);
- its vision, a `mmproj` file (e.g. `mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf`), needed for edits only.

Put them in `models/prompt_upsamplers/`, or leave them in `text_encoders/` or `diffusion_models/`: `fresque models` lists them under "Enrichissement du prompt". Formats: those of the GGUF text encoders above.

**Use:** tick **enrichir le prompt** on the **Encodage du prompt** node (off by default). The mode is chosen automatically: editing (`i2i`) when the Denoise node has reference images, text to image (`t2i`) otherwise, with the output aspect ratio given to the upsampler. The rewritten prompt is shown in the node, saved in the image metadata (`enhanced_prompt`, next to the original `prompt`), shown and copyable in the gallery; "reuse parameters" ticks the option again (greedy decoding: the same request gives the same rewrite). Command line: `--enrichir`; API: `"enhance_prompt": true`; MCP: `enhance_prompt` on `generate_image`.

**How it runs:** BFL's settings (`src/flux3/pup.py`): their system prompts (`system_prompts.json`, included), greedy decoding, `enable_thinking=False`, at most 3,584 tokens, presence penalty 1.5 in text to image; references reduced to 1 MP (one), 724² (two) or 512² (more), multiples of 32. The upsampler is quantized in NF4 (cached in `cache/quantized`, 6.6 GB), FLUX gives back its VRAM before it runs, and it goes back to RAM right after: FLUX 3 then has the whole card. It is freed from RAM after 10 minutes without use. A series of images with the same prompt only rewrites it once.

The conversion reverses llama.cpp's (`conversion/qwen.py`): zero-centered RMS norms (llama.cpp adds 1), `ssm_a` = −exp(A_log), the value heads of the gated delta net put back in grouped order, the Conv3d patch of the vision rebuilt from its two halves. A unit test checks it on a miniature Qwen3.5 (same weights, same outputs).

Measured on an RTX 5070 Ti (16 GB), Q8_0 GGUF + F16 mmproj, NF4 text model, FLUX 3 Image Klein int8-convrot, 16 steps:

| | |
|---|---|
| First load (GGUF conversion + NF4 cache written) | 76 s |
| Later loads (from `cache/quantized`, 6.6 GB) | ~30 s |
| Rewrite (176 to 345 tokens, ~20 tokens/s) | 10 to 22 s |
| pup VRAM (NF4 text, bf16 vision) | 6.7 GB, peak 7.1 GB |
| Whole card peak during a generation | 10.5 GB (FLUX is released before the pup loads) |

The pup's token table (~1.9 GB) stays in RAM: one lookup per token costs almost nothing there, and the pup then fits on an 8 GB card (RTX 3070: 6.4 GB peak while captioning images).

| Test | Encode without / with | Generated tokens |
|---|---|---|
| t2i 1024², "un phare sous l'orage" (pup loading included) | 0.4 s / 47.5 s | 281 |
| t2i 1024², a baker in front of her shop | — / 24.6 s | 345 |
| i2i 1024×768, "neige, nuit, guirlandes" | — / 19.4 s | 273 |
| i2i 1024×768, "remplace la voiture par un vélo bleu" | — / 17.1 s | 233 |

Denoising time does not change. Without enhancement the lighthouse came out in calm weather; with it the caption starts "Full-color outdoor photograph, square composition, showing a lighthouse beneath a storm at night…" and the image has the storm and lightning. Edits follow the request more faithfully (colored garlands, a blue bicycle in place of the car).

## Using the editor

Right-click the canvas to add a node. Drag an output onto an input of the same color to connect them. Releasing a link on empty space (dragged from an output or an input) opens the list of compatible nodes: the one you pick is created there and connected. **▶ Lancer** (Ctrl+Enter) runs the workflow. Double-click an image to open it full size.

**Launch queue.** As in ComfyUI, you can click **▶ Lancer** again while a generation runs: each click queues a launch with the graph as it is at that moment (prompt, seed, settings are frozen), and launches run one after another. The **×** field next to the button queues several launches per click. The **Exécution** panel lists the launch in progress and those waiting; **×** on a line removes a waiting launch (or stops the one in progress), **Vider la file** removes every waiting launch. **■ Arrêter** stops the launch in progress: its images still waiting are dropped, the one being generated stops at its next step (usually under a second), images already finished are kept, and the queue moves on to the next launch.

The **graine à chaque lancement** setting of the *Débruitage* node controls the seed from one launch to the next (like ComfyUI's *control after generate*): **aléatoire** draws a new seed before each launch (the seed shown is the one used), **+1** / **-1** launch with the seed shown then change it for the next launch, **fixe** leaves it alone. Workflows saved with the old *graine aléatoire* checkbox are converted when opened.

The basic chain is:

**Modèle → (LoRA) → Encodage du prompt → Débruitage → Décodage VAE → Enregistrer l'image**

Examples in `workflows/` (open them with **Ouvrir…**):

- *Exemple simple*: text to image.
- *Retouche par lot* (batch retouch): the same instruction applied to every photo of a batch.
- *Essayage virtuel* (virtual try-on): a person, one or two garments, a face check.
- *Composition multi-sujets*: up to four subjects in a new scene.
- *Objet 3D*: text → image → textured 3D model (GLB), ready to run.
- *Objet 3D deux vues* (two views): choose a front photo of an object; Fresque generates its back view, then builds the 3D model from both.
- *Assemblage de deux générations* (combining two generations): a cat (Klein 4B) and a hat (Klein 9B + LoRA), shown in two **Aperçu de l'image** (image preview) nodes, then combined by a third denoise (Klein 9B) at a 4:3 **Format d'image** (image format).
- *FLUX 3 portrait agrandi* (FLUX 3 upscaled portrait): a portrait generated by FLUX 3 Image Klein, then enlarged ×2 with a refinement by the same model (distilled `flux3-image-klein-int8-convrot`; change it if your FLUX 3 file has another name).

To add an image: click **Envoyer une image…** on a *Charger une image* node, drop a file on the canvas, paste with Ctrl+V, or drag a thumbnail from the recent images.

Images are saved to `outputs/<date>/<prefix>_<time>_g<seed>_<id>.png`, with all their parameters in the PNG metadata.

### Nodes

| Node (UI) | English | Purpose |
|---|---|---|
| Modèle | Load model | Picks the model (FLUX.2 Klein 4B / 9B or FLUX 3 Image Klein, file or Hugging Face) |
| LoRA (FLUX.2) | LoRA | Adds a FLUX.2 LoRA with a strength (−4 … 4); chain several |
| LoRA (FLUX 3) | LoRAFlux3 | Same for a FLUX 3 Image Klein LoRA |
| Charger une image | Load image | An image to use as a reference |
| Lot d'images | Image batch | Several images; the generation is repeated for each one |
| Encodage du prompt | Encode prompt | Text prompt; optional **enrichir le prompt** (FLUX 3 prompt upsampler, see below), whose rewritten prompt is shown in the node |
| Composition multi-sujets | Multi-subject composition | 1–4 subjects + scene description |
| Essayage virtuel | Virtual try-on | Person + 1–2 garments, as images or only described, + instructions |
| Format d'image | Image format | Width and height ready for Klein (1:1, 5:4, 4:3, 3:2, 16:9, 2:1, 21:9, landscape or portrait; ~1, ~0.5 or ~2 MP) |
| Débruitage | Denoise | Size (set, or connected to an image format), steps, guidance, seed, up to 4 references; shows the live preview of its image (the last one stays until the next run) |
| Décodage VAE | Decode | Latents → image |
| Identité du visage (FLUX.2) | Face identity | Face of a photo kept during denoising (close-up + guidance), adjustable strength |
| Détail du visage (FLUX.2) | Face detail | Face regenerated as a close-up, optional reference face |
| Agrandissement | Upscale | Generated or loaded image enlarged ×1.5, ×2 or ×4 (super-resolution, optional refinement) |
| Supprimer l'arrière-plan | Remove background | Generated or loaded image → transparent PNG |
| Analyse des visages | Face analysis | Face count and similarity to a reference |
| Aperçu de l'image | Preview image | Shows the image of a step without saving it, and passes it on |
| Enregistrer l'image | Save image | Writes the PNG and shows the saved image |

**Virtual try-on or Denoise with references?** Both send the same images to the model. The try-on node also writes the prompt for you: it numbers the images (“the person from image 1 wearing the jacket from image 2”) and asks to keep the face, pose and background. A garment can come from an image, copied exactly, or only from its description when no image is connected; only the person is required. With a plain Débruitage node, you write that prompt yourself.

### Successive passes

A **référence** (reference) input also accepts the *image* output of a **Décodage VAE** node: the generated image then becomes the reference of a second generation (refine it, change the style, chain several edits).

- Processing goes **one image after another, end to end**: the first image goes through every step before the second one starts. For example, a **Lot d'images** (image batch) connected to **Supprimer l'arrière-plan** (remove background), then to **Débruitage** (denoise), chains cut-out, generation, then the next image. With 2 images in the first pass and 1 in the second, you get 2 final images.
- The first pass's images are **not saved** in `outputs/`. They show as a preview in the node that produces them (for example **Supprimer l'arrière-plan**), and the temporary file used by the next pass is deleted at the end. To keep them, also connect that node to an **Enregistrer l'image** (save image) node: they are generated only once.
- A generation can take **several generated images** (up to 4 references): it waits until they are all ready. Each combination is generated once: 2 images from one pass and 2 from another give 4 combined images. A generated image does not go with a **Lot d'images** (image batch) node in the same generation: connect the batch to the first pass instead.
- Each pass keeps **its own model and LoRAs**: several **Modèle** nodes can live in one graph (for example Klein 4B for a quick draft, Klein 9B with a LoRA afterwards). The worker switches models between steps when needed (a few tens of seconds per switch).

**Example: combining two generations.** Two *Modèle → Encodage → Débruitage → Décodage VAE* chains each produce an image (a cat, a hat). Their *image* outputs go to the **référence 1** and **référence 2** inputs of a third **Débruitage**, whose prompt cites them (“the cat from image 1 wearing the hat from image 2”). Only the final image goes through **Enregistrer l'image**. See the *Assemblage de deux générations* workflow.

### Image preview

The **Aperçu de l'image** (image preview) node shows the image connected to it (output of a **Décodage VAE**, of a retouch…) without saving it to `outputs/` or the gallery. Its output passes the same image on (reference of another denoise, retouch, save).

- It never generates an image twice: when it shows the image of a pass, or a step of a generation before its retouch (for example before an **Agrandissement**/upscale), it takes it from the generation that already produces it.
- Alone at the end of a chain, it runs the generation without saving anything: handy to try a prompt.

### Image format

The **Format d'image** (image format) node gives a width and a height ready for FLUX.2 Klein: multiples of 16, in common proportions (1:1, 5:4, 4:3, 3:2, 16:9, 2:1, 21:9), landscape or portrait (3:4, 2:3, 9:16…). Three sizes: **~1 MP** (recommended, the model's training size, e.g. 1360 × 768 at 16:9), **~0.5 MP** (about twice as fast) and **~2 MP** (more detail, slower). The chosen size is shown under the settings.

Connect its **largeur** (width) and **hauteur** (height) outputs to the inputs of the same name on a **Débruitage** node: its width and height fields are then greyed out, and the connected size also overrides the *taille de la référence* (reference size) option. One format node can feed several denoise nodes.

### Editing an image above 1 MP (FLUX.2 Klein)

To edit a photo (hair, outfit, pose…) while keeping a resolution above 1 MP, connect it alone to a **référence** (reference) input of the **Débruitage** node, untick *taille de la référence* (reference size) and enter a size with the same proportions (e.g. 1440 × 1792). The FLUX.2 pipeline always scales its references down to 1 MP, so the model used to recompose the background and shift the person. Fresque now encodes this reference at exactly the output size, as for FLUX 3, when there is enough free VRAM. Otherwise the reference stays at 1 MP: spilling into shared memory would make denoising 3 to 25 times slower. Several references, a different framing or an output under 1 MP are unchanged.

Measured on two synthetic people, 3 edits (hair, outfit, pose), RTX 5070 Ti 16 GB, 4 steps. Identity is the SFace similarity with the original face, background is the SSIM outside the person, offset is the shift of the face centre.

| 1440 × 1792 output | Identity | Background | Offset | Denoising |
|---|---|---|---|---|
| Klein 4B, reference scaled to 1 MP (before) | 0.904 | 0.622 | 10.6 px | 7.7 s |
| Klein 4B, reference at the output size (now) | 0.931 | 0.959 | 4.1 px | 12.5 s |
| Klein 9B (NF4), reference scaled to 1 MP | 0.914 | 0.720 | 4.4 px | ~19 s |
| Klein 9B (NF4), reference at the output size | 0.944 | 0.970 | 2.6 px | ~30 s |

The room needed depends on the transformer format. In NF4 (the automatic choice for Klein 9B on a 16 GB card), denoising reserves about 35% less VRAM per token than in FP8: Klein 9B in NF4 aligns the reference up to 1440 × 1792 (12.1 GB peak, no spilling). In FP8, Klein 9B does not fit at that size (at 1152 × 1440: 16.7 GB peak, 69 s of denoising against 5.5 s without a reference), so Fresque keeps the reference at 1 MP. To get the fix in that case, free some VRAM (other applications) or choose a smaller output.

| VRAM reserved by denoising (RTX 5070 Ti, 0 to 2 references, 1 to 2.6 MP) | Measured | Estimated before | Estimated now |
|---|---|---|---|
| Klein 4B or 9B, FP8 transformer | 141 to 164 bytes per token and per unit of width | 149 | 149 |
| Klein 4B or 9B, NF4 transformer | 71 to 99 | 149 | 102 |
| Example: Klein 9B NF4, 1440 × 1792 + aligned reference | 7.2 GB | 12.2 GB (wrongly refused) | 8.6 GB (accepted) |

### Face identity

To make the generated person keep the face of a photo, in other clothes and another pose, place the **Identité du visage** (face identity) node between **Encodage du prompt** (prompt encoding) and **Débruitage** (denoise), and connect the person's photo to it (input **visage de référence**, reference face). It works during generation, with no pasting:

1. **Close-up**: in a full-body photo the face is only a few hundred pixels. A square close-up of that face is therefore added to the denoise references, and the prompt mentions it ("Image N is a close-up of the same person's face"). It takes one of the 4 reference slots.
2. **Guidance by estimation**: at each step, the model estimates the final image. The node finds the face in it, decodes only that area, and compares it with the reference face (SFace, replayed in PyTorch to get its gradient). It then nudges the latents slightly toward that identity. The large model is never differentiated. The pose, clothes and setting stay those of the generation.

The reference face can also be an image produced by another step, for example a photo (or a **Lot d'images** batch) passed through **Supprimer l'arrière-plan** (remove background). The same cut-out image can then be both the **Débruitage** reference and the reference face: each photo is cut out, then used for both. The same goes for the reference face of **Analyse des visages** (face analysis) and **Détail du visage** (face detail).

Settings: **force du guidage** (guidance strength; 6 by default, 0 for the close-up only) and **gros plan du visage** (face close-up). The node works with LoRAs, including refcontrol_depth.

Tests on Klein 9B (synthetic full-body people, new clothes and new pose, 4 seeds, SFace likeness with the photo):

| | Woman | Man |
|---|---|---|
| Reference only | 0.63 | 0.61 |
| + close-up | 0.77 | 0.68 |
| + close-up + guidance (strength 6) | 0.84 | 0.76 |

Cost: about 2 s more per image, with no extra VRAM. Note: the head tends to turn a little more toward the camera, as in the reference photo. Lower the strength or turn off the close-up if the head pose matters more than the likeness.

### Face detail

In a full-body image the face covers only a few hundred pixels, so its features lack detail and the likeness to the reference suffers. The **Détail du visage** (face detail) node fixes that:

1. It cuts out the face of the generated image, with a margin, and enlarges it (768 px).
2. It regenerates this close-up, keeping its framing, pose, expression and lighting. With a **reference face**, it takes on that person's features. The reference is first cropped to its face; its pose does not matter, because its face is never pasted.
3. It aligns the result with the original face using 5 points (eyes, nose, mouth corners). The model often frames the face a little larger, and this compensates the scale, position and rotation. It then matches the colors and pastes the face back. The soft edge stays inside the face and fades out where the two images differ (a lock of hair, an outline): no blur or "ghost" around it. The original hair stays in place.
4. It **analyzes each attempt** (setting **essais**, attempts, 2 by default, a different seed each time):
   - the 5 points of the regenerated face are compared with the original ones, and a distorted face (features moved by more than 8 % of the eye distance) is discarded;
   - the likeness of the pasted face is measured (SFace) against the reference, or, without a reference, against the original face;
   - the best attempt is kept. If it does not look more like the reference than the starting image, the image stays **unchanged**. The worker log shows the decision.

Place it between **Décodage VAE** and, if present, the background removal and face analysis. Settings: steps, attempts, margin around the face, extra instructions, and **appliquer les LoRA** (apply the LoRAs; off by default, because a control LoRA such as a depth one would get in the way of the close-up).

To compare, also connect an **Enregistrer l'image** (save image) node directly to **Décodage VAE**: the image before retouching is saved by the same generation, without running it again.

Test on Klein 9B (full-body person, 1024×1280, one reference already well rendered, about 0.88): over 4 seeds, the likeness gained 0.004 to 0.011 twice, and the image was kept as is the other two times. Count about 5 s per attempt. The gain is larger when the starting face looks less alike. When no face is found, the image passes through unchanged.

### Body shape

The **Morphologie** (body shape) node makes the generated person keep **the shape of their body** (build, proportions, height) in a new pose and new clothes. It goes through a 3D body model rather than a plain depth map of the pose photo, which would bring in someone else's body.

1. The **personne** (person) body is estimated in 3D (Meta's SAM 3D Body and MHR body model, built into Fresque).
2. That shape is **fitted to the silhouette**: the person is cut out, then only the shape and scale parameters are corrected so the 3D body fills the outline of the photo. SAM 3D Body tends to make round bodies slimmer; this step corrects that.
3. The pose is read from the **pose** photo (optional), then the person's body is put into that pose. Without a pose photo, a quick draft (a few steps) is first generated from the prompt and used as the pose.
4. The body is rendered as a depth map, and the final generation uses the **refcontrol_depth** LoRA: the map is image 1, the person's photo image 2.

Place it between **Encodage du prompt** (or **Identité du visage**) and **Débruitage**. In the prompt the person is **image 2**: write for example "the person from image 2". The node takes 2 of the 4 reference slots.

Settings:

- **force** (strength): strength of the depth LoRA (1 by default);
- **ajustement** (fit): strength of the silhouette fit (0.3 by default, 0 for the raw estimate). Above 0.3, round bodies gain nothing more and tend to come out too round; for a slim person, 0 works as well;
- **esquisse** (draft): number of draft steps, without a pose photo.

With "taille de la référence" (reference size), the image takes the size of the pose photo.

Required files:

- the **SAM 3D Body** checkpoint (`sam-3d-body-dinov3.ckpt`, 2.1 GB), available on request from the Hugging Face page [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3). Put it in `models/body/`, or leave it in the `detection/` folder of a ComfyUI install listed in `models.extra_paths`;
- the Klein 9B **refcontrol_depth** LoRA, in `models/loras/`;
- the MHR body model files (about 700 MB once unpacked), downloaded from GitHub on first use into `models/body/mhr/`.

The model takes about 2.2 GB of VRAM; estimation takes 0.1 s and the fit about 3 s per person (cached while the photo does not change). Cutting out the person uses the same BiRefNet model as **Supprimer l'arrière-plan**, loaded only once.

Tests on Klein 9B (synthetic people, round and slim builds, standing and sitting):

- the pose of the map is followed exactly, with no trace of the pose photo's body in the result;
- the silhouette fit makes round bodies clearly more faithful than the raw estimate;
- a generation guided by the person's photo alone sometimes keeps their build as well or better, but without control of the pose.
- a **force** of 0.6 instead of 1 changes almost nothing;
- without a pose photo (pose taken from a draft), the round build is kept best: the draft already starts from the person's photo.

### Upscaling

The **Agrandissement** (upscale) node enlarges an image without degrading it. The idea: generate at a medium size (~1024 px, Klein's native resolution), then enlarge. Connect the output of a **Décodage VAE** node or of a retouch (**Détail du visage**), or a **loaded image** (or a **Lot d'images** batch) to enlarge existing images without generating anything.

Settings:

- **facteur** (factor): ×1.5, ×2 or ×4;
- **réseau** (network): the super-resolution network; "auto" picks 4x-UltraSharp if present, then RealESRGAN_x4plus, then the first one found;
- **raffinage** (refinement): 0 (default) = super-resolution only. From 0.15 to 0.3, each 1024 px tile goes through Klein again as a low-denoise img2img, with a neutral prompt (plus the **consignes**, instructions), for more natural textures. Above that, details may change;
- **protéger les visages** (protect faces): during refinement, faces keep the super-resolution result, untouched.

How it works:

1. The ESRGAN network (×4) rebuilds the details in 512 px tiles, each computed with 24 px of context that is cropped afterwards: no visible seam. The image is then brought to the requested factor (Lanczos). The network only refines what is there: nothing is invented.
2. The optional refinement cuts the image into 1024 px tiles overlapping by 192 px, blended together. Only the high frequencies of the refinement are kept: colors and shapes stay those of step 1, with no drift from one tile to the next. For a loaded image, connect a **Modèle** node to the "modèle" input (otherwise Klein 4B); a generated image is refined by its own model. LoRAs are not applied.

Measurements (RTX 5070 Ti, Klein 9B fp8 loaded, 1024 px portrait):

| Setting | Time | Result |
|---|---|---|
| ×2, 4x-UltraSharp | 3 s | sharpest and most faithful: pores, wrinkles, knit stitches; blurry background text left blurry |
| ×2, RealESRGAN_x4plus | 5 s | smoothed skin, "painted" look |
| ×2, UltraSharp + refinement 0.25 | 33 s (9 tiles) | softer knit, unchanged face, slightly less faithful |
| ×4, 4x-UltraSharp | 3 s | 4096 px |
| ×4, UltraSharp + refinement 0.25 | 91 s (25 tiles) | 15.2 GB VRAM peak for the whole card |

Networks go into `models/upscale_models/` (or the `upscale_models/` folder of a ComfyUI install added to `extra_paths`); Fresque downloads none. Both the original ESRGAN and the BasicSR / Real-ESRGAN layouts are read, as `.pth` or `.safetensors`. The RRDBNet network is rewritten in plain PyTorch (`src/fresque/upscale.py`). Check the license of the network you use:

- RealESRGAN_x4plus: BSD-3-Clause (commercial use allowed);
- 4x-UltraSharp: CC BY-NC-SA 4.0 (no commercial use);
- 4x_Nickelback: GPL-3.0.

### Background removal

The **Supprimer l'arrière-plan** (remove background) node cuts out the subject: the result is a PNG with a transparent background and a soft edge (hair).

- Connect the output of a **Décodage VAE** node to cut out the generated image, or a **loaded image** (or a **Lot d'images** batch) to cut out photos without generating anything.
- The BiRefNet lite model (MIT license, ~215 MB) is downloaded on first use into `models/background/`. It runs on the CPU, about 5 s per image, and takes no VRAM away from generation.
- A cut-out image can be the reference of another generation: its transparency is replaced by white there.

### Face analysis

The node checks the **generated** image, not a loaded photo:

1. Connect its **image produite** (generated image) input to the *image* output of **Décodage VAE**, and its output to **Enregistrer l'image**. The image passes through unchanged.
2. Optional: connect a photo (**Charger une image** or **Lot d'images**) to **visage de référence** (reference face).

The result shows in the node: the number of faces and, with a reference, a similarity score from 0 to 1 (SFace similarity).

- **Above 0.36** (the threshold published with SFace): probably the same person.
- **Above 0.5**: good likeness.
- Two different photos of the same person usually score **0.4 to 0.7**. A score of 1 only happens for an identical image.
- A result between 0.53 and 0.59 is therefore good. The virtual try-on screenshot reaches 0.95 because the face there is almost copied from the photo.

### Batch processing

Add a **Lot d'images** (image batch) node and connect it where you would connect a single image: a reference of the Débruitage node, a subject, the person of a try-on, or the reference face of the face analysis.

- Add photos with **Ajouter des images…** (several at once) or drop files on the node. The **×** on a thumbnail removes it.
- Each photo gets its own job, with the same prompt and seed, so the whole series is edited the same way. With “taille de la référence”, each result keeps the framing of its own photo.
- If the face analysis uses the batch as its reference, each result is compared with its own photo.
- The node shows how many photos are done. One batch per chain, at most 1000 images per run.

### LoRAs

1. Put the file in `models/loras/`.
2. Add a **LoRA (FLUX.2)** or **LoRA (FLUX 3)** node, matching the model, between **Modèle** and the encoding node.
3. Pick the file (the first LoRA found is selected) and set the strength. The list fills in once the machine has loaded its model, a few seconds after startup, with no need to reload the page. After adding or removing a file while Fresque is running, click **⟳ Modèles et LoRA** at the top of the Machines panel.

A strength of 0 turns the LoRA off without removing the node.

The LoRA is applied on the fly, without changing the model weights:

- it works with every quantized format, and also when VRAM runs short and the model is loaded block by block;
- changing the LoRA or its strength costs no reload;
- a later image without the LoRA is the same as the original model's, pixel for pixel.

A LoRA made for another base model (4B vs 9B, FLUX.2 vs FLUX 3) is rejected with a clear error.

### Training a LoRA (FLUX 3 Image Klein)

The **Entraîner un LoRA** (Train a LoRA) button in the toolbar trains a FLUX 3 LoRA on your own pictures, on your own GPU, with nothing else to install.

1. **New project**: give it a name (the LoRA's name) and pick the image folder with **Parcourir…** (Browse; subfolders included). A caption already next to an image (`photo.txt`, as for kohya and ai-toolkit) is kept.
2. **Describe the images**: the FLUX 3 prompt upsampler (pup, the model used for prompt enhancement, with its `mmproj-…gguf` vision tower) writes a detailed English caption for each image, in the style of the captions FLUX 3 was trained on (~12 s per image). Captions appear as they are written and can be edited by hand.
3. **Tick** the images to keep: a click on a thumbnail ticks or unticks it, a double-click opens it full size. A size shown in orange flags an image smaller than the chosen resolution.
4. **Trigger word** (e.g. `zorblin`): put at the start of every caption; write it in your prompts to call the LoRA.
5. **Captions**:
   - **mode sujet** (subject mode, default, for a character or an object): the pup describes the pose, scene, lighting and framing, but not the subject's appearance, which it names with the trigger word. The LoRA then ties the appearance to that word. Without a trigger word, captions are complete;
   - **complètes** (complete, for a style or a mood): everything is described.
6. Pick a **preset**, then **Lancer l'entraînement** (Start training; images without a caption are described first).

| Preset | Resolution | Steps | Rank | Time on an RTX 5070 Ti |
|---|---|---|---|---|
| Rapide (fast) | 512 px | 1000 | 16 | ~13 min |
| **Équilibré** (balanced, default) | 768 px | 1500 | 32 | ~43 min |
| Qualité (quality) | 1024 px | 2000 | 32 | ~1 h 30 |

**Advanced settings** give the resolution, number of steps, rank, learning rate (1e-4), how often to make samples and checkpoints, the seed and the sample prompts.

While training, the page shows the loss, speed, time left, peak VRAM and **samples** (before training, then every 250 steps). Generation is suspended: the workers pause and give back their VRAM, then resume at the end. **Arrêter** (Stop) stops cleanly, with a resume checkpoint and the LoRA as it stands; starting again resumes where it stopped (unless "repartir de zéro", start over, is ticked).

The finished LoRA is saved as `models/loras/<name>.safetensors` in the ai-toolkit format (BFL layer names), readable by Fresque and ComfyUI. It shows up at once in the **LoRA (FLUX 3)** node and works with both FLUX 3 versions, distilled and base.

What you need:

- the FLUX 3 Image Klein **base** model (not distilled: BFL recommends it for LoRA training), for example `flux3-image-klein-base-int8-convrot.safetensors` from [black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy), in `models/diffusion_models/`;
- the FLUX 3 pup and its vision tower, for the captions (see *Prompt enhancement*);
- 10 to 30 varied images of one subject or one style.

How it fits in 16 GB:

- images are resized and center-cropped into **aspect-ratio buckets** (1:2.5 portrait to 2.5:1 landscape, sides multiple of 16, area close to the chosen resolution squared);
- images (VAE) and captions (Qwen3-VL encoder) are encoded **once** and cached in `training/<name>/cache/`; the encoder and the VAE then leave VRAM;
- the transformer is frozen in **INT8** (gradients flow through it; native FP8 has no derivative in PyTorch); the LoRA is kept in FP32 and computed in BF16, with **gradient checkpointing** and **8-bit AdamW** (bitsandbytes);
- the model's flow-matching objective, with its noise-schedule shift (6.93); 5% of the steps without a caption, to keep classifier-free guidance working.

Measured on an RTX 5070 Ti (16 GB), 15 images, 768 px, rank 32:

- captions: 16 images in 3 min (pup in NF4);
- training: 1500 steps in 43 min in all, i.e. 1.47 s per step (cache preparation, loading and 7 rounds of samples included);
- peak VRAM: 7.1 GB allocated by PyTorch (~10.4 GB used on the card), peak RAM: 18 GB;
- at 512 px: 0.63 s per step (6.7 GB); at 1024 px: 2.55 s per step (8.0 GB).

On an 8 GB card (RTX 3070, Linux): at 512 px, 4.6 s per step, 7.0 GB peak on the card ("rapide" preset: ~1 h 15); 768 px barely fits (7.9 GB out of 8), with no margin.

**Training on another machine.** A machine that joined the app (`fresque worker --coordinator …`, see [Several machines](#several-machines)) shows up in the **Entraîner sur** (train on) list of the page. The images, picked on this PC or in a folder of the other machine (**Dossier des images, sur** in the new-project form; that folder is copied into the project for thumbnails and captions, and the training there uses the originals), are sent to it; it runs the same `fresque train-lora`, and progress, loss, captions and samples show here as for a local training. The finished LoRA comes back by itself into `models/loras/` of this PC. Only the workers of the training machine pause: the other machines keep generating. A training started on the PC itself likewise only pauses the PC's workers. If the other machine lacks a model needed for training (FLUX 3 "base", Qwen3-VL encoder, pup and its vision), the page and the Machines panel say so and offer to copy it from this PC.

The main PC can be closed or turned off during such a training: the other machine keeps training, keeps the progress, captions, samples and LoRA, and sends them as soon as Fresque runs again on the PC (the PC keeps the job and its transfer tokens in `training/_distants.json`, valid 7 days). Likewise, restarting Fresque on the other machine (update, `systemctl restart fresque`) does not stop the training: it picks the job up again on start. Captions are written on both sides as they come.

Measured from an RTX 5070 Ti PC driving an RTX 3070 machine (16 synthetic images from a folder of the other machine, 2 captioned there by the pup, 512 px, rank 16, 40 steps): 1.41 s per step, 6.9 GB peak, about 4 minutes in all with the pup loading and 3 rounds of samples; meanwhile the PC generated 183 images (512 px, 4 steps), none went to the training machine, and the LoRA came back identical (same SHA-256).

![Without and with the test LoRA, distilled model](docs/images/lora-flux3-comparaison.jpg)

Test on 15 synthetic images of an invented plush toy ("zorblin"), distilled model, 16 steps, same seed: without the LoRA, FLUX 3 does not know the name; with it (subject mode), it draws the creature (single eye, orange antlers, yellow zigzag) in scenes it has never seen, even two of them at once. With complete captions, the same training only kept the general look (color, zigzag), often with two eyes: hence subject mode by default.

The same steps from the command line:

```powershell
fresque.bat train-lora D:\images\my_mascot --nom my_mascot --declencheur zorblin
```

Options: `--descriptions sujet|detail` (subject mode or complete captions), `--preset rapide|equilibre|qualite`, `--pas` (steps), `--rang` (rank), `--resolution 512|768|1024`, `--lr`, `--echantillons N` (samples every N steps), `--action caption|train` (describe only, or train only), `--redecrire` (describe again), `--recommencer` (start over), `--racine` (projects folder), `--sortie` (LoRA folder). Running the same command again resumes an interrupted training. If the application is running, the workers of this machine pause meanwhile (the other machines keep generating); the **Entraîner un LoRA** page also follows a training started this way.

## Image to 3D

In the editor, the **Image vers 3D** (image to 3D) node turns an image into a textured 3D model, and **Enregistrer le modèle 3D** (save 3D model) launches it and shows the result:

```
Charger une image ──▶ Image vers 3D ──▶ Enregistrer le modèle 3D
Décodage VAE ───────┘   (or any retouch node, or an image batch)
```

- the input is a generated image (output of **Décodage VAE** or a retouch node), a loaded image, or an **image batch** (one model per image). A generated image that is also saved with **Enregistrer l'image** is generated once;
- settings: seed, resolution (1024, or 1536 for a finer shape), face count after simplification, texture size (1024, 2048 or 4096), **relief** (on by default, see below);
- the save node shows the cut-out image; **double-click** it to open the 3D viewer: drag to rotate, right-click to pan, wheel to zoom, double-click to reframe, plain gray view without texture, relief on or off, **Download GLB** button. The viewer is built into the editor (WebGL2, no library);
- the `.glb` file is written to the images folder (`<prefix>_<time>_g<seed>_<job>.glb`).

**Relief.** The exported mesh is simplified (200,000 faces instead of several million), which smooths out engravings, seams and sharp edges. Fresque bakes them back into two textures of the GLB, read by every glTF viewer (Blender, Windows 3D Viewer, three.js…):

- a **normal map** (tangent space, with the vertex tangents): the orientation of the full mesh, averaged in the texture voxels and projected onto the simplified mesh. It is averaged without regard to face direction, so thin double walls (glass, sheet metal) do not cancel out;
- **ambient occlusion**, stored in the red channel of the metal/roughness texture: 32 rays per texel are marched through an occupancy grid of the full mesh, on both sides of the surface, and hollows get darker.

Baking adds about 1 second. With the normal map in JPEG, the lantern GLB grows from 15 to 22.5 MB. Untick **relief** (or pass `--no-relief`) for a lighter file.

**Hole filling.** The mesh extracted by TRELLIS.2 is open in places: thousands of small gaps where the sparse grid stops, often on thin walls. Before simplification, Fresque finds the boundary loops (and the open boundary chains that stop on a non-manifold edge), and closes every loop whose perimeter is under 1.2 % of the object's size with a fan of triangles oriented like its neighbours. On the test lantern, 14,523 holes are filled in about 1 second, while the real openings (the vents) stay open. Untick **boucher les petits trous** (or pass `--keep-holes`) to keep the raw mesh.

**Several views.** A single photo leaves the back of the object to the model's imagination. Connect up to three more photos of the same object (back, side…) to the **vue 2**, **vue 3** and **vue 4** inputs of **Image vers 3D**, each from its own **Charger une image** node (or pass `--view` once per photo). Every view is cut out and encoded on its own, then at each sampling step the model's prediction is the average of its predictions for each view (the "multidiffusion" mode of the first TRELLIS). The views need no camera angle, but they must show the same object. On a toy robot with a metal plate on its back, the single-view model has a plain red back, the model with a back view gets the plate. Each extra view adds about 20 seconds (106 s instead of 88 s with two views, model loaded).

The step (`mesh3d` worker role) runs on the GPU, one step at a time. If less than 9 GB of VRAM is free (12 GB at 1536), the image model moves to RAM first; otherwise Windows overflows into shared memory and everything slows down. TRELLIS.2 takes about 15 GB of RAM while loaded: it stays loaded while 3D jobs follow each other and is released after 5 minutes without one. On the RTX 5070 Ti, a 3D job takes 82 s once loaded, plus about 35 s of loading for the first one.

`fresque image3d` does the same from the command line. It turns one image into a textured 3D model (GLB with PBR materials: color, metal, roughness) with Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT license):

```powershell
fresque.bat image3d photo.png                        # 1024 voxels, 200,000 faces, 2K textures
fresque.bat image3d photo.png --resolution 1536 --faces 400000 --texture 4096
fresque.bat image3d photo.png --no-relief           # no normal map, no occlusion
fresque.bat image3d photo.png --keep-holes          # leave the small holes open
fresque.bat image3d front.png --view back.png       # several views of the same object
```

The subject is cut out with the same BiRefNet as **Supprimer l'arrière-plan**; an image with transparency is used as is. The model is written to `outputs/` as `<date>_<seed>.glb` and opens in Windows 3D Viewer, Blender or any glTF viewer.

The official code needs compiled CUDA extensions (FlexGEMM, O-Voxel, CuMesh, nvdiffrast) that are hard to build on Windows. Fresque keeps Microsoft's model definitions (`src/fresque/trellis2/`, `LICENSE-TRELLIS.txt`) and replaces every extension with plain PyTorch: sparse 3D convolution, attention (SDPA), voxel hash map, mesh extraction, UV rasterization and texture baking. Mesh simplification and UV unwrapping use fast-simplification and xatlas (MIT, `mesh3d` extra).

**Weights** (about 9.6 GB). Fresque looks for them in `models/` and in `models.extra_paths`:

- the files repackaged by Comfy-Org, which a ComfyUI install may already have: [`trellis_2_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/diffusion_models) (the four flow models, INT8 decompressed on load), [`trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` and `dino_v3_L_naf_fp32.safetensors`](https://huggingface.co/Comfy-Org/Pixal3D/tree/main);
- or the official files of [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main/ckpts) and `ss_dec_conv3d_16l8_fp16` from [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large/tree/main/ckpts), plus DINOv3 ViT-L/16 (gated on Hugging Face).

Measured on an RTX 5070 Ti (16 GB), lantern image, first run (loading included):

| Setting | Generation | Export | VRAM peak |
|---|---|---|---|
| 1024, 200,000 faces, 2K textures | 74 s | 12 s | 3.3 GB |
| 1536, 400,000 faces, 4K textures | 139 s | 26 s | 6.2 GB |

Only one model is on the GPU at a time. Transparent materials (glass) come out opaque, as in the official pipeline.

## Performance

Measured on an RTX 5070 Ti (16 GB) with a Ryzen 7 9800X3D, at 1024×1024 with 4 steps, PyTorch 2.15 (CUDA 13.2):

| Model | Setup chosen by the planner | Time per image |
|---|---|---|
| Klein 4B | FP8 transformer + INT8 encoder | 1.9 s |
| Klein 9B | FP8 transformer, encoder on the CPU in BF16 | 3.4 s (+3.1 s to encode a new prompt, done on the CPU while the GPU works on the previous image) |
| Klein 9B + LoRA (rank 32) | same | +0.5 s |
| Klein 9B, virtual try-on (2 references, 832×1216) | same, references sized to the free VRAM | ~13 s |

On an RTX 3070 (8 GB), Klein 4B takes 5.0 s per image and Klein 9B 9.2 s (NF4).

With two PCs (5070 Ti + 3070), the same batch goes from 3.3 to 2.4 s per image.

## Machines panel

The right-hand panel lists the machines, each with live gauges for CPU, RAM, GPU (with temperature) and VRAM, and a graph of the last two minutes (green CPU, blue GPU, purple VRAM). The values are for the whole machine, not only Fresque.

**Détail de la mémoire** (memory details), under the graph, shows what takes up VRAM and RAM in Fresque, updated every 5 seconds:

- each model component with its format (for example the transformer in fp8dyn, or the text encoder on the CPU);
- each LoRA, active or cached;
- the encoded prompts and intermediate results;
- memory used by the generation in progress, PyTorch's reserve, and Python with its libraries.

The **Autres** (other) row is the rest of the machine: the CUDA context, other applications and the system.

When the last image did not fit in the free VRAM, a **warning** shows under the details. It says how much was missing and how much the other applications use. On Windows this does not cause an error: the driver spills into shared RAM and denoising becomes 5 to 10 times slower. To avoid it, close applications that use the GPU (browser, Discord, Steam…), reduce the image or reference size, or pick a lighter model.

The switch next to a machine's name turns it on or off. A machine that is switched off finishes its current task, then gets no new work; the setting is kept when the app restarts. If every machine is off, runs wait until one is turned back on.

Under each machine's name: its graphics card and what it is doing (**libre** idle, **génère** generating, **entraîne** training a LoRA). A warning appears when it lacks a model needed to train a LoRA, with a button to copy it from this machine over the local network.

The **⟳ Modèles et LoRA** button asks every machine to read its model and LoRA folders again, then updates the lists in the nodes. It takes a few seconds. Without it, the folders are read again every 30 seconds.

## Several machines

The main PC runs the full app. Other machines join it as workers. They open no port: they connect to the main PC, which must accept incoming connections on port 8420 (Windows firewall).

```bash
uv run fresque worker --coordinator http://<main-pc>:8420 --name laptop
```

Each request is split into steps: encode, denoise, decode and optionally analyze.

- The scheduler simulates the whole queue and plans each job for the earliest finish. A slow machine gets whole jobs once the queue is long enough for that to help.
- If a worker disappears, another one takes over its tasks.
- `--roles encode,denoise,decode,analyze` limits what a worker accepts; only the models it needs are loaded.

A machine that joined this way can also be **driven from the main PC**: train a LoRA there, browse its folders, receive a copy of models (see [Training a LoRA](#training-a-lora-flux-3-image-klein)). Its process fetches these orders from the main PC like its tasks (pull mode): nothing listens on it. Files go through **transfer tokens**: a random token, created by the app for one job (images of a project, samples, the finished LoRA, a model copy), opens one folder or a list of files of the main PC, read or write, until the job ends. The routes that start these jobs (choosing a folder, copying models, creating a project from another machine's folder) only answer the main PC itself (127.0.0.1).

To start a Linux machine as a worker at boot (systemd, under the current user):

```bash
scripts/linux/install-service.sh http://<main-pc>:8420   # joins the main PC's app
scripts/linux/install-service.sh                         # full app on this machine instead
```

The mode is in `~/.config/fresque/service.env`; logs: `journalctl -u fresque -f`. A training in progress survives a restart of the service (`KillMode=process`); if the service was installed before this option, run the script again.

**There is no authentication yet:** use it only on a local network or a VPN. Any machine on the network can join the app as a worker.

## Command line

```powershell
fresque.bat                    # the app, in shared-PC mode
fresque.bat hw                 # hardware profile and planned formats
fresque.bat models             # models and LoRAs found
fresque.bat generate "a lighthouse in a storm, mural painting" --runs 3
fresque.bat image3d photo.png  # textured 3D model (GLB)
fresque.bat submit --count 4 "a lighthouse in a storm"
fresque.bat upsample "a cat on a roof"      # rewritten prompt only (FLUX 3 prompt upsampler)
fresque.bat train-lora D:\images\cat --nom my_cat --declencheur mycat  # FLUX 3 LoRA
fresque.bat mcp                # MCP server for an AI agent (see below)
```

Useful options:

- `generate`: `--width/--height`, `--steps`, `--seed`, `--memory auto|gpu|offload|sequential|cpu`.
- `generate`, `submit`: `--enrichir` (or `--enhance`) rewrites the prompt first with the FLUX 3 prompt upsampler; `upsample` only prints the rewritten prompt (`--image ref.png` for an edit).
- `--quant` forces a format, for example `--quant transformer=fp8dyn,text_encoder=cpu`.
- `serve`: `--no-encode-lane` turns off parallel encoding.

## AI agents (MCP)

`fresque mcp` is an [MCP](https://modelcontextprotocol.io) server: it lets an AI agent (Claude Code, Claude Desktop, an MCP-aware editor…) use Fresque. For example, while building a video game, the agent can create the assets it needs and save them in the game's folders. The server only relays the HTTP API: **start the Fresque app first** (`fresque.bat`).

Add it to Claude Code (adapt the path; with the portable version, `Fresque.bat`):

```powershell
claude mcp add fresque -- cmd /c D:\Fresque\fresque.bat mcp
```

Or in the JSON configuration of another client:

```json
{ "mcpServers": { "fresque": { "command": "cmd", "args": ["/c", "D:\\Fresque\\fresque.bat", "mcp"] } } }
```

| Tool | What it does |
|---|---|
| `generate_image` | image(s) from a prompt: size, seed, variants, up to 4 reference images (editing, consistent characters), LoRA, text encoder (`text_encoder`, automatic by default), `enhance_prompt` (FLUX 3 prompt upsampler; the rewritten prompt comes back as `enhanced_prompt`), `transparent` (PNG with alpha, for sprites and icons), upscaling |
| `process_image` | background removal and/or upscaling of an existing image |
| `image_to_3d` | textured GLB from an image, with up to 3 extra views |
| `text_to_3d` | an image of an object from a prompt, then its GLB |
| `list_workflows`, `describe_workflow`, `run_workflow` | run a workflow saved in the editor, with some settings changed (`{"2.prompt": "a red potion", "graine": 7}`; an image setting takes a file path) |
| `get_result`, `cancel` | follow up on a long request (`wait: false`, or past `timeout`), stop it |
| `fresque_status` | machines, models (with the text encoders that fit each one), LoRA, upscalers, queue |

Each tool copies its result to `destination`: a file (`assets/props/chest.glb`; `text_to_3d` then also writes `chest.png`) or a folder. Give an absolute path, or start the server with `--dir <game folder>`: relative paths are resolved against it. Without `destination`, the tool returns the file Fresque saved in `outputs/`. Images also come back as a small preview, so the agent can check them. Other options: `--coordinator http://pc:8420` for an app on another machine; `--max-wait 100` for a client that cuts off long calls (Claudio stops after 120 s): past that delay, a tool returns the request id and the agent fetches the files with `get_result`, since a 3D model takes several minutes.

## Configuration

Copy `config.example.yaml` to `config.local.yaml`, which is not tracked by git, and edit it. Every key can be overridden by an environment variable `FRESQUE_<SECTION>_<KEY>`, for example `FRESQUE_COORDINATOR_PORT=9000`.

## Troubleshooting

- **Startup log**: some library messages are known to be harmless and are hidden: missing Triton, which does not exist on Windows, the torchao and diffusers compatibility notices, and an ignored VAE option. Anything else that appears is worth reporting.
- **Generation suddenly very slow** (for example 90 s of denoising instead of 18 s): the VRAM is probably full. See the warning in the machines panel.
- **Older workflows**: when a node has gained parameters since a workflow was saved, the node is enlarged on load, and the nodes below it move down so nothing overlaps.

## Development

```bash
uv sync --extra cu132 --extra inference --extra quant --extra server
uv run pytest
uv run ruff check
```

To build the portable version (Windows, needs uv and, for the archive, 7-Zip):

```powershell
uv run python scripts/build_portable.py --out C:\build --archive
```

Nodes are declared in Python in [`src/fresque/nodes.py`](src/fresque/nodes.py) with the `@node` decorator. The editor builds them from the schema served at `GET /v1/nodes`.

A script can queue launches too: `POST /v1/runs` (execution format, optional `label`) returns the launch with its `position` in the queue; `GET /v1/runs` lists the launch in progress and those waiting, `POST /v1/runs/{id}/cancel` stops or removes one, `POST /v1/runs/clear` empties the queue, and `POST /v1/jobs/cancel` stops everything.

Design notes and measurements are in [SUIVI.md](SUIVI.md) (in French).

## License

Fresque is released under the [MIT license](LICENSE). It includes LiteGraph.js (MIT).

The models it downloads have their own licenses:

- FLUX.2 Klein: see each model card;
- OpenCV YuNet and SFace: Apache 2.0;
- SAM 3D Body: Meta's SAM License. Fresque includes a reimplementation (`src/fresque/body/sam3d.py`) with the license text (`src/fresque/body/LICENSE-SAM.txt`);
- MHR body model: Apache 2.0, code adapted in `src/fresque/body/mhr.py` (`LICENSE-MHR.txt`);
- TRELLIS.2: MIT (Microsoft). Its model code is included in `src/fresque/trellis2/` (`LICENSE-TRELLIS.txt`);
- FLUX 3 Image Klein prompt upsampler (Black Forest Labs, Qwen3.5 9B base): Apache 2.0. Its `system_prompts.json` file is included unchanged (`src/fresque/pipelines/pup_system_prompts.json`); GGUF builds such as AtomicChat's "Uncensored" one are third-party modifications;
- DINOv3: Meta's DINOv3 License;
- super-resolution networks (not downloaded, you add them yourself): RealESRGAN_x4plus under BSD-3-Clause, 4x-UltraSharp under CC BY-NC-SA 4.0 (no commercial use), 4x_Nickelback under GPL-3.0. Fresque includes its own rewrite of the RRDBNet (ESRGAN) architecture.
