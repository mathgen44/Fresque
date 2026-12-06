"""Détection des ressources matérielles d'une machine (GPU, CPU, RAM).

Sources, par ordre de préférence :
  - GPU : NVML (nvidia-ml-py), puis `nvidia-smi` en repli ;
  - PyTorch (optionnel) : version, CUDA embarqué, et surtout la présence du code
    natif pour l'architecture du GPU (un PyTorch trop ancien ne sait pas exécuter
    sur une carte récente, ex. Blackwell sm_120 avec un build CUDA 11.8).

Usage : `python -m fresque.hardware_profile [--no-torch]` ou `fresque-hw`.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field

import psutil

MIB = 1024 * 1024

# Seuils de VRAM (Mio) délimitant les profils de référence du SUIVI §2.
TIER_MID_MIN_MIB = 11 * 1024
TIER_HIGH_MIN_MIB = 20 * 1024


def architecture_name(cc: tuple[int, int]) -> str:
    """Nom de l'architecture NVIDIA pour une compute capability."""
    major, minor = cc
    if major >= 10:
        return "Blackwell"
    if major == 9:
        return "Hopper"
    if (major, minor) == (8, 9):
        return "Ada"
    if major == 8:
        return "Ampere"
    if (major, minor) == (7, 5):
        return "Turing"
    if major == 7:
        return "Volta"
    return "Ancienne"


def supported_formats(cc: tuple[int, int]) -> list[str]:
    """Formats de poids exploitables efficacement, du plus précis au plus compact."""
    formats: list[str] = []
    if cc >= (8, 0):
        formats.append("bf16")
    formats.append("fp16")
    if cc >= (8, 9):
        formats.append("fp8")
    if cc >= (10, 0):
        formats.append("nvfp4")
    formats += ["nf4", "gguf"]
    return formats


def tier_for(vram_total_mib: int | None) -> str:
    if not vram_total_mib:
        return "cpu"
    if vram_total_mib >= TIER_HIGH_MIN_MIB:
        return "haut"
    if vram_total_mib >= TIER_MID_MIN_MIB:
        return "milieu"
    return "entree"


@dataclass
class GPUInfo:
    index: int
    name: str
    vram_total_mib: int
    vram_free_mib: int
    compute_capability: tuple[int, int]
    driver_version: str | None = None
    architecture: str = ""
    formats: list[str] = field(default_factory=list)
    torch_native: bool | None = None  # None = PyTorch non vérifié

    def __post_init__(self) -> None:
        self.architecture = architecture_name(self.compute_capability)
        self.formats = supported_formats(self.compute_capability)

    @property
    def sm(self) -> str:
        return f"sm_{self.compute_capability[0]}{self.compute_capability[1]}"


@dataclass
class TorchInfo:
    version: str
    cuda_version: str | None
    cuda_available: bool
    arch_list: list[str]


@dataclass
class HardwareProfile:
    hostname: str
    os: str
    cpu_model: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    ram_total_mib: int
    ram_available_mib: int
    gpus: list[GPUInfo]
    torch: TorchInfo | None
    tier: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


_CPU_DTYPE = None


def cpu_compute_dtype():
    """Format le plus rapide pour calculer sur ce processeur : BF16 s'il dispose
    d'instructions BF16 natives (AVX-512 BF16, AMX : Zen 4/5, Xeon récents ; mesuré
    3,6× plus rapide que le FP32 sur un Ryzen 9800X3D), sinon FP32 (BF16 émulé,
    ~5× plus lent sur un Ryzen 5800X). Déterminé par une mesure de ~0,1 s."""
    global _CPU_DTYPE
    if _CPU_DTYPE is not None:
        return _CPU_DTYPE
    import time

    import torch

    def bench(dtype) -> float:
        a = torch.randn(256, 2048, dtype=dtype)
        b = torch.randn(2048, 2048, dtype=dtype)
        a @ b  # échauffement
        t0 = time.perf_counter()
        for _ in range(3):
            a @ b
        return time.perf_counter() - t0

    _CPU_DTYPE = torch.bfloat16 if bench(torch.bfloat16) * 1.5 < bench(torch.float32) \
        else torch.float32
    return _CPU_DTYPE


# --- Détection GPU -------------------------------------------------------------


def _gpus_from_nvml() -> list[GPUInfo] | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        gpus = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpus.append(
                GPUInfo(
                    index=i,
                    name=pynvml.nvmlDeviceGetName(h),
                    vram_total_mib=mem.total // MIB,
                    vram_free_mib=mem.free // MIB,
                    compute_capability=tuple(pynvml.nvmlDeviceGetCudaComputeCapability(h)),
                    driver_version=driver,
                )
            )
        return gpus
    finally:
        pynvml.nvmlShutdown()


def _gpus_from_nvidia_smi() -> list[GPUInfo] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    query = "index,name,memory.total,memory.free,compute_cap,driver_version"
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        idx, name, total, free, cc, driver = (p.strip() for p in line.split(","))
        major, minor = cc.split(".")
        gpus.append(
            GPUInfo(
                index=int(idx), name=name,
                vram_total_mib=int(total), vram_free_mib=int(free),
                compute_capability=(int(major), int(minor)),
                driver_version=driver,
            )
        )
    return gpus


def detect_gpus() -> list[GPUInfo]:
    return _gpus_from_nvml() or _gpus_from_nvidia_smi() or []


# --- PyTorch -------------------------------------------------------------------


def detect_torch() -> TorchInfo | None:
    try:
        import torch
    except ImportError:
        return None
    available = torch.cuda.is_available()
    return TorchInfo(
        version=torch.__version__,
        cuda_version=torch.version.cuda,
        cuda_available=available,
        arch_list=torch.cuda.get_arch_list() if available else [],
    )


def torch_supports(gpu: GPUInfo, torch_info: TorchInfo) -> bool:
    """Vrai si le build PyTorch contient du code natif pour l'architecture du GPU."""
    return gpu.sm in torch_info.arch_list


# --- Profil complet ------------------------------------------------------------


def _cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "inconnu"


# Pilote NVIDIA minimal par version majeure de CUDA (compatibilité mineure).
MIN_DRIVER = {12: 525, 13: 580}


def _driver_too_old(driver: str | None, cuda: str | None) -> str | None:
    """Message si le pilote est trop ancien pour la version CUDA de PyTorch."""
    try:
        major = int((cuda or "").split(".")[0])
        installed = int((driver or "").split(".")[0])
    except ValueError:
        return None
    needed = MIN_DRIVER.get(major)
    if needed and installed < needed:
        return (f"Pilote NVIDIA {driver} trop ancien pour PyTorch CUDA {cuda} : "
                f"installer le pilote {needed} ou plus récent.")
    return None


def detect(include_torch: bool = True) -> HardwareProfile:
    vm = psutil.virtual_memory()
    gpus = detect_gpus()
    torch_info = detect_torch() if include_torch else None
    warnings: list[str] = []

    if torch_info:
        if gpus and not torch_info.cuda_available:
            warnings.append("PyTorch installé sans support CUDA utilisable.")
            low = _driver_too_old(gpus[0].driver_version, torch_info.cuda_version)
            if low:
                warnings.append(low)
        for gpu in gpus:
            if torch_info.cuda_available:
                gpu.torch_native = torch_supports(gpu, torch_info)
                if not gpu.torch_native:
                    warnings.append(
                        f"GPU {gpu.index} ({gpu.name}, {gpu.sm}) non pris en charge par "
                        f"PyTorch {torch_info.version} (CUDA {torch_info.cuda_version}). "
                        "Installer un build PyTorch plus récent."
                    )

    best_vram = max((g.vram_total_mib for g in gpus), default=None)
    return HardwareProfile(
        hostname=platform.node(),
        os=f"{platform.system()} {platform.release()}",
        cpu_model=_cpu_model(),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        ram_total_mib=vm.total // MIB,
        ram_available_mib=vm.available // MIB,
        gpus=gpus,
        torch=torch_info,
        tier=tier_for(best_vram),
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Affiche le profil matériel de la machine.")
    parser.add_argument("--no-torch", action="store_true", help="ne pas importer PyTorch")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows en cp1252
    profile = detect(include_torch=not args.no_torch)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
