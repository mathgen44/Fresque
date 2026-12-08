"""Image → modèle 3D texturé avec TRELLIS.2, sans extension CUDA.

Les définitions des modèles (``models/``, ``modules/``, ``pipelines/samplers``)
viennent du dépôt microsoft/TRELLIS.2 (licence MIT, voir LICENSE-TRELLIS.txt),
réduites à l'inférence. Fresque y remplace les extensions compilées par du
PyTorch pur : convolution creuse (``modules/sparse/conv/conv.py``), attention
SDPA, grilles de voxels (``voxels.py``) et export GLB (``export.py``).
"""
