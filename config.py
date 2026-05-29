"""
Loads `config.toml` once at import time and re-exposes its values as
module-level constants. Any script in this project that needs a tunable
should import from here:

    from config import IMG_SIZE, NUM_TARGET_BLOCKS, ...

Edit `config.toml` to change values — no source edits required.
"""

from pathlib import Path
import tomllib


CFG_PATH = Path(__file__).resolve().parent / 'config.toml'

with open(CFG_PATH, 'rb') as f:
    _cfg = tomllib.load(f)


# Image / ViT
IMG_SIZE = (_cfg['image']['size'], _cfg['image']['size'])
PATCH_SIZE = _cfg['image']['patch_size']
NUM_PATCHES = _cfg['image']['size'] // _cfg['image']['patch_size']

# Target masking
NUM_TARGET_BLOCKS = _cfg['masking']['target']['num_blocks']
TARGET_SCALE_MIN, TARGET_SCALE_MAX = _cfg['masking']['target']['scale']
TARGET_ASPECT_MIN, TARGET_ASPECT_MAX = _cfg['masking']['target']['aspect']

# Context masking
CONTEXT_SCALE_MIN,  CONTEXT_SCALE_MAX = _cfg['masking']['context']['scale']
CONTEXT_ASPECT_MIN, CONTEXT_ASPECT_MAX = _cfg['masking']['context']['aspect']

# VisDrone schema
ANNO_CLASSES = dict(enumerate(_cfg['dataset']['visdrone']['classes']))

# I-JEPA pre-training invariants (see config.toml [ijepa])
IJEPA_VIT_MODEL_NAME = _cfg['ijepa']['vit_model_name']
IJEPA_MOMENTUM_BASE = _cfg['ijepa']['momentum_base']
IJEPA_MOMENTUM_END = _cfg['ijepa']['momentum_end']
IJEPA_PREDICTOR_DIM = _cfg['ijepa']['predictor_dim']
IJEPA_PREDICTOR_DEPTH = _cfg['ijepa']['predictor_depth']
IJEPA_PREDICTOR_HEADS = _cfg['ijepa']['predictor_heads']

# I-JEPA FCOS training invariants (see config.toml [ijepafcos])
IJEPAFCOS_CONTEXT_OUTPUT_LAYERS = _cfg['ijepafcos']['context_output_layers']
IJEPAFCOS_NECK_LAYERS = _cfg['ijepafcos']['fcos_neck_layers']
IJEPAFCOS_NUM_CLASSES = _cfg['ijepafcos']['num_classes']
