from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / 'data' / 'raw'
DATA_SPLITS_DIR = ROOT_DIR / 'data' / 'splits'
REF_DB_DIR = ROOT_DIR / 'reference_db'
CHECKPOINT_DIR = ROOT_DIR / 'outputs' / 'checkpoints'
METRICS_DIR = ROOT_DIR / 'outputs' / 'metrics'
GRADCAM_DIR = ROOT_DIR / 'outputs' / 'gradcam_vis'
IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

