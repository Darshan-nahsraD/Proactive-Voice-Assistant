"""Local voice assistant runtime defaults."""
import os

for key, value in {
    "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2",
    "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false", "ORT_DISABLE_TELEMETRY": "1",
    "LOGURU_LEVEL": "WARNING",
}.items():
    os.environ.setdefault(key, value)
