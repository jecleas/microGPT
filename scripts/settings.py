"""Settings shared by the offline scripts."""
from pathlib import Path

# Hard limit for every output file. Confluence's own limit is believed to be 6 MB.
MAX_BYTES = 5_000_000

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"            # downloaded sources, never committed
DIST_MODELS = ROOT / "dist" / "models"  # files to upload, never committed
