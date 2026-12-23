import os
import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ["REALESTATE_LOG_DIR"] = tempfile.mkdtemp(prefix="realestate_test_logs_")
