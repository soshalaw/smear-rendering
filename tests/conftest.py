import sys
from pathlib import Path

# The scripts in src/ import their siblings by name, as they do when run.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
