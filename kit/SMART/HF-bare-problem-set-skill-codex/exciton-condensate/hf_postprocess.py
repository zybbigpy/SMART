from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "hf_task.json"
config = json.loads(TASK.read_text(encoding="utf-8-sig"))
collection = (ROOT / config["collection"]).resolve()
sys.path.insert(0, str(collection))
sys.dont_write_bytecode = True
from workflow.runtime import entry

if __name__ == "__main__":
    raise SystemExit(entry("postprocess", __file__))
