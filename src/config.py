import sys
from pathlib import Path

import yaml

# exe 로 묶였을 때는 exe 옆 폴더 (config.yaml 저장·out/ 로그가 거기 남도록)
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
