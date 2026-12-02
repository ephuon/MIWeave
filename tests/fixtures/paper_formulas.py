import json
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "parity" / "fixtures" / "paper_method_formulas.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))
