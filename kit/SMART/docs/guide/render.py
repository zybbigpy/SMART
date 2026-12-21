"""Render the portable offline guide without executing scientific calculations."""
from __future__ import annotations

from pathlib import Path


def render(root):
    root = Path(root)
    source = root / "docs" / "guide"
    template = (source / "page.template.html").read_text(encoding="utf-8")
    prompt = (source / "prompt.js").read_text(encoding="utf-8")
    marker = "__HF_PROMPT_JS__"
    if template.count(marker) != 1:
        raise ValueError("Guide template requires exactly one " + marker)
    page = template.replace(marker, prompt)
    (root / "HF_WORKFLOW.html").write_text(page, encoding="utf-8")
    return {"status": "rendered", "artifact": "HF_WORKFLOW.html",
            "message": "Offline guide rebuilt; no HF calculations or acceptance checks were executed."}
