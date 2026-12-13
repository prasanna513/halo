"""Writes the HuggingFace Space (static): space/index.html with data.json inlined, and space/README.md."""
import json
from pathlib import Path

D = Path(__file__).parent
S = D / "space"
S.mkdir(exist_ok=True)
data = json.dumps(json.loads((D / "data.json").read_text()), separators=(",", ":")).replace("</", "<\\/")
(S / "index.html").write_text((D / "page.html").read_text().replace("/*DATA*/", data, 1))
(S / "README.md").write_text("""---
title: Verran Tender Gym demo
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Recorded runs of a 9B model auditing public tenders
---

Recorded runs of [verran-tender-gym-qwen3.5-9b](https://huggingface.co/narangankit86/verran-tender-gym-qwen3.5-9b) and the
untrained Qwen3.5-9B on held-out test worlds from [verran-tender-gym-data](https://huggingface.co/datasets/narangankit86/verran-tender-gym-data).
Nothing runs live: each case shows the question, the answer key, both models' SQL investigations and reports, and the grade.
""")
print("wrote", *(p.name for p in S.iterdir()), (S / "index.html").stat().st_size, "bytes")
