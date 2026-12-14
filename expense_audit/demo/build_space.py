"""Write the Hugging Face Space (static) into demo/space/: index.html with data.json inlined, writeup.html and README.md.

    python demo/build_data.py && python demo/build_space.py
Then upload the folder:  hf upload <user>/expense-audit-demo demo/space --repo-type space
"""
import json
from pathlib import Path

D = Path(__file__).parent
S = D / "space"
S.mkdir(exist_ok=True)
# The statements the Space shows, as chosen by pick_cases.py.
SHOW = ["stmt-test-20000089", "stmt-test-20000042", "stmt-test-20000072", "stmt-test-20000022", "stmt-test-20000025"]
full = json.loads((D / "data.json").read_text())
full["cases"] = [c for c in full["cases"] if c["id"] in SHOW]
assert len(full["cases"]) == len(SHOW)
data = json.dumps(full, separators=(",", ":")).replace("</", "<\\/")
(S / "index.html").write_text((D / "page.html").read_text().replace("/*DATA*/", data, 1))
(S / "writeup.html").write_text((D / "writeup.html").read_text())
(S / "README.md").write_text("""---
title: Expense audit demo
emoji: 🧾
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Recorded replies of a 20B model auditing card statements
---

Recorded replies of gpt-oss-20b, untrained and trained with offline GRPO in Halo, on held-out expense statements, with the
writeup for the Halo post-training competition (`writeup.html`). Nothing runs live: each case shows the statement, the
reference findings, both models' answers and reasoning, and the score.
""")
print("wrote", *(f"{p.name} ({p.stat().st_size} bytes)" for p in sorted(S.iterdir())))
