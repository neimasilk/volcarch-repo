"""Amendment A2 (README, 2026-12-22): the same 13 chunks of the four smoke-test documents under three DeepSeek settings.

usage: python -X utf8 a2_effort_test.py SETTING OUTDIR   (SETTING = none | low | high; `none` = the non-thinking mode of 30 Nov)
out:   results/smoke_20261222/OUTDIR/llm_raw/*.json and llm_usage.csv
"""
import csv, hashlib, importlib.util, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ex", HERE / "03_llm_extract.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
setting, outdir = sys.argv[1], HERE / "results/smoke_20261222" / sys.argv[2]
(outdir / "llm_raw").mkdir(parents=True, exist_ok=True)
key, tasks = ex.load_key(), []
for stem in ("purbawidya_78", "berkalaarkeologi_4201", "amerta_3428", "amerta_15029"):
    pages = json.loads((ex.TXT_DIR / f"{stem}.json").read_text(encoding="utf-8"))["pages"]
    hit = [i for i, p in enumerate(pages) if ex.DATE_RX.search(p)]
    keep = sorted({j for i in hit for j in (i - 1, i, i + 1) if 0 <= j < len(pages)})
    tasks += [(stem, c) for c in (ex.chunks_of(pages, keep) if keep else [])]


def run(t):
    stem, ch = t
    r = requests.post("https://api.deepseek.com/v1/chat/completions", timeout=300, headers={"Authorization": f"Bearer {key}"},
                      json={"model": ex.MODEL, "temperature": 0, "max_tokens": ex.MAX_OUT, "reasoning_effort": setting,
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "system", "content": ex.SYSTEM}, {"role": "user", "content": ch}]})
    r.raise_for_status()
    j = r.json()
    u, k = j["usage"], hashlib.sha1(ch.encode("utf-8")).hexdigest()[:12]
    (outdir / "llm_raw" / f"{stem}__{k}.json").write_text(j["choices"][0]["message"]["content"], encoding="utf-8")
    return {"file": stem, "chunk": k, "finish_reason": j["choices"][0]["finish_reason"], "prompt_tokens": u["prompt_tokens"],
            "completion_tokens": u["completion_tokens"],
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0), "cost_peak": round(ex.cost(u), 6)}


with ThreadPoolExecutor(7) as pool:
    rows = list(pool.map(run, tasks))
with (outdir / "llm_usage.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(sys.argv[2], len(rows), "calls; reasoning", sum(r["reasoning_tokens"] for r in rows), "completion",
      sum(r["completion_tokens"] for r in rows), "peak cost", round(sum(r["cost_peak"] for r in rows), 4), {r["finish_reason"] for r in rows})
