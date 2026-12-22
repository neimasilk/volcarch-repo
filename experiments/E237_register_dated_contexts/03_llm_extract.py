"""E237 step 3: page prefilter, then DeepSeek extraction with the corrected schema (DESIGN §3).

usage: python -X utf8 03_llm_extract.py [--limit N] [--files a.pdf,b.pdf]
in:    results/text_log.csv, data/raw/e225_corpus/text_e237/*.json, repo .env (DEEPSEEK_API; never printed)
out:   results/prefilter_log.csv            (file, pages, pages_matched, chunks)
       results/llm_raw/<stem>__<sha1 of chunk>.json   (raw model output per chunk, kept for audit;
                                                        .truncated = an answer cut off, replaced by its two halves)
       results/llm_usage.csv                (per call: tokens, served model, finish reason, running cost estimate)
Changes from E225 (DESIGN §3): schema with country, era, range ends with their own units, ka/kya, own-or-cited; served
model logged per call; output limit raised; chunks cut at page boundaries to ≤ 12,000 characters, and a chunk whose
answer is cut off (finish_reason = length) is split in two and asked again.
Budget: DESIGN caps E237 at USD 10; the account held USD 5.79 on 2026-11-30, so the run stops at an estimated USD 5.00.
"""
import csv, hashlib, json, re, sys, threading, time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TXT_DIR = REPO / "data/raw/e225_corpus/text_e237"
RAW = HERE / "results" / "llm_raw"
RAW.mkdir(parents=True, exist_ok=True)
# "deepseek-chat" (used on 30 Nov) is no longer on DeepSeek's model page; "deepseek-flash" is (checked 2026-12-22, served
# by V4.1-Flash-1214). The served model is logged per call either way.
MODEL, CHUNK, MAX_OUT, STOP_USD = "deepseek-flash", 12000, 32000, 5.00
WORKERS = 16  # parallel calls; at most this many calls can still finish after the budget stop (≈ USD 0.05)
# Published V4.1-Flash peak rates (E225 README): input cache miss / hit, output, USD per million tokens.
RATE_MISS, RATE_HIT, RATE_OUT = 0.30, 0.006, 1.20

# Broad on purpose: a radiometric date can sit on a page that names the method only on the next page, so the pilot's
# patterns are kept (minus "abad ke-", which only ever finds non-radiometric dates) and ka/kya, cal and lab codes added.
DATE_RX = re.compile(
    r"\d[\d.,]*\s*(?:±|\+/-|\+-)\s*\d+"
    r"|\d[\d.,]*\s*(?:cal\.?\s*)?(?:B\.?\s?P\.?|BP|BC|AD|SM|S\.M\.|sebelum Masehi|kya|ka\b|tahun yang lalu|tahun lalu)"
    r"|radio\s*karbon|radiocarbon|\bC-?\s?14\b|\b14\s?C\b|kalibrasi|calibrat|\bAMS\b|\bOSL\b|\bTL\b|termoluminesen|thermolumin"
    r"|u-?series|uranium"
    r"|\b(?:Wk|Beta|ANU|ANUA|OZ[A-Z]?|NZA|SANU|GrN|GrA|Gr|Poz|UGa|BGS|IAEA|SUA|KIA|AA|UCIAMS|D-AMS|PLD|Pta|SNU|TKa|CAMS"
    r"|Lv|Ua|OxA|IAAA|SacA|UBA|GX|HAR|PRL|ISGS|Lyon|SUERC|TO|NTU|BETA|P3G|ARP)\s*-\s*\d{2,6}",
    re.I)

SYSTEM = """You extract laboratory dates from Indonesian archaeology journal articles (Indonesian or English).
Return JSON: {"dates": [ ... ]}. One object per distinct dated sample or dated result produced by a laboratory or
instrumental dating method (radiocarbon / C-14 / AMS, TL, OSL, U-series, ESR, Ar-Ar, K-Ar, or other), whether it was
measured for this article or cited from earlier work, and wherever the site is (also outside Indonesia).
Do NOT include: years from inscriptions, chronicles, coins or historical sources (Saka, Hijri or Common Era years);
dates estimated from typology or style; publication years or the years in literature citations; geological or
palaeoenvironmental dates unless the text ties them to human activity or an archaeological layer.
Fields (use null when the text does not state it; copy values as written; never compute or convert a value):
 site; country (as the text implies, e.g. Indonesia, Malaysia, Philippines, Australia, Papua New Guinea);
 admin_location (village / district / regency / province as written); coordinates_as_stated;
 method (C14, AMS, TL, OSL, U-series, ESR, Ar-Ar, K-Ar, other); lab_code (as printed);
 age_value (the number as written); age_error (the number after ±, as written);
 age_unit (one of: BP, cal BP, BC, AD, SM, M, ka, kya, years ago);
 era (Masehi, Saka, Hijriah, or null when no calendar era is written);
 range_start, range_start_unit, range_end, range_end_unit (only when the text states a range for this date, e.g. a
 calibrated range "360-160 SM" gives range_start 360, range_start_unit SM, range_end 160, range_end_unit SM; units as for
 age_unit); calibrated_range_as_stated (the range exactly as written, or null);
 material; context (short); context_is_archaeological (true/false);
 own_or_cited ("own" when the date was obtained for the research this article reports; "cited" when the article
 attributes it to earlier work or another team; "unclear"); cited_from (the citation as written, when cited);
 page (the [[PAGE n]] number where it appears);
 quote (a VERBATIM excerpt of 10-40 words copied exactly from the text, containing the age number).
If there are no such dates, return {"dates": []}."""


def load_key():
    for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("DEEPSEEK_API") and "=" in line:
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("DEEPSEEK_API missing in .env")


def call(key, text):
    # reasoning_effort "none": deepseek-flash reasons by default, which ignores temperature 0 (README, A2)
    payload = {"model": MODEL, "temperature": 0, "max_tokens": MAX_OUT, "reasoning_effort": "none",
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    for attempt in range(4):
        try:
            r = requests.post("https://api.deepseek.com/v1/chat/completions", json=payload, timeout=600,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            if r.status_code == 402:  # balance exhausted: the caller stops every worker
                return "", {}, "", "402"
            r.raise_for_status()
            j = r.json()
            ch = j["choices"][0]
            return ch["message"]["content"], j.get("usage", {}), j.get("model", ""), ch.get("finish_reason", "")
        except Exception as e:
            if attempt == 3:
                return json.dumps({"error": type(e).__name__ + " " + str(e)[:200]}), {}, "", "error"
            time.sleep(10 * (attempt + 1))


def cost(u):
    hit = u.get("prompt_cache_hit_tokens") or 0
    miss = u.get("prompt_cache_miss_tokens") or max((u.get("prompt_tokens") or 0) - hit, 0)
    return (miss * RATE_MISS + hit * RATE_HIT + (u.get("completion_tokens") or 0) * RATE_OUT) / 1e6


def chunks_of(pages, keep):
    out, cur = [], ""
    for i in keep:
        text = pages[i]
        parts = [text[j:j + CHUNK] for j in range(0, len(text), CHUNK)] or [""]
        for k, part in enumerate(parts):
            block = f"\n[[PAGE {i + 1}]]\n{part}"
            if cur and len(cur) + len(block) > CHUNK:
                out.append(cur)
                cur = ""
            cur += block
    if cur:
        out.append(cur)
    return out


def split_half(ch):
    # Split at a page marker near the middle when there is one, else at the middle line break.
    marks = [m.start() for m in re.finditer(r"\n\[\[PAGE \d+\]\]\n", ch)]
    mid = len(ch) // 2
    cut = min(marks[1:], key=lambda p: abs(p - mid)) if len(marks) > 1 else ch.rfind("\n", 0, mid)
    if cut <= 0:
        cut = mid
    head = ch[:cut]
    tail = ch[cut:]
    if not tail.lstrip().startswith("[[PAGE"):
        last = re.findall(r"\[\[PAGE (\d+)\]\]", head)
        tail = f"\n[[PAGE {last[-1] if last else '?'}]] (continued)\n" + tail
    return [head, tail]


def main():
    # PI, 2026-11-30: "jangan jalankan deepseek sekarang" — the extraction model (DeepSeek as pre-registered, or Haiku)
    # is chosen later on cost. Until then this script refuses to call any model unless told to go.
    if "--go" not in sys.argv:
        sys.exit("E237 extraction is ON HOLD (PI 2026-11-30): model choice DeepSeek vs Haiku pending. Pass --go only "
                 "after the PI's decision is recorded in the README.")
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    only = set(sys.argv[sys.argv.index("--files") + 1].split(",")) if "--files" in sys.argv else None
    key = load_key()
    readable = [r["file"] for r in csv.DictReader((HERE / "results" / "text_log.csv").open(encoding="utf-8")) if r["readable"] == "1"]
    if only:
        readable = [f for f in readable if f in only]
    up = HERE / "results" / "llm_usage.csv"
    fields = ["file", "chunk", "chars", "model_served", "finish_reason", "prompt_tokens", "completion_tokens",
              "reasoning_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "cost_usd_est", "cum_usd_est"]
    spent = sum(float(r["cost_usd_est"] or 0) for r in csv.DictReader(up.open(encoding="utf-8"))) if up.exists() else 0.0
    new = not up.exists()
    uf = up.open("a", newline="", encoding="utf-8")
    uw = csv.DictWriter(uf, fieldnames=fields)
    if new:
        uw.writeheader()
    pre_rows, tasks = [], []
    for name in readable[:limit]:
        stem = Path(name).stem
        pages = json.loads((TXT_DIR / (stem + ".json")).read_text(encoding="utf-8"))["pages"]
        hit = [i for i, p in enumerate(pages) if DATE_RX.search(p)]
        keep = sorted({j for i in hit for j in (i - 1, i, i + 1) if 0 <= j < len(pages)})
        chunks = chunks_of(pages, keep) if keep else []
        pre_rows.append({"file": name, "pages": len(pages), "pages_matched": len(hit), "chunks": len(chunks)})
        tasks += [(name, stem, ch) for ch in chunks]
    state = {"spent": spent, "calls": 0, "stopped": False}
    lock = threading.Lock()

    def work(name, stem, ch):
        """One chunk; returns follow-up tasks (the two halves of a chunk whose answer was cut off)."""
        # Named by a hash of the chunk text, so a re-run after a split or a stop finds the same files again.
        k = hashlib.sha1(ch.encode("utf-8")).hexdigest()[:12]
        out, trunc = RAW / f"{stem}__{k}.json", RAW / f"{stem}__{k}.truncated"
        if out.exists():
            return []
        if trunc.exists():
            return [(name, stem, h) for h in split_half(ch)]
        with lock:
            if state["spent"] >= STOP_USD or state["stopped"]:
                state["stopped"] = True
                return []
        content, usage, served, finish_reason = call(key, ch)
        if finish_reason == "402":
            with lock:
                state["stopped"] = state["no_balance"] = True
            return []
        c = cost(usage)
        with lock:
            state["spent"] += c
            state["calls"] += 1
            uw.writerow({"file": name, "chunk": k, "chars": len(ch), "model_served": served, "finish_reason": finish_reason,
                         "prompt_tokens": usage.get("prompt_tokens", ""), "completion_tokens": usage.get("completion_tokens", ""),
                         "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", ""),
                         "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens", ""),
                         "prompt_cache_miss_tokens": usage.get("prompt_cache_miss_tokens", ""),
                         "cost_usd_est": round(c, 6), "cum_usd_est": round(state["spent"], 4)})
            uf.flush()
            if state["calls"] % 100 == 0:
                print(f"{state['calls']} calls; ~USD {state['spent']:.2f}", flush=True)
        if finish_reason == "error":  # network/API failure after 4 tries: no file, so a re-run asks again
            print("call failed:", stem, content[:160], flush=True)
            return []
        if finish_reason == "length" and len(ch) > 2000:
            trunc.write_text(content, encoding="utf-8")  # kept for audit; never parsed
            return [(name, stem, h) for h in split_half(ch)]  # ask again in two halves instead of losing records
        out.write_text(content, encoding="utf-8")
        return []

    print(f"{len(tasks)} chunks from {len(pre_rows)} docs; workers {WORKERS}", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        pending = {ex.submit(work, *t) for t in tasks}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                for t in f.result():
                    pending.add(ex.submit(work, *t))
    uf.close()
    if state["stopped"]:
        print("DeepSeek answered 402: the account balance is exhausted" if state.get("no_balance")
              else f"budget stop at ~USD {state['spent']:.2f}")
    finish(pre_rows, state["calls"], stopped=state["stopped"])


def finish(pre_rows, n_calls, stopped):
    p = HERE / "results" / "prefilter_log.csv"
    old = {r["file"]: r for r in csv.DictReader(p.open(encoding="utf-8"))} if p.exists() else {}
    old.update({r["file"]: r for r in pre_rows})
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "pages", "pages_matched", "chunks"])
        w.writeheader()
        w.writerows(old.values())
    print(f"{len(pre_rows)} docs this run; {sum(1 for r in pre_rows if r['chunks'])} with date-like pages; {n_calls} calls"
          + ("; STOPPED BY BUDGET" if stopped else ""))


if __name__ == "__main__":
    main()
