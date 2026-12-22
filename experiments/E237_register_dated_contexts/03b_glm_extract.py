"""E237 second pass (amendment A4): the same chunks, the same prompt, read by GLM through Claude Code.

usage: python -X utf8 03b_glm_extract.py --smoke MODEL OUTDIR   13 chunks of the four smoke documents
       python -X utf8 03b_glm_extract.py --go [--workers N] [--effort low] [--reverse]    every chunk of the corpus
out:   results/llm_raw_glm/<stem>__<sha1>.json, results/llm_usage_glm.csv   (smoke: results/smoke_20261222/OUTDIR/)
GLM is the PI's z.ai subscription. Its terms allow use inside supported tools only, so each call is a Claude Code print
session started with the PI's own launcher (claude-glm.bat), with no tools: the model can only return text. The key stays in
the launcher. Re-runnable: finished chunks are skipped; the run stops after five failures in a row (quota used up).
"""
import csv, hashlib, importlib.util, json, os, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ex", HERE / "03_llm_extract.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
BAT = Path.home() / ".local/bin/claude-glm.bat"
CWD = Path(tempfile.gettempdir()) / "e237_glm"  # an empty folder, so no project instructions are loaded
CWD.mkdir(exist_ok=True)
EFFORT = f" --effort {sys.argv[sys.argv.index('--effort') + 1]}" if "--effort" in sys.argv else ""
(CWD / "sys.txt").write_text(ex.SYSTEM + "\nReturn the JSON object only: no introduction, no code fence.", encoding="utf-8")
FIELDS = ["file", "chunk", "chars", "model", "ok", "input_tokens", "output_tokens", "thinking_tokens", "seconds", "error"]


def tasks_for(stems):
    out = []
    for stem in stems:
        pages = json.loads((ex.TXT_DIR / f"{stem}.json").read_text(encoding="utf-8"))["pages"]
        hit = [i for i, p in enumerate(pages) if ex.DATE_RX.search(p)]
        keep = sorted({j for i in hit for j in (i - 1, i, i + 1) if 0 <= j < len(pages)})
        out += [(stem, c) for c in (ex.chunks_of(pages, keep) if keep else [])]
    return out


def ask(text, model):
    env = {**os.environ, "GLM_NO_PROBE": "1", "GLM_MODEL": model}
    env.pop("ANTHROPIC_MODEL", None)
    cmd = (f'"{BAT}" -p --tools "" --strict-mcp-config --setting-sources project --no-session-persistence '
           f'--output-format json --system-prompt-file sys.txt{EFFORT}')
    p = subprocess.run(f"cmd /c \"{cmd}\"", input=text.encode("utf-8"), capture_output=True,
                       cwd=CWD, env=env, timeout=900)
    line = next((l for l in p.stdout.decode("utf-8", "replace").splitlines() if l.startswith("{") and '"result"' in l), "")
    if not line:
        return None, {}, (p.stdout + p.stderr).decode("utf-8", "replace")[-300:]
    j = json.loads(line)
    if j.get("is_error"):
        return None, j.get("usage", {}), str(j.get("result"))[:300]
    m = re.search(r"\{.*\}", j["result"], re.S)
    try:
        return json.loads(m.group(0)), j["usage"], ""
    except (AttributeError, json.JSONDecodeError):
        return None, j["usage"], "not JSON: " + j["result"][:200]


def main():
    if "--smoke" in sys.argv:
        model, name = sys.argv[sys.argv.index("--smoke") + 1:][:2]
        raw, log, workers = HERE / f"results/smoke_20261222/{name}/llm_raw", HERE / f"results/smoke_20261222/{name}/llm_usage.csv", 4
        tasks = tasks_for(["purbawidya_78", "berkalaarkeologi_4201", "amerta_3428", "amerta_15029"])
    elif "--go" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "glm-5.3-flash[1m]"
        raw, log = HERE / "results/llm_raw_glm", HERE / "results/llm_usage_glm.csv"
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
        tasks = tasks_for([Path(r["file"]).stem for r in csv.DictReader((HERE / "results/text_log.csv").open(encoding="utf-8")) if r["readable"] == "1"])
        if "--reverse" in sys.argv:  # a second process from the other end of the list, with its own log
            tasks, log = tasks[::-1], HERE / "results/llm_usage_glm_b.csv"
    else:
        sys.exit(__doc__)
    raw.mkdir(parents=True, exist_ok=True)
    lock, state, new = threading.Lock(), {"n": 0, "row": 0}, not log.exists()
    f = log.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    def work(t):
        stem, ch = t
        k = hashlib.sha1(ch.encode("utf-8")).hexdigest()[:12]
        out = raw / f"{stem}__{k}.json"
        if out.exists() or state["row"] >= 5:
            return
        t0, data, u, err = time.time(), None, {}, ""
        for _ in range(2):  # one retry
            try:
                data, u, err = ask(ch, model)
            except subprocess.TimeoutExpired:
                err = "timeout"
            if data is not None:
                break
            time.sleep(5)
        with lock:
            state["n"] += 1
            state["row"] = 0 if data is not None else state["row"] + 1
            w.writerow({"file": stem, "chunk": k, "chars": len(ch), "model": model, "ok": int(data is not None),
                        "input_tokens": u.get("input_tokens", ""), "output_tokens": u.get("output_tokens", ""),
                        "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", ""),
                        "seconds": round(time.time() - t0, 1), "error": re.sub(r"[A-Za-z0-9.]{32,}", "<masked>", err)})
            f.flush()
            if state["n"] % 100 == 0:
                print(state["n"], "calls", time.strftime("%H:%M:%S"), flush=True)
        if data is not None:
            out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    print(len(tasks), "chunks;", model, "; workers", workers, flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, tasks))
    done = sum((raw / f"{s}__{hashlib.sha1(c.encode('utf-8')).hexdigest()[:12]}.json").exists() for s, c in tasks)
    print("finished", done, "of", len(tasks), "; STOPPED after five failures in a row" if state["row"] >= 5 else "")


if __name__ == "__main__":
    main()
