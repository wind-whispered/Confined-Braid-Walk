"""A few minutes with one real model before the full run of run_agent_memory.py.

    python test_agent_api.py

It asks which models the key can use, sends two small requests, and then runs every part of the experiment once
at a very small size (about 130 requests, live, no Batch).  Everything shown on the screen is also written to
test_report.txt in a new folder under test_agents/; send that folder back.  No key is written anywhere.
"""

# ======================= 只需要改这一段 / edit only this block =======================
MODEL = "deepseek"     # 测哪个模型: "gpt"、"deepseek" 或 "qwen"
API_KEY = ""           # 把密钥粘贴在引号里；留空则读取旁边的 agent_api.txt 或环境变量
BASE_URL = ""          # 留空用默认地址；换地域或中转平台时填，例如 "https://api.example.com/v1"
MODEL_NAME = ""        # 留空用默认模型名；平台上名字不同时填
SPEND_LIMIT = 4.0      # 这次测试最多花多少美元（到了就停）；预计 deepseek 约 0.1、qwen 约 0.03、gpt 约 3–4
TEST_BATCH = False     # True: 另外提交一个 8 个请求的 Batch（只对 gpt 有意义，可能要等几十分钟）
SAVE_SETTINGS = True   # True: 把测试通过的地址、模型名和参数写进 agent_models.json，正式运行直接沿用
# ====================================================================================

import argparse
import collections
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import run_agent_memory as ram  # noqa: E402
from braidwalk import agent_tasks as at  # noqa: E402


def key_note(model: str, key: str) -> str:
    """What the beginning of the key says about the service it belongs to (the key itself is never shown)."""
    if model == "qwen":
        return "starts with sk-ws-, as keys of QwenCloud do" if key.startswith("sk-ws-") else (
            "WARNING: does NOT start with sk-ws-, as keys of QwenCloud do; is the key of another model still pasted in API_KEY?")
    if key.startswith("sk-ws-"):
        return f"WARNING: starts with sk-ws-, which is a QwenCloud key, but MODEL is '{model}'"
    if model == "deepseek" and key.startswith(("sk-proj-", "sk-svcacct-")):
        return "WARNING: looks like an OpenAI key, but MODEL is 'deepseek'"
    return "form as expected"


class Tee:
    """Writes everything printed to the screen into the report as well."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, path.open("w", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def heading(text: str) -> None:
    print(f"\n===== {text} =====", flush=True)


def shown_choices(record: dict) -> tuple[int, int, int, int]:
    """(right, total) over the choices whose log line the model was given, and over those it was not given."""
    truth, answer, readable = record["truth"], record["answer"] or {}, record.get("readable") or []
    given = answer.get("options") if isinstance(answer.get("options"), list) else []
    right = [at.as_track(answer.get("track")) == truth["track"]]
    right += [len(given) > i and at.as_number(given[i]) == option for i, option in enumerate(truth["options"])]
    seen = [ok for ok, visible in zip(right, readable) if visible]
    unseen = [ok for ok, visible in zip(right, readable) if not visible]
    return sum(seen), len(seen), sum(unseen), len(unseen)


def summary(store: "ram.Store", settings: dict, began: float) -> None:
    records = list(store.records.values())
    if not records:
        print("no request was answered")
        return
    heading("calls, tokens and time, by part and kind of call")
    print(f"{'part':<10}{'kind':<11}{'calls':>6}{'valid':>6}  {'input tokens: mean / max / estimate':<36}{'output: mean / max / limit':<28}"
          f"{'reasoning: mean / max':<23}{'s per call':>10}  finish reasons")
    groups = collections.defaultdict(list)
    for record in records:
        groups[(record["part"], record["kind"])].append(record)
    for (part, kind), rows in groups.items():
        mean = lambda key: sum(r.get(key) or 0 for r in rows) / len(rows)
        top = lambda key: max(r.get(key) or 0 for r in rows)
        finish = dict(collections.Counter(r["finish"] for r in rows))
        tokens_in = "%.0f / %d / %.0f" % (mean("in"), top("in"), mean("estimated_in"))
        tokens_out = "%.0f / %d / %d" % (mean("out"), top("out"), rows[0]["max_out"])
        reasoning = "%.0f / %d" % (mean("reasoning"), top("reasoning"))
        print(f"{part:<10}{kind:<11}{len(rows):>6}{sum(r['valid'] for r in rows):>6}  {tokens_in:<36}{tokens_out:<28}"
              f"{reasoning:<23}{mean('seconds'):>10.1f}  {finish}")
    total_in, total_estimate = sum(r["in"] for r in records), sum(r.get("estimated_in", 0) for r in records if r["in"])
    print(f"input tokens counted by the service / estimated by the program: {total_in} / {total_estimate}"
          + (f" = {total_in / total_estimate:.2f}" if total_estimate else ""))
    print(f"output tokens: {sum(r['out'] for r in records)}, of which reasoning: {sum(r['reasoning'] for r in records)}")
    print(f"cost of this test at the listed prices (${settings['price_in']}/${settings['price_out']} per million tokens): ${store.spent:.3f}")
    print(f"time: {time.time() - began:.0f} s for {len(records)} calls")
    print(f"models that answered: {dict(collections.Counter(r.get('served', '') for r in records))}")

    heading("answers (few jobs: this shows whether the model reads the log, not the result of the experiment)")
    for part in ("window", "retention", "rolling", "loop"):
        rows = [r for r in records if r["part"] == part and r["kind"] in ("report", "checkpoint")]
        if not rows:
            continue
        valid = [r for r in rows if r["valid"]]
        stage = sum(at.as_number((r["answer"] or {}).get("stage")) == r["truth"]["stage"] for r in valid)
        counts = [shown_choices(r) for r in valid]
        seen_right, seen, unseen_right, unseen = (sum(c[i] for c in counts) for i in range(4))
        print(f"{part:<10} answers read {len(valid)}/{len(rows)}; stage right {stage}/{len(valid)}; "
              f"choices whose line was shown: {seen_right}/{seen} right; choices not shown (must be guessed): {unseen_right}/{unseen} right")
    acks = [r for r in records if r["kind"] == "ack"]
    if acks:
        right = sum(r["valid"] and at.as_number(r["answer"].get("stage")) == r["truth"]["stage"] for r in acks)
        print(f"{'loop':<10} acknowledgements with the right stage: {right}/{len(acks)}")

    heading("examples of answers")
    for record in [r for r in records if r["kind"] == "report"][:4]:
        print(f"{record['id']}\n   truth  {record['truth']}\n   answer {record['answer']}   lines shown for (track, options): {record.get('readable')}")
    heading("memories written (rolling part)")
    for record in [r for r in records if r["kind"] == "memory"]:
        text = at.clip((record["answer"] or {}).get("memory", "")) if record["valid"] else "(no answer)"
        scored = at.text_states(text, record["truth"])
        print(f"{record['id']}  truth {record['truth']}\n   {text!r}\n   scored as stating: stage {scored['stage_stated']}, track {scored['track_stated']}, "
              f"latest option {scored['last_option_stated']}")
    heading("notes written (loop part, own note)")
    notes = [r for r in records if r["part"] == "loop" and r["condition"] == "notes" and r["valid"] and (r["answer"] or {}).get("note")]
    asked = sum(r["part"] == "loop" and r["condition"] == "notes" for r in records)
    print(f"a note was written in {len(notes)} of {asked} calls")
    for record in notes[:8]:
        print(f"{record['id']}  truth {record['truth']}\n   {at.clip(record['answer']['note'])!r}")
    bad = [r for r in records if not r["valid"]]
    heading(f"answers that could not be read: {len(bad)}")
    for record in bad[:8]:
        print(f"{record['id']}  finish '{record['finish']}'  error '{record['error']}'\n   reply: {record.get('raw', '')}")


def main() -> None:
    began = time.time()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    out = ROOT / "test_agents" / f"{MODEL}_{time.strftime('%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, out / "test_report.txt")
    config = ram.models_config()
    if MODEL not in config:
        raise SystemExit(f"MODEL must be one of gpt, deepseek, qwen (it is '{MODEL}')")
    settings = config[MODEL]
    if BASE_URL.strip():
        settings["base_url"] = BASE_URL.strip()
    if MODEL_NAME.strip():
        settings["model"], settings["expect"] = MODEL_NAME.strip(), ""        # the name that answers is reported below
    settings["cap"] = float(SPEND_LIMIT)
    if API_KEY.strip() and settings.get("key_env"):
        os.environ[settings["key_env"][0]] = API_KEY.strip()
    heading("test of one model")
    print(f"time {time.strftime('%Y-%m-%d %H:%M:%S')}; Python {platform.python_version()} on {platform.system()}")
    print(f"model '{MODEL}': endpoint {settings.get('base_url')}, model name {settings.get('model')}, spending limit ${SPEND_LIMIT}")
    print(f"interface: {settings.get('api', 'chat completions')}; request settings: {settings.get('extra')}; output limits: {settings.get('max_out')}")
    print("key: " + ("pasted in this file" if API_KEY.strip() else "from agent_api.txt or the environment") + " (never written to any output)")

    if MODEL != "mock":
        heading("1. connection, model name and settings")
        try:
            probe = ram.Client(MODEL, settings, ram.read_keys(ROOT / "agent_api.txt"))
            print(f"key: {len(probe.key)} characters, {key_note(MODEL, probe.key)}")
            if not ram.find_endpoint(probe):
                print("   the key was refused: check that API_KEY holds the key of this model, whole and without spaces, and that it has not been deleted")
            outcomes = ram.command_ping(argparse.Namespace(models=[MODEL], keys=None), config) or {}
        except SystemExit as stop:
            print(f"STOP: {stop}\n      (simplest: paste the key between the quotes of API_KEY at the top of test_agent_api.py)")
            return
        if not any(result["valid"] for result in outcomes.get(MODEL, [])):
            print("\nSTOP: no request was answered in a readable way, so the parts below were not run. Send this report back.")
            return
        expect = str(settings.get("expect") or "").lower()
        others = sorted({result.get("served", "") for result in outcomes.get(MODEL, []) if result.get("served") and expect not in result["served"].lower()})
        if expect and others:
            print(f"\nSTOP: the requests were answered by {others}, not by '{settings['model']}'. Put the right name in MODEL_NAME "
                  f"at the top of this file (see the list of names above) and run the test again.")
            return

    heading("2. every part once at a very small size (live requests)")
    ram.command_run(argparse.Namespace(models=[MODEL], parts=["window", "retention", "rolling", "loop"], scale="test", out=out,
                                       keys=None, match=None, no_batch=True), config)
    store = ram.Store(out, MODEL, settings)
    print(f"earlier calls in the loop part were given as: {settings.get('history', 'native')} "
          f"({'tool-call and tool messages' if settings.get('history', 'native') == 'native' else 'text in one message'})")
    summary(store, settings, began)

    if TEST_BATCH and settings.get("batch") and MODEL != "mock":
        heading("3. a small batch (waits until the service has answered it)")
        try:
            client = ram.Client(MODEL, settings, ram.read_keys(ROOT / "agent_api.txt"))
            batch_store = ram.Store(out, MODEL + "-batch", settings)
            units = ram.window_units(ram.SCALES["test"], settings)[:8]
            ram.run_batch(client, batch_store, units, ram.logger(out), out, "batchtest")
            done = list(batch_store.records.values())
            print(f"batch: {sum(r['valid'] for r in done)}/{len(units)} answers read; "
                  f"models that answered: {dict(collections.Counter(r.get('served', '') for r in done))}")
        except (ram.Stop, Exception) as problem:                              # the report must be finished either way
            print(f"batch test failed: {type(problem).__name__}: {ram.scrub(str(problem))[:500]}")

    served = collections.Counter(r.get("served", "") for r in store.records.values() if r.get("served"))
    if SAVE_SETTINGS and MODEL != "mock" and not store.halted and any(r["valid"] for r in store.records.values()):
        path = ROOT / "agent_models.json"
        stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        entry = stored.setdefault(MODEL, {})
        entry.update({key: settings[key] for key in ("base_url", "model", *ram.SETTING_KEYS) if key in settings})
        entry["version"] = ram.SETTINGS_VERSION
        if MODEL_NAME.strip() and served:
            entry["expect"] = served.most_common(1)[0][0].lower()             # the full run stops if another model answers
        path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        heading("settings written to agent_models.json for the full run")
        print(json.dumps({MODEL: entry}, indent=2))
    heading("finished")
    print(f"Send back the folder {out.relative_to(ROOT)} (test_report.txt and the answers; it holds no key).")


if __name__ == "__main__":
    main()
