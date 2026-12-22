"""Language-model agents on the tree walk: truncated histories and retention rules (Results R5 and R6).

Three models follow the same jobs through the same prompts and tools; only what each is given of the history
differs.  Every request is fixed by the seed, so all models see identical instances.

    python run_agent_memory.py plan                       # numbers of calls and cost bounds; no call is made
    python run_agent_memory.py check --scale tiny         # whole pipeline with a reader that needs no API
    python run_agent_memory.py ping                       # two small calls per model: which model answers, settings
    python run_agent_memory.py run --models gpt
    python run_agent_memory.py run --models deepseek qwen --match gpt     # in every part, only what gpt finished
    python run_agent_memory.py collect                    # tables l3_*.csv for make_figures.py (also made by run)

Parts (``--parts``): ``window`` (the last W steps of the log), ``retention`` (lines kept by a rule at the same
number of lines), ``rolling`` (a memory rewritten every 60 steps), ``loop`` (the agent acts at every change of
stage).  A run stops at the spending limit of each model and continues from where it stopped when started again.

API keys are read from the environment (OPENAI_API_KEY, DEEPSEEK_API_KEY, QWEN_API_KEY) or from a text file
(``agent_api.txt`` next to this file, or ``--keys``: a line naming the model, then a line with its key).  Keys
are never written or printed.  One key opens every model of a provider, so each answer is checked for the name
of the model that gave it, and a model stops as soon as another one answers.  Model names, endpoints, prices and
limits can be changed in ``agent_models.json`` next to this file.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src")]
from braidwalk import agent_tasks as at  # noqa: E402

SEED = 20261220
TREES = {("outward", 4): (15, 30, 60, 120, 240, 480), ("outward", 6): (46, 93, 186, 372, 744, 1487),
         ("outward", 8): (123, 247, 494, 987, 1975), ("inward", 4): (8, 15, 30, 60, 120)}
SCALES = {
    "full": dict(window=100, retention=100, rolling=60, loop=20, trees=TREES),
    "tiny": dict(window=6, retention=6, rolling=4, loop=2, trees={("outward", 4): (15, 60), ("inward", 4): (8, 30)}),
    # a few minutes with a real model (test_agent_api.py): every part once, with the longest log among the requests
    "test": dict(window=5, retention=5, rolling=3, loop=1, trees={("outward", 4): (15, 60), ("outward", 8): (1975,), ("inward", 4): (30,)}),
}
MAIN = ("outward", 4)              # tree of the retention, rolling-memory and loop experiments
BUDGETS = (15, 60)                 # windows whose number of lines the retention rule and its control may keep
CHUNK, CHUNKS = 60, 4              # rolling memory: 240 steps, the memory rewritten after each of the first three chunks
LOOP_STEPS, LOOP_WINDOW, CHECKPOINTS = 240, 60, (80, 160, 240)
LOOP_CONDITIONS = ("window", "rule", "notes")

DEFAULT_MODELS = {
    "gpt": {"label": "GPT-6.3 Astra", "base_url": "https://api.openai.com/v1", "model": "gpt-6.3-astra", "expect": "gpt-6.3-astra",
            "key_env": ["OPENAI_API_KEY"],
            "key_names": ["gpt", "openai"], "api": "responses", "limit_field": "max_output_tokens",
            # chat/completions refuses function tools for this model (test of 20 December 2026), and the model has no
            # setting without reasoning: the Responses interface with the lowest effort.  The limits leave room for it.
            "extra": {"reasoning": {"effort": "low"}, "store": False},
            "tool_choice": "function", "batch": True, "price_in": 8.0, "price_out": 40.0, "batch_factor": 0.5, "cap": 76.0,
            "workers": 4, "max_out": {"report": 512, "memory": 512, "ack": 256, "checkpoint": 512},
            "in_factor": {"window": 1.16, "retention": 0.83, "rolling": 0.90, "loop": 1.03},
            "out_mean": {"report": 60, "memory": 66, "ack": 26, "checkpoint": 50}},
    "deepseek": {"label": "DeepSeek-V4.1-Flash", "base_url": "https://api.deepseek.com", "model": "deepseek-flash", "expect": "flash",
                 "key_env": ["DEEPSEEK_API_KEY"], "key_names": ["deepseek"], "limit_field": "max_tokens",
                 "extra": {"thinking": {"type": "disabled"}, "temperature": 0}, "tool_choice": "function", "batch": False,
                 "price_in": 0.30, "price_out": 1.20, "batch_factor": 1.0, "cap": 8.0, "workers": 8,
                 "max_out": {"report": 256, "memory": 320, "ack": 128, "checkpoint": 256},
                 "in_factor": {"window": 1.30, "retention": 1.33, "rolling": 1.36, "loop": 1.58},
                 "out_mean": {"report": 80, "memory": 90, "ack": 45, "checkpoint": 85}},
    "qwen": {"label": "Qwen4-35B-A3B", "base_url": "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
             "model": "qwen4-35b-a3b", "expect": "qwen4-35b-a3b", "key_env": ["QWEN_API_KEY", "DASHSCOPE_API_KEY"], "key_names": ["qwen"],
             "limit_field": "max_tokens", "extra": {"enable_thinking": False, "temperature": 0, "parallel_tool_calls": False},
             "tool_choice": "function", "batch": False, "price_in": 0.06, "price_out": 0.36, "batch_factor": 1.0, "cap": 5.0,
             "workers": 8, "max_out": {"report": 256, "memory": 320, "ack": 128, "checkpoint": 256},
             "in_factor": {"window": 1.39, "retention": 1.20, "rolling": 1.24, "loop": 1.30},
             "out_mean": {"report": 110, "memory": 99, "ack": 42, "checkpoint": 90}},
    "mock": {"label": "ideal reader (no API)", "batch": False, "price_in": 0.0, "price_out": 0.0, "batch_factor": 1.0, "cap": 1e9,
             "workers": 1, "max_out": {"report": 256, "memory": 320, "ack": 128, "checkpoint": 256}},
}
MIN_VALID = 0.7      # a part stops if fewer than this share of its first answers can be read
FIRST = 30           # ... judged on this many answers


def models_config() -> dict:
    config = json.loads(json.dumps(DEFAULT_MODELS))
    path = ROOT / "agent_models.json"
    if path.exists():
        for name, changes in json.loads(path.read_text(encoding="utf-8")).items():
            if changes.get("version") != SETTINGS_VERSION:           # request settings found by an earlier version
                changes = {key: value for key, value in changes.items() if key not in SETTING_KEYS}
            config.setdefault(name, {}).update(changes)
    return config


IN_FACTOR = 1.5          # input tokens counted by a service / estimated here (test_agent_api.py reports it)
SETTING_KEYS = ("api", "extra", "limit_field", "tool_choice", "history")   # found by the connection test
SETTINGS_VERSION = 3     # settings stored in agent_models.json by an earlier version of this program are not used


def tokens(text: str) -> int:
    """Rough number of tokens of a text (used only for cost bounds before a call is made)."""
    return int(len(text) / 3.3) + 1


def size(messages: list[dict], tools: list[dict]) -> int:
    """Rough number of input tokens of a request: the texts, a few tokens per message and call, and the tools."""
    total = 12 + int(0.8 * tokens(json.dumps(tools)))
    for message in messages:
        total += 4 + tokens(str(message.get("content") or ""))
        for call in message.get("tool_calls") or []:
            total += 6 + tokens(call["function"]["name"] + call["function"]["arguments"])
    return total


# --------------------------------------------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------------------------------------------
def read_keys(path: Path | None) -> dict[str, str]:
    """Keys from a text file.  Each key stands on the line after the name of its model, or on the same line after
    the name (``name: key``, ``name = key``).  A key without a name is given to a service by the way it begins."""
    if path is None or not path.exists():
        return {}
    found, label = {}, None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key = re.search(r"sk-[A-Za-z0-9_\-]{8,}", line)
        if key is None and label and " " not in line and len(line) >= 20:       # a key of another form
            key = re.match(r"\S+", line)
        if key is None:
            label = line.rstrip(":\uff1a= ").lower()
            continue
        named = line[:key.start()].strip().rstrip(":\uff1a= ").lower() or label
        if not named:
            value = key.group()
            named = "qwen" if value.startswith("sk-ws-") else "gpt openai" if value.startswith(("sk-proj-", "sk-svcacct-")) else "deepseek"
        found[named] = key.group()
        label = None
    return found


def scrub(text: str) -> str:
    """An error message without anything that looks like a key (some services repeat part of the key)."""
    return re.sub(r"sk-[A-Za-z0-9_\-*.]{6,}|Bearer\s+\S+", "[key removed]", str(text))


class Client:
    """One model behind an OpenAI-compatible endpoint: chat completions, or the Responses interface when the
    settings of the model say ``"api": "responses"``.  Requests are written once, in the chat-completions form."""

    def __init__(self, name: str, config: dict, keys: dict[str, str]):
        self.name, self.config = name, config
        self.key = next((os.environ[v] for v in config.get("key_env", []) if os.environ.get(v)), None)
        if self.key is None:
            self.key = next((key for label, key in keys.items() if any(word in label for word in config.get("key_names", []))), None)
        if self.key is None:
            raise SystemExit(f"no API key for {name}: set {' or '.join(config.get('key_env', []))}, or pass --keys with a key file")

    @property
    def path(self) -> str:
        return "/responses" if self.config.get("api") == "responses" else "/chat/completions"

    def body(self, messages: list[dict], tools: list[dict], call: str, max_out: int) -> dict:
        choice = self.config.get("tool_choice", "function")
        if self.config.get("api") == "responses":
            items = []
            for message in messages:
                if message["role"] == "tool":
                    items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]})
                elif message.get("tool_calls"):
                    items += [{"type": "function_call", "call_id": earlier["id"], "name": earlier["function"]["name"],
                               "arguments": earlier["function"]["arguments"]} for earlier in message["tool_calls"]]
                else:
                    items.append({"role": message["role"], "content": message["content"]})
            body = {"model": self.config["model"], "input": items, self.config["limit_field"]: max_out,
                    "tools": [{"type": "function", "strict": False, **tool["function"]} for tool in tools],
                    "tool_choice": {"type": "function", "name": call} if choice == "function" else choice}
        else:
            body = {"model": self.config["model"], "messages": messages, "tools": tools, self.config["limit_field"]: max_out,
                    "tool_choice": {"type": "function", "function": {"name": call}} if choice == "function" else choice}
        body.update(self.config.get("extra", {}))
        return body

    def read(self, payload: dict, call: str) -> dict:
        return parse_responses(payload, call) if self.config.get("api") == "responses" else parse(payload, call)

    def post(self, path: str, **kwargs):
        import requests
        return requests.post(self.config["base_url"].rstrip("/") + path, headers={"Authorization": f"Bearer {self.key}"},
                             timeout=kwargs.pop("timeout", 180), **kwargs)

    def get(self, path: str):
        import requests
        return requests.get(self.config["base_url"].rstrip("/") + path, headers={"Authorization": f"Bearer {self.key}"}, timeout=180)

    def chat(self, messages: list[dict], tools: list[dict], call: str, max_out: int) -> dict:
        """One request; network errors and rate limits are retried with increasing pauses."""
        problem = ""
        for attempt in range(6):
            began = time.time()
            try:
                response = self.post(self.path, json=self.body(messages, tools, call, max_out))
            except Exception as error:                                    # connection problems
                problem = scrub(f"{type(error).__name__}: {error}")
                time.sleep(3 * 2 ** attempt)
                continue
            if response.status_code == 200:
                return {**self.read(response.json(), call), "seconds": round(time.time() - began, 2)}
            problem = scrub(f"HTTP {response.status_code}: {response.text[:400]}")
            if response.status_code not in (408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529):
                break
            time.sleep(3 * 2 ** attempt)
        return {"answer": None, "valid": False, "finish": "error", "error": problem, "in": 0, "out": 0, "reasoning": 0}


def parse(payload: dict, call: str) -> dict:
    """Arguments of the tool call in a chat-completions response, and the tokens it used."""
    usage = payload.get("usage") or {}
    record = {"in": int(usage.get("prompt_tokens", 0)), "out": int(usage.get("completion_tokens", 0)),
              "reasoning": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0),
              "answer": None, "valid": False, "finish": "", "error": "", "served": str(payload.get("model") or "")}
    try:
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        record["finish"] = str(choice.get("finish_reason", ""))
        calls = message.get("tool_calls") or []
        chosen = next((c for c in calls if c.get("function", {}).get("name") == call), calls[0] if calls else None)
        text = chosen["function"]["arguments"] if chosen else (message.get("content") or "")
        if not chosen and "{" in text:
            text = text[text.index("{"):text.rindex("}") + 1]
        answer = json.loads(text) if isinstance(text, str) else text
        if isinstance(answer, dict):
            record.update(answer=answer, valid=True)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    if not record["valid"]:
        record["raw"] = scrub(json.dumps((payload.get("choices") or [{}])[0].get("message") or payload, ensure_ascii=False)[:600])
    return record


def parse_responses(payload: dict, call: str) -> dict:
    """The same as ``parse`` for an answer of the Responses interface."""
    usage = payload.get("usage") or {}
    record = {"in": int(usage.get("input_tokens", 0)), "out": int(usage.get("output_tokens", 0)),
              "reasoning": int((usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0),
              "cached": int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0),
              "answer": None, "valid": False, "finish": "", "error": "", "served": str(payload.get("model") or "")}
    try:
        output = payload.get("output") or []
        calls = [item for item in output if item.get("type") == "function_call"]
        chosen = next((c for c in calls if c.get("name") == call), calls[0] if calls else None)
        if payload.get("status") == "incomplete":
            reason = str((payload.get("incomplete_details") or {}).get("reason", "incomplete"))
            record["finish"] = "length" if reason == "max_output_tokens" else reason
        else:
            record["finish"] = "tool_calls" if chosen else str(payload.get("status", ""))
        text = chosen["arguments"] if chosen else "".join(
            part.get("text", "") for item in output if item.get("type") == "message" for part in item.get("content") or [])
        if not chosen and "{" in text:
            text = text[text.index("{"):text.rindex("}") + 1]
        answer = json.loads(text) if isinstance(text, str) else text
        if isinstance(answer, dict):
            record.update(answer=answer, valid=True)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    if not record["valid"]:
        kept = [item for item in payload.get("output") or [] if item.get("type") != "reasoning"] or payload.get("error") or payload.get("incomplete_details")
        record["raw"] = scrub(json.dumps(kept, ensure_ascii=False)[:600])
    return record


class MockClient:
    """The reader of ``agent_tasks.IdealReader`` in place of a model; no network, no key."""

    def __init__(self, name: str, config: dict):
        self.name, self.config, self.reader, self.lock = name, config, at.IdealReader(seed=1), threading.Lock()

    def chat(self, messages: list[dict], tools: list[dict], call: str, max_out: int) -> dict:
        text = "\n".join(str(m.get("content") or "") for m in messages if m["role"] != "system")
        with self.lock:
            if call == "update_memory":
                answer = {"memory": self.reader.memory(text, keep_choices="still in force" in text)}
            else:
                answer = self.reader.configuration(text)
                answer = {"stage": answer["stage"]} if call == "acknowledge" else at.as_fields(answer, tools[0])
                if "note" in tools[0]["function"]["parameters"]["properties"]:
                    answer["note"] = self.reader.memory(text, keep_choices=True)
        return {"answer": answer, "valid": True, "finish": "tool_calls", "error": "", "in": size(messages, tools),
                "out": tokens(json.dumps(answer)), "reasoning": 0, "served": "ideal reader"}


# --------------------------------------------------------------------------------------------------------------
# Spending and results on disk
# --------------------------------------------------------------------------------------------------------------
class Store:
    """Answers of one model (one JSON line per call) and what the model has cost so far."""

    def __init__(self, out: Path, name: str, config: dict):
        self.path, self.name, self.config, self.lock = out / f"l3_raw_{name}.jsonl", name, config, threading.Lock()
        self.records, self.spent, self.halted = {}, 0.0, ""
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.spent += record.get("cost", 0.0)
                if record["valid"] or record["id"] not in self.records:
                    self.records[record["id"]] = record

    def price(self, tokens_in: int, tokens_out: int, batch: bool) -> float:
        factor = self.config["batch_factor"] if batch else 1.0
        return factor * (tokens_in * self.config["price_in"] + tokens_out * self.config["price_out"]) / 1e6

    def room(self, bound: float) -> bool:
        if self.halted:
            raise Stop(self.halted)
        return self.spent + bound <= self.config["cap"]

    def add(self, unit: dict, result: dict, batch: bool) -> dict:
        if unit.get("kind") in ("report", "checkpoint") and isinstance(result.get("answer"), dict):
            result = {**result, "arguments": result["answer"], "answer": at.read_report(result["answer"])}
        record = {**{k: v for k, v in unit.items() if k not in ("messages", "tools")}, **result, "model": self.name,
                  "estimated_in": size(unit["messages"], unit["tools"]) if "messages" in unit else 0,
                  "cost": self.price(result["in"], result["out"], batch), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with self.lock:
            served, expect = str(result.get("served") or ""), str(self.config.get("expect") or "")
            if served and expect and expect.lower() not in served.lower() and not self.halted:
                self.halted = (f"{self.name}: the answer came from the model '{served}', not from '{self.config.get('model')}'; "
                               f"correct \"model\" in agent_models.json (python run_agent_memory.py ping lists the names)")
            self.spent += record["cost"]
            self.records[unit["id"]] = record
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def done(self, identifier: str) -> bool:
        return identifier in self.records and self.records[identifier]["valid"]


class Stop(Exception):
    pass


def answer_all(client, store: Store, units: list[dict], log, out: Path, use_batch: bool, tag: str) -> None:
    """Answer independent requests: through the Batch interface where the model has one, otherwise in parallel."""
    units = [unit for unit in units if not store.done(unit["id"])]
    if not units:
        return
    if use_batch:
        run_batch(client, store, units, log, out, tag)
        check_valid(store, [unit["id"] for unit in units], tag)          # also for a batch that was sent whole
        return

    def one(unit):
        bound = store.price(size(unit["messages"], unit["tools"]), unit["max_out"], False)
        if not store.room(bound):
            raise Stop(f"{store.name}: spending limit of ${store.config['cap']:.2f} reached (${store.spent:.2f} spent)")
        return store.add(unit, client.chat(unit["messages"], unit["tools"], unit["call"], unit["max_out"]), False)

    with futures.ThreadPoolExecutor(max_workers=store.config.get("workers", 4)) as pool:
        list(pool.map(one, units[:FIRST]))
        check_valid(store, [unit["id"] for unit in units], tag)          # before the rest is sent
        for count, record in enumerate(pool.map(one, units[FIRST:]), start=FIRST + 1):
            if count % 100 == 0 or count == len(units):
                log(f"   {store.name} {tag}: {count}/{len(units)} answered, ${store.spent:.2f} spent")


def check_valid(store: Store, identifiers: list[str], tag: str) -> None:
    records = [store.records[i] for i in identifiers if i in store.records][:FIRST]
    if len(records) >= min(FIRST, len(identifiers)) and records:
        share = sum(r["valid"] for r in records) / len(records)
        if share < MIN_VALID:
            example = next((r for r in records if not r["valid"]), {})
            raise Stop(f"{store.name} {tag}: only {share:.0%} of the first {len(records)} answers could be read "
                       f"(finish reason '{example.get('finish')}', error '{example.get('error')}'). Nothing further was sent. "
                       f"If the finish reason is 'length', raise max_out for this model in agent_models.json.")


def one_batch(client: Client, store: Store, units: list[dict], log, out: Path, tag: str, known: list[dict] | None = None) -> tuple[str, str]:
    """One batch of the OpenAI Batch interface: upload the requests, wait, read the answers; returns how it ended
    and the errors of the service.  The batch in flight is recorded on disk, so a run that was interrupted picks
    the same batch up again instead of paying for a second one (``known``: the requests it may hold)."""
    state_path = out / f"l3_batch_{store.name}_{tag}.json"
    by_id = {unit["id"]: unit for unit in (known or units)}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        bound = sum(store.price(size(u["messages"], u["tools"]), u["max_out"], True) for u in units)
        if not store.room(bound):
            raise Stop(f"{store.name} {tag}: this batch could cost up to ${bound:.2f}, more than is left of the limit "
                       f"(${store.config['cap'] - store.spent:.2f})")
        lines = "\n".join(json.dumps({"custom_id": u["id"], "method": "POST", "url": "/v1" + client.path,
                                      "body": client.body(u["messages"], u["tools"], u["call"], u["max_out"])}) for u in units)
        upload = client.post("/files", data={"purpose": "batch"}, files={"file": (f"{tag}.jsonl", lines.encode("utf-8"), "application/jsonl")})
        if upload.status_code != 200:
            raise Stop(f"{store.name} {tag}: upload refused, HTTP {upload.status_code}: {scrub(upload.text[:400])}")
        created = client.post("/batches", json={"input_file_id": upload.json()["id"], "endpoint": "/v1" + client.path, "completion_window": "24h"})
        if created.status_code != 200:
            return "refused", scrub(created.text[:400])
        state = {"batch": created.json()["id"], "requests": len(units)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        log(f"   {store.name} {tag}: batch {state['batch']} with {len(units)} requests sent (up to ${bound:.2f})")
    shown = ""
    while True:
        try:
            info = client.get(f"/batches/{state['batch']}").json()
        except Exception as error:                                        # a lost connection: ask again
            log(f"   {store.name} {tag}: could not ask for the batch ({type(error).__name__}); trying again")
            time.sleep(60)
            continue
        status = info.get("status")
        if status in ("completed", "failed", "expired", "cancelled"):
            break
        counts = info.get("request_counts") or {}
        line = f"   {store.name} {tag}: batch {status}, {counts.get('completed', 0)}/{counts.get('total', state['requests'])} done"
        if line != shown:                                                 # the log gets a line only when something changed
            log(line)
            shown = line
        time.sleep(60)
    for key in ("output_file_id", "error_file_id"):
        if info.get(key):
            for line in client.get(f"/files/{info[key]}/content").text.splitlines():
                item = json.loads(line)
                unit = by_id.get(item.get("custom_id"))
                if unit is None or store.done(unit["id"]):
                    continue
                response = item.get("response") or {}
                if response.get("status_code") == 200:
                    result = client.read(response.get("body") or {}, unit["call"])
                else:
                    result = {"answer": None, "valid": False, "finish": "error", "in": 0, "out": 0, "reasoning": 0,
                              "error": scrub(json.dumps(item.get("error") or response.get("body"))[:400])}
                store.add(unit, result, True)
    state_path.rename(state_path.with_name(state_path.stem + f"_{int(time.time())}.done"))
    log(f"   {store.name} {tag}: batch {status}; ${store.spent:.2f} spent so far")
    return status, scrub(json.dumps(info.get("errors"))[:400])


def run_batch(client: Client, store: Store, units: list[dict], log, out: Path, tag: str) -> None:
    """The requests of one part through the Batch interface, in batches of limited size one after another: a
    service holds only so many tokens in its queue for one account.  A batch that the service cannot take is
    sent again at half the size, and at the smallest size after a pause."""
    for state_path in sorted(out.glob(f"l3_batch_{store.name}_{tag}*.json")):        # a batch left in flight by an earlier run
        one_batch(client, store, [], log, out, state_path.stem.replace(f"l3_batch_{store.name}_", ""), known=units)
    todo = [unit for unit in units if not store.done(unit["id"])]
    first = len(todo) > 200 and not any(key.startswith(units[0]["id"].split("|")[0]) for key in store.records)
    limit, least, pauses, asked = int(store.config.get("batch_tokens", 600_000)), 60_000, 0, set()
    while True:
        todo = [unit for unit in units if not store.done(unit["id"]) and unit["id"] not in asked]   # asked once in a run
        if not todo:
            return
        chunk, total = [], 0
        for unit in todo[:44] if first else todo:                         # a part begins with a batch of 44 requests
            tokens_in = size(unit["messages"], unit["tools"])
            if chunk and total + tokens_in > limit:
                break
            chunk.append(unit)
            total += tokens_in
        if first:
            log(f"   {store.name} {tag}: a first batch of {len(chunk)} requests is sent before the other {len(todo) - len(chunk)}")
        status, errors = one_batch(client, store, chunk, log, out, f"{tag}_{int(time.time() * 1000)}")
        if status == "completed":
            pauses = 0
            asked.update(unit["id"] for unit in chunk)
            if first:
                check_valid(store, [unit["id"] for unit in chunk], tag)
                first = False
            log(f"   {store.name} {tag}: {sum(store.done(unit['id']) for unit in units)}/{len(units)} answered")
            continue
        if any(word in errors.lower() for word in ("token_limit", "capacity", "enqueued", "rate_limit", "try again")):
            if limit > least and len(chunk) > 1 and not first:
                limit = max(least, min(limit, total) // 2)
                log(f"   {store.name} {tag}: the service could not take a batch of {len(chunk)} requests; the next one is half the size")
                time.sleep(60)
                continue
            pauses += 1
            if pauses <= 8:
                log(f"   {store.name} {tag}: the service cannot take a batch now; trying again in 10 minutes ({pauses}/8)")
                time.sleep(600)
                continue
        raise Stop(f"{store.name} {tag}: the batch ended as '{status}': {errors}")


# --------------------------------------------------------------------------------------------------------------
# The requests of each part
# --------------------------------------------------------------------------------------------------------------
def unit(identifier: str, messages: list[dict], tools: list[dict], call: str, kind: str, config: dict, **facts) -> dict:
    return {"id": identifier, "messages": messages, "tools": tools, "call": call, "kind": kind,
            "max_out": config["max_out"][kind], **facts}


def facts(job: at.Job, index: int, kept: list[int]) -> dict:
    truth = job.truth(index)
    return {"chain": job.chain, "step": job.printed(index), "truth": truth, "readable": at.readable(job, index, kept),
            "lines": len(kept)}


def jobs_for(chain: at.PipelineChain, label: str, count: int, steps: int, not_at_root: tuple[int, ...]) -> list[at.Job]:
    seed = [SEED, chain.depth, {"outward": 0, "balanced": 1, "inward": 2}[chain.regime]] + [ord(c) for c in label]
    return at.sample_jobs(chain, count, steps, np.random.default_rng(seed), not_at_root=not_at_root)


def window_units(scale: dict, config: dict, policies=("window",)) -> list[dict]:
    """Parts ``window`` and ``retention``: one request per job, window and policy.  A job is drawn for every
    tree and window; the retention policies use the jobs of the same window."""
    units = []
    for (regime, depth), windows in scale["trees"].items():
        chain = at.PipelineChain(depth, regime)
        for window in windows:
            wanted = [p for p in policies if p == "window" or ((regime, depth) == MAIN and window in BUDGETS)]
            if not wanted:
                continue
            count = scale["window"] if "window" in policies else scale["retention"]
            held = at.held_levels(chain, window)
            for number, job in enumerate(jobs_for(chain, f"W{window}", scale["window"], 0, (0,))[:count]):
                index = len(job.stage) - 1
                for policy in wanted:
                    kept = at.kept_lines(job, index, window, policy, held)
                    part = "window" if policy == "window" else "retention"
                    units.append(unit(f"{part}|{chain.name}|{policy}|W{window}|{number:03d}", at.report_prompt(job, index, kept),
                                      [at.report_tool(depth)], "report_configuration", "report", config, part=part, condition=policy,
                                      window=window, instance=number, **facts(job, index, kept)))
    return units


def run_rolling(client, store: Store, scale: dict, log, out: Path, use_batch: bool, reference: Store | None = None) -> None:
    """A memory of at most 40 words rewritten after each of three chunks of 60 steps, then the report from the
    memory and the last 60 steps.  The four rounds depend on one another; jobs are independent."""
    chain = at.PipelineChain(MAIN[1], MAIN[0])
    jobs = jobs_for(chain, "rolling", scale["rolling"], CHUNK * CHUNKS, (CHUNK * CHUNKS,))
    start = len(jobs[0].stage) - 1 - CHUNK * CHUNKS
    wanted = {(instruction, number) for instruction in at.MEMORY_INSTRUCTIONS for number in range(len(jobs))
              if reference is None or reference.done(f"rolling|{instruction}|{number:03d}|r{CHUNKS}")}
    if reference is not None:
        log(f"   {store.name} rolling: {len(wanted)} of {len(at.MEMORY_INSTRUCTIONS) * len(jobs)} jobs, those that {reference.name} finished")
    for round_number in range(1, CHUNKS + 1):
        units = []
        for instruction in at.MEMORY_INSTRUCTIONS:
            for number, job in enumerate(jobs):
                if (instruction, number) not in wanted:
                    continue
                index = start + CHUNK * round_number
                before = store.records.get(f"rolling|{instruction}|{number:03d}|r{round_number - 1}")
                if round_number > 1 and not (before and before["valid"]):
                    continue                                              # the chain of rewrites broke for this job
                memory = at.clip(before["answer"].get("memory", "")) if before else ""
                kept = job.window_lines(index, CHUNK)
                common = dict(part="rolling", condition=instruction, window=CHUNK, instance=number, round=round_number,
                              memory_in=memory, **facts(job, index, kept))
                identifier = f"rolling|{instruction}|{number:03d}|r{round_number}"
                if round_number < CHUNKS:
                    units.append(unit(identifier, at.memory_prompt(job, index, kept, memory, instruction), [at.MEMORY_TOOL],
                                      "update_memory", "memory", store.config, **common))
                else:
                    units.append(unit(identifier, at.report_prompt(job, index, kept, memory), [at.report_tool(job.depth)],
                                      "report_configuration", "report", store.config, **common))
        answer_all(client, store, units, log, out, use_batch, f"rolling_r{round_number}")


def loop_messages(job: at.Job, turns: list[dict], now: dict, condition: str, note: str, held: list[int],
                  history: str = "native") -> list[dict]:
    """The session as the agent sees it when it must act on ``now``: its own calls and their results for the
    last 60 steps; under ``rule`` as many log lines as that with the lines of the held choices first; under
    ``notes`` its saved note as well.  ``history`` says how its earlier calls are given: as tool-call and tool
    messages (``native``) or written out in one message (``text``)."""
    index = now["index"]
    recent = [turn for turn in turns if index - LOOP_WINDOW < turn["index"]]
    opening = ["(Earlier steps of this session are no longer available.)"]
    if condition == "rule":
        kept = at.kept_lines(job, index, LOOP_WINDOW, "rule", held)
        recent = [turn for turn in recent if turn["line"] < 0 or turn["line"] in kept]
        old = [k for k in kept if job.lines[k].step - job.first_step <= index - LOOP_WINDOW]
        if old:
            opening.append("Log lines retained from earlier:\n" + at.show(job, old))
    if condition == "notes":
        opening.append(f"Your saved note:\n{note or '(empty)'}")
    system = at.rules(job.depth) + "\n\n" + at.LOOP_BRIEF
    messages, head = [{"role": "system", "content": system}], "\n\n".join(opening)
    sequence = recent + [now]
    if history == "text":
        earlier = [f"{turn['text']}\n  -> you called {turn['call']} with {json.dumps(turn['arguments'])}" for turn in recent]
        messages.append({"role": "user", "content": "\n\n".join([head] + earlier + [now["text"]])})
        return messages
    messages.append({"role": "user", "content": head + "\n\n" + sequence[0]["text"]})
    for turn, following in zip(sequence[:-1], sequence[1:]):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{turn['index']}", "type": "function",
                         "function": {"name": turn["call"], "arguments": json.dumps(turn["arguments"])}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{turn['index']}", "content": following["text"]})
    return messages


def run_loop_job(client, store: Store, job: at.Job, number: int, condition: str, held: list[int]) -> None:
    """One job followed step by step.  The agent is called at every change of stage and at the checkpoints; its
    calls are executed here and their results returned with the next log line."""
    start = len(job.stage) - 1 - LOOP_STEPS
    tools, turns, note = at.loop_tools(condition == "notes", job.depth), [], ""
    for offset in range(1, LOOP_STEPS + 1):
        index = start + offset
        line = job.line_at[index]
        checkpoint = offset in CHECKPOINTS and job.stage[index] > 0
        if line < 0 and not checkpoint:
            continue
        text = job.lines[line].text if line >= 0 else f"[{job.printed(index)}] no change"
        if checkpoint:
            text += f"\nThe job is at stage {int(job.stage[index])}. CHECKPOINT REQUESTED: call write_checkpoint now."
        call = "write_checkpoint" if checkpoint else "acknowledge"
        now = {"index": index, "line": line, "text": text}
        identifier = f"loop|{condition}|{number:03d}|s{offset:03d}"
        record = store.records.get(identifier)
        if not (record and record["valid"]):
            messages = loop_messages(job, turns, now, condition, note, held, store.config.get("history", "native"))
            kept = at.kept_lines(job, index, LOOP_WINDOW, "rule" if condition == "rule" else "window", held)
            request = unit(identifier, messages, [tools[call]], call, "checkpoint" if checkpoint else "ack", store.config,
                           part="loop", condition=condition, window=LOOP_WINDOW, instance=number, offset=offset,
                           note_in=note, **facts(job, index, kept))
            for attempt in range(2):
                if not store.room(store.price(size(messages, [tools[call]]), request["max_out"], False)):
                    raise Stop(f"{store.name}: spending limit of ${store.config['cap']:.2f} reached (${store.spent:.2f} spent)")
                record = store.add(request, client.chat(messages, [tools[call]], call, request["max_out"]), False)
                if record["valid"]:
                    break
            seen = [key for key in store.records if key.startswith("loop|")]
            if len(seen) == FIRST:
                try:
                    check_valid(store, seen, "loop")
                except Stop as stop:
                    store.halted = str(stop)
                    raise
        arguments = (record.get("arguments") or record["answer"]) if record["valid"] else {"stage": int(job.stage[index])}
        if condition == "notes" and record["valid"] and str(arguments.get("note") or "").strip():
            note = at.clip(arguments["note"])
        turns.append({**now, "call": call if record["valid"] else "acknowledge", "arguments": arguments})


def last_action(job: at.Job) -> int:
    """The last step of the session (counted from its start) at which the agent of the loop is called."""
    start = len(job.stage) - 1 - LOOP_STEPS
    return max(offset for offset in range(1, LOOP_STEPS + 1)
               if job.line_at[start + offset] >= 0 or (offset in CHECKPOINTS and job.stage[start + offset] > 0))


def run_loop(client, store: Store, scale: dict, log, reference: Store | None = None) -> None:
    chain = at.PipelineChain(MAIN[1], MAIN[0])
    jobs = jobs_for(chain, "loop", scale["loop"], LOOP_STEPS, ())
    held = at.held_levels(chain, LOOP_WINDOW)
    numbers = [number for number, job in enumerate(jobs) if reference is None or all(
        f"loop|{condition}|{number:03d}|s{last_action(job):03d}" in reference.records for condition in LOOP_CONDITIONS)]
    if reference is not None:
        log(f"   {store.name} loop: {len(numbers)} of {len(jobs)} jobs, those that {reference.name} followed to the end under every condition")
    work = [(jobs[number], number, condition) for number in numbers for condition in LOOP_CONDITIONS]   # job by job, so
    #                                                    that a run stopped at the spending limit has the three conditions on the same jobs
    with futures.ThreadPoolExecutor(max_workers=store.config.get("workers", 4)) as pool:
        running = [pool.submit(run_loop_job, client, store, job, number, condition, held) for job, number, condition in work]
        for count, future in enumerate(futures.as_completed(running), start=1):
            future.result()
            log(f"   {store.name} loop: {count}/{len(work)} jobs followed, ${store.spent:.2f} spent")


# --------------------------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------------------------
def logger(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def log(text: str) -> None:
        with lock:
            print(text, flush=True)
            with (out / "run_log.txt").open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")
    return log


# Endpoints of Qwen's own service, tried in turn when one answers that the key is invalid: a key works only in the
# region where it was created (docs.qwencloud.com, "Regions, deployment scopes, and endpoints").
QWEN_ENDPOINTS = ["https://cn-beijing.maas.qwencloudapi.com/compatible-mode/v1",
                  "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
                  "https://maas.qwencloudapi.com/compatible-mode/v1",
                  "https://us-east-1.maas.qwencloudapi.com/compatible-mode/v1",
                  "https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1",
                  "https://ap-northeast-1.maas.qwencloudapi.com/compatible-mode/v1",
                  "https://dashscope.aliyuncs.com/compatible-mode/v1",
                  "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"]


def accepted(client: Client) -> int:
    """HTTP status of the smallest possible request at the endpoint of ``client`` (401: the key is refused; 0: no
    connection)."""
    settings = client.config
    body = ({"model": settings["model"], "input": "Say OK.", settings["limit_field"]: 16} if settings.get("api") == "responses" else
            {"model": settings["model"], settings["limit_field"]: 16, "messages": [{"role": "user", "content": "Say OK."}]})
    try:
        return client.post(client.path, timeout=40, json=body).status_code
    except Exception:
        return 0


def find_endpoint(client: Client, log=print) -> bool:
    """Is the key accepted?  For qwen, a key refused at the endpoint in the settings is tried at the other endpoints
    of the same service, and the one that takes it is kept in agent_models.json."""
    settings, first = client.config, client.config["base_url"]
    status = accepted(client)
    if status not in (401, 403):
        return True
    log(f"   the key is refused at {first} (HTTP {status})")
    if client.name != "qwen":
        return False
    for url in [u for u in QWEN_ENDPOINTS if u.rstrip("/") != first.rstrip("/")]:
        settings["base_url"] = url
        status = accepted(client)
        log(f"   {url}: " + ("no connection" if status == 0 else f"HTTP {status}" + (" (key refused)" if status in (401, 403) else " (key accepted)")))
        if status not in (0, 401, 403):
            path = ROOT / "agent_models.json"
            stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            stored.setdefault(client.name, {})["base_url"] = url
            path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
            log(f"   using {url} (kept in {path.name})")
            return True
    settings["base_url"] = first
    return False


def restrict(units: list[dict], reference: Store | None) -> list[dict]:
    return units if reference is None else [u for u in units if reference.done(u["id"])]


def command_run(args, config: dict) -> None:
    out, scale = args.out, SCALES[args.scale]
    log = logger(out)
    keys = read_keys(args.keys or (ROOT / "agent_api.txt"))
    for name in args.models:
        model = config[name]
        client = MockClient(name, model) if name == "mock" else Client(name, model, keys)
        store = Store(out, name, model)
        reference = Store(out, args.match, config[args.match]) if args.match and args.match != name else None
        use_batch = bool(model.get("batch")) and not args.no_batch
        log(f"{time.strftime('%Y-%m-%d %H:%M')}  {model['label']} ({name}), scale {args.scale}, limit ${model['cap']:.2f}, "
            f"${store.spent:.2f} spent before this run" + (f", only the instances that {args.match} answered" if reference else ""))
        if name != "mock":
            if not find_endpoint(client, log):
                log(f"STOPPED  {name}: the service refuses the key; check the key of this model in agent_api.txt (whole, the one "
                    f"now in force, under the right name). Nothing was sent.")
                continue
            log(f"   {name}: endpoint {model['base_url']}, model {model['model']}, interface {model.get('api', 'chat completions')}")
        try:
            if "window" in args.parts:
                answer_all(client, store, restrict(window_units(scale, model), reference), log, out, use_batch, "window")
            if "retention" in args.parts:
                answer_all(client, store, restrict(window_units(scale, model, ("rule", "control")), reference), log, out,
                           use_batch, "retention")
            if "rolling" in args.parts:
                run_rolling(client, store, scale, log, out, use_batch, reference)
            if "loop" in args.parts:
                run_loop(client, store, scale, log, reference)
            log(f"{name}: finished; ${store.spent:.2f} spent in all")
        except Stop as stop:
            log(f"STOPPED  {stop}")
    log("all finished")


def names(error: str, key: str) -> bool:
    """Does the error message of a service name ``key`` as the parameter it refuses?"""
    text = error.lower()
    return bool(re.search(r'"param":\s*"%s\b' % re.escape(key), text)
                or re.search(r"(unknown|unsupported|unrecognized|unexpected|invalid)[^.\n]{0,40}\W%s\b" % re.escape(key), text))


def adapt(settings: dict, error: str, tried: list[str] | None = None) -> str:
    """Change the one setting that an endpoint refused, as named in its error message; returns what was changed.
    A change that was made before (``tried``) is not made again."""
    text, tried = error.lower(), tried or []
    if not text.startswith("http 4") or text.startswith(("http 401", "http 403", "http 404", "http 429")):
        return ""
    changes = []
    field = settings["limit_field"]
    if names(error, field):
        changes.append((f"{field} -> " + ("max_completion_tokens" if field == "max_tokens" else "max_tokens"),
                        lambda: settings.update(limit_field="max_completion_tokens" if field == "max_tokens" else "max_tokens")))
    for key in list(settings.get("extra", {})):
        if names(error, key):
            changes.append((f"{key} left out", lambda key=key: settings["extra"].pop(key)))
    if names(error, "tool_choice") and settings.get("tool_choice", "function") != "auto":
        following = "required" if settings.get("tool_choice", "function") == "function" else "auto"
        changes.append((f"tool_choice -> {following}", lambda: settings.update(tool_choice=following)))
    for label, change in changes:
        if label not in tried:
            change()
            return label
    return ""


def command_ping(args, config: dict) -> None:
    """Two requests per model: which model answers, whether the settings are accepted, how many tokens are used.
    A setting that the endpoint refuses is changed and the request repeated; the settings that worked are written
    to agent_models.json, which ``run`` reads."""
    keys = read_keys(args.keys or (ROOT / "agent_api.txt"))
    chain = at.PipelineChain(MAIN[1], MAIN[0])
    job = jobs_for(chain, "ping", 1, 0, (0,))[0]
    outcomes = {}
    index = len(job.stage) - 1
    kept = job.window_lines(index, 120)
    for name in args.models:
        client = Client(name, config[name], keys)
        wanted, expect = config[name]["model"], str(config[name].get("expect") or config[name]["model"]).lower()
        print(f"{name}: endpoint {config[name]['base_url']}, model requested: {wanted}", flush=True)
        try:
            listed = sorted(str(item.get("id")) for item in client.get("/models").json().get("data", []))
            words = [word for word in ("astra", "gpt-6", "flash", "deepseek", "qwen4", "35b") if word in wanted.lower() or word in expect]
            near = [m for m in listed if any(word in m.lower() for word in words)]
            print(f"   this key can use {len(listed)} models; '{wanted}' is {'among them' if wanted in listed else 'NOT among them'}", flush=True)
            print(f"   similar names: {', '.join(near[:30]) if near else 'none'}", flush=True)
        except Exception as error:
            print(f"   the list of models could not be read ({type(error).__name__}); the two requests below still test the model", flush=True)
        tools = at.loop_tools(False, job.depth)
        tests = {"one request": (at.report_prompt(job, index, kept), [at.report_tool(job.depth)], "report_configuration", "report"),
                 "request with earlier tool calls": ([
                     {"role": "system", "content": at.rules(job.depth) + "\n\n" + at.LOOP_BRIEF},
                     {"role": "user", "content": "[4001] stage 1 entered, track B selected"},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
                         "name": "acknowledge", "arguments": json.dumps({"stage": 1})}}]},
                     {"role": "tool", "tool_call_id": "call_1", "content": "[4003] stage 2 entered, option 2 selected"}],
                     [tools["acknowledge"]], "acknowledge", "ack")}
        changed = []
        for label, (messages, tool_list, call, kind) in tests.items():
            limit = config[name]["max_out"][kind]
            result = client.chat(messages, tool_list, call, limit)
            for _ in range(6):                                            # settings the endpoint does not take
                change = "" if result["valid"] else adapt(config[name], result["error"], changed)
                if not change:
                    break
                changed.append(change)
                print(f"   refused: {result['error'][:200]}\n   changed: {change}; asking again", flush=True)
                result = client.chat(messages, tool_list, call, limit)
            while not result["valid"] and result["finish"] == "length" and limit < 4 * config[name]["max_out"][kind]:
                print(f"   the answer was cut at {limit} output tokens ({result['reasoning']} used for reasoning); "
                      f"asking once more with {2 * limit} to see how many are needed", flush=True)
                limit *= 2
                result = client.chat(messages, tool_list, call, limit)
            if limit != config[name]["max_out"][kind]:
                print(f"   NOTE: {name} needs more than {config[name]['max_out'][kind]} output tokens for '{kind}'; "
                      f"send this output back before running", flush=True)
            served = result.get("served", "")
            outcomes.setdefault(name, []).append(result)
            print(f"{name}, {label}: answered by '{served}'" + ("" if not served or expect in served.lower() else
                  f"   <-- NOT the intended model ({wanted}); correct \"model\" before running"), flush=True)
            print(f"   valid={result['valid']} answer={at.read_report(result['answer'])} finish={result['finish']} "
                  f"tokens in/out/reasoning={result['in']}/{result['out']}/{result['reasoning']} {result['error']}", flush=True)
        print(f"   expected: {job.truth(index)} for the first request and stage 2 for the second", flush=True)
        second = outcomes[name][-1]
        if not second["valid"] and second["finish"] == "error" and outcomes[name][0]["valid"]:
            # the service takes a tool call but not earlier tool calls in the request: give them as text instead
            system, first, earlier, result_message = tests["request with earlier tool calls"][0]
            written = [system, {"role": "user", "content": "(Earlier steps of this session are no longer available.)\n\n"
                        f"{first['content']}\n  -> you called acknowledge with {json.dumps({'stage': 1})}\n\n{result_message['content']}"}]
            result = client.chat(written, [tools["acknowledge"]], "acknowledge", config[name]["max_out"]["ack"])
            print(f"{name}, the same request with the earlier call written as text: valid={result['valid']} answer={result['answer']} "
                  f"finish={result['finish']} tokens in/out/reasoning={result['in']}/{result['out']}/{result['reasoning']} {result['error']}", flush=True)
            if result["valid"]:
                config[name]["history"] = "text"
                changed.append("history -> text")
                outcomes[name].append(result)
                print(f"   NOTE: {name} does not take earlier tool calls in a request; the loop part gives them as text for this model", flush=True)
        if changed:
            path = ROOT / "agent_models.json"
            stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            stored.setdefault(name, {}).update({**{k: config[name][k] for k in SETTING_KEYS if k in config[name]},
                                                "version": SETTINGS_VERSION})
            path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
            print(f"   settings changed for {name} ({'; '.join(changed)}) and written to {path.name}", flush=True)
    return outcomes


def command_plan(args, config: dict) -> None:
    """Numbers of calls and bounds on the cost of each model, from the requests themselves; nothing is sent."""
    scale = SCALES[args.scale]
    chain = at.PipelineChain(MAIN[1], MAIN[0])
    first_model = config[args.models[0]]
    tally = {}
    for part, policies in (("window", ("window",)), ("retention", ("rule", "control"))):
        units = window_units(scale, first_model, policies)
        tally[part] = (len(units), sum(size(u["messages"], u["tools"]) for u in units), {"report": len(units)}, True)
    rolling_jobs = jobs_for(chain, "rolling", scale["rolling"], CHUNK * CHUNKS, (CHUNK * CHUNKS,))
    first, filled, per_job = len(rolling_jobs[0].stage) - 1 - CHUNK * CHUNKS, "word " * at.MEMORY_WORDS, 0
    for job in rolling_jobs:
        for round_number in range(1, CHUNKS + 1):
            index = first + CHUNK * round_number
            kept = job.window_lines(index, CHUNK)
            per_job += (size(at.memory_prompt(job, index, kept, filled, "rule"), [at.MEMORY_TOOL]) if round_number < CHUNKS
                        else size(at.report_prompt(job, index, kept, filled), [at.report_tool(job.depth)]))
    both = len(at.MEMORY_INSTRUCTIONS) * len(rolling_jobs)
    tally["rolling"] = (both * CHUNKS, len(at.MEMORY_INSTRUCTIONS) * per_job, {"memory": both * (CHUNKS - 1), "report": both}, True)
    held, kinds, tokens_in = at.held_levels(chain, LOOP_WINDOW), {"ack": 0, "checkpoint": 0}, 0
    for job in jobs_for(chain, "loop", scale["loop"], LOOP_STEPS, ()):   # the session of an agent that always answers
        start, turns = len(job.stage) - 1 - LOOP_STEPS, []
        for offset in range(1, LOOP_STEPS + 1):
            index = start + offset
            checkpoint = offset in CHECKPOINTS and job.stage[index] > 0
            if job.line_at[index] < 0 and not checkpoint:
                continue
            text = job.lines[job.line_at[index]].text if job.line_at[index] >= 0 else "[0000] no change"
            now = {"index": index, "line": job.line_at[index], "text": text + ("\n" + "x" * 80 if checkpoint else "")}
            call = "write_checkpoint" if checkpoint else "acknowledge"
            tokens_in += size(loop_messages(job, turns, now, "window", "", held), [at.loop_tools(False, job.depth)[call]])
            kinds["checkpoint" if checkpoint else "ack"] += 1
            turns.append({**now, "call": "acknowledge", "arguments": {"stage": 3}})
    several = len(LOOP_CONDITIONS)
    tally["loop"] = (several * sum(kinds.values()), int(several * tokens_in * 1.1), {k: several * v for k, v in kinds.items()}, False)
    rows = []
    for name in args.models:
        model = config[name]
        for part, (count, tokens_in, kinds, batchable) in tally.items():
            tokens_out = sum(model["max_out"][kind] * number for kind, number in kinds.items())
            factor = model["batch_factor"] if (batchable and model.get("batch")) else 1.0
            counted = int(tokens_in * model.get("in_factor", {}).get(part, IN_FACTOR))
            usual = sum(model.get("out_mean", {}).get(kind, 0.35 * model["max_out"][kind]) * number for kind, number in kinds.items())
            rows.append({"model": name, "part": part, "calls": count, "input_tokens": counted, "output_limit": tokens_out,
                         "most": factor * (counted * model["price_in"] + tokens_out * model["price_out"]) / 1e6,
                         "expected": factor * (counted * model["price_in"] + usual * model["price_out"]) / 1e6})
    table = pd.DataFrame(rows)
    print(table.round({"most": 2, "expected": 2}).to_string(index=False))
    print(table.groupby("model")[["calls", "most", "expected"]].sum().round(2).to_string())
    print("'most': every answer uses its whole output limit; 'expected': the mean output of each kind of call in the tests of "
          "20 December 2026.\nInput tokens: the estimate from the text length times the ratio that each service counted in those tests.")


def track_line(job: at.Job, index: int, session: int, window: int) -> str:
    """Where the line that states the track in force at step ``index`` lies: before the session (which began at
    step ``session``), in the last ``window`` steps, or earlier in the session."""
    if job.stage[index] == 0:
        return "stage 0"
    line = job.entry[index][0]
    step = -1 if line < 0 else job.lines[line].step - job.first_step
    return "before the session" if step <= session else "in the last steps" if step > index - window else "earlier in the session"


def command_collect(args, config: dict) -> None:
    """Tables for the figures: one row per scored answer, one per choice in force in each report, one per written
    memory, and the exact predictions."""
    out, answers, memories, choices = args.out, [], [], []
    main = at.PipelineChain(MAIN[1], MAIN[0])
    rolling_jobs = jobs_for(main, "rolling", SCALES[args.scale]["rolling"], CHUNK * CHUNKS, (CHUNK * CHUNKS,))
    loop_jobs = jobs_for(main, "loop", SCALES[args.scale]["loop"], LOOP_STEPS, ())

    def lies(record: dict) -> str | None:
        """For the rolling and loop parts: where the track line lay when the call was made."""
        if record["part"] == "rolling":
            job = rolling_jobs[record["instance"]]
            session = len(job.stage) - 1 - CHUNK * CHUNKS
            return track_line(job, session + CHUNK * int(record["round"]), session, CHUNK)
        if record["part"] == "loop":
            job = loop_jobs[record["instance"]]
            session = len(job.stage) - 1 - LOOP_STEPS
            return track_line(job, session + int(record["offset"]), session, LOOP_WINDOW)
        return None

    paths = sorted(out.glob("l3_raw_*.jsonl"))
    if len(paths) > 1:                                   # answers of the reader without a model never join those of models
        paths = [path for path in paths if path.stem != "l3_raw_mock"]
    for path in paths:
        store = Store(out, path.stem.replace("l3_raw_", ""), {"price_in": 0, "price_out": 0, "batch_factor": 1, "cap": 0})
        for record in store.records.values():
            base = {k: record.get(k) for k in ("model", "id", "part", "condition", "chain", "window", "instance", "kind", "round",
                                               "offset", "lines", "valid", "finish", "in", "out", "reasoning", "cost", "served")}
            truth = record["truth"]
            base.update(stage=truth["stage"], seen_track=bool(record["readable"][0]) if record["readable"] else None,
                        track_line=lies(record))
            answer = record["answer"] if record["valid"] else None
            if record["kind"] in ("report", "checkpoint"):
                graded = at.grade(truth, answer)
                answers.append({**base, **graded})
                for level, shown in enumerate(record["readable"] or [], start=1):     # every choice in force: shown or not, right or not
                    choices.append({k: base[k] for k in ("model", "id", "part", "condition", "chain", "window", "lines")}
                                   | {"level": level, "shown": bool(shown), "right": bool(graded["track_right" if level == 1 else f"option_{level}_right"])})
            elif record["kind"] == "ack":
                answers.append({**base, "stage_right": bool(answer) and at.as_number(answer.get("stage")) == truth["stage"]})
            text = (answer or {}).get("memory" if record["kind"] == "memory" else "note")
            if record["kind"] == "memory" or (record["part"] == "loop" and record["condition"] == "notes"):
                previous = record.get("memory_in", record.get("note_in", ""))
                written = at.clip(text) if text else (previous if record["part"] == "loop" else "")
                memories.append({**base, "text": written, "rewritten": bool(text), "overlap": at.overlap(previous, written),
                                 **at.text_states(written, truth)})
    pd.DataFrame(answers).to_csv(out / "l3_answers.csv", index=False)
    pd.DataFrame(memories).to_csv(out / "l3_memory.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "l3_choices.csv", index=False)
    scale, rows = SCALES[args.scale], []
    for (regime, depth), windows in TREES.items():
        chain = at.PipelineChain(depth, regime)
        top = 4 * max(windows)
        for level in range(1, depth + 1):
            curve = chain.window_error(level, top)
            grid = sorted(set(range(1, 65)) | set(np.unique(np.geomspace(64, top, 160).astype(int))) | set(windows))
            rows += [{"chain": chain.name, "regime": regime, "depth": depth, "relaxation_time": chain.relaxation_time,
                      "level": level, "holding_time": chain.holding_time(level), "window": int(w), "error": curve[w]}
                     for w in grid]
    pd.DataFrame(rows).to_csv(out / "l3_exact_window_error.csv", index=False)
    chain, rng, rows = at.PipelineChain(MAIN[1], MAIN[0]), np.random.default_rng(SEED), []
    for window in BUDGETS:
        for policy in ("window", "rule", "control"):
            rows.append({"chain": chain.name, "window": window, "condition": policy,
                         **at.best_reader_error(chain, policy, window, args.simulated, rng)})
    pd.DataFrame(rows).to_csv(out / "l3_best_reader.csv", index=False)
    spans = [{"chain": at.PipelineChain(d, r).name, "regime": r, "depth": d, "relaxation_time": at.PipelineChain(d, r).relaxation_time,
              "span_0.2": at.PipelineChain(d, r).span(0.2)} for r in ("outward", "inward") for d in range(3, 9)]
    pd.DataFrame(spans).to_csv(out / "l3_tree_spans.csv", index=False)
    example = example_job()
    pd.DataFrame(example).to_csv(out / "l3_example_job.csv", index=False)
    table = pd.DataFrame(answers)
    if len(table):
        served = table.fillna({"served": ""}).groupby(["model", "served"]).size().rename("answers").reset_index()
        served.to_csv(out / "l3_models.csv", index=False)
        print(served.to_string(index=False))
        scored = table[table.kind.isin(["report", "checkpoint"])]
        print(scored.groupby(["model", "part", "condition"]).agg(answers=("valid", "size"), valid=("valid", "mean"),
              track_error=("track_right", lambda v: 1 - v.mean()), all_error=("all_right", lambda v: 1 - v.mean())).round(3).to_string())
        print(table.groupby("model").cost.sum().round(2).to_string())


def example_job(shown: int = 150) -> list[dict]:
    """The last steps of one job for the task drawing: the first job whose track was selected 70 to 110 steps
    before the end and which is at stage 2 or deeper at the end."""
    chain = at.PipelineChain(MAIN[1], MAIN[0])
    for seed in range(1000):
        job = at.sample_jobs(chain, 1, 0, np.random.default_rng([SEED, seed]), not_at_root=(0,))[0]
        last = len(job.stage) - 1
        selected = job.entry[last][0]
        if selected >= 0 and job.stage[last] >= 2 and 70 <= last - (job.lines[selected].step - job.first_step) <= 110:
            return [{"step": job.printed(i), "stage": int(job.stage[i]), "line": job.lines[job.line_at[i]].text if job.line_at[i] >= 0 else "",
                     "level": job.lines[job.line_at[i]].level if job.line_at[i] >= 0 else -1} for i in range(last - shown, last + 1)]
    raise RuntimeError("no example job found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "check", "ping", "run", "collect"))
    parser.add_argument("--models", nargs="+", default=["gpt", "deepseek", "qwen"])
    parser.add_argument("--parts", nargs="+", default=["window", "retention", "rolling", "loop"],
                        choices=("window", "retention", "rolling", "loop"))
    parser.add_argument("--scale", choices=tuple(SCALES), default="full")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder of the answers and tables (default: reference_data/agents; check_agents for check)")
    parser.add_argument("--keys", type=Path, default=None, help="text file with the API keys (default: agent_api.txt next to this file)")
    parser.add_argument("--match", default=None, help="in every part, answer only the instances and jobs that this model has finished")
    parser.add_argument("--no-batch", action="store_true", help="do not use the Batch interface (twice the price for gpt)")
    parser.add_argument("--simulated", type=int, default=20000, help="jobs simulated for the best reader of each retention policy")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")            # a console that cannot show a character must not stop a run
    args.out = args.out or (ROOT / "check_agents" if args.command == "check" else ROOT / "reference_data" / "agents")
    config = models_config()
    if args.command == "plan":
        command_plan(args, config)
    elif args.command == "ping":
        command_ping(args, config)
    elif args.command == "check":
        args.models, args.match, args.no_batch = ["mock"], None, True
        command_run(args, config)
        command_collect(args, config)
    elif args.command == "run":
        command_run(args, config)
        command_collect(args, config)
    else:
        command_collect(args, config)


if __name__ == "__main__":
    main()
