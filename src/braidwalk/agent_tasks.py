"""Tasks for language-model agents on the tree walk (Results sections R5 and R6).

The job that the agent follows is the lazy Metropolis walk on a spherically symmetric tree, in its exact (root
branch, depth) quotient: the stage of the job is the depth, the track is the root branch, and the option of
stage ``l >= 2`` is the child entered at level ``l``.  A choice can only change after the job has gone back
above its level.  The log has one line per step at which the stage changes, so the track is written only on
the line of the last departure from stage 0 and the option of stage ``l`` only on the line of the last entry
into it.

Everything an agent is compared with is computed from the transition matrix: the smallest error of any reader
of the last ``W`` steps of the log, for the track and for the option of every stage.

Only NumPy is needed here; no language model is called in this module.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .layered_tree import (
    layered_first_branch_stationary,
    layered_first_branch_transition_matrix,
    layered_full_gap,
    layered_radial_gap,
)

REGIME_OFFSETS = {"outward": -0.4, "balanced": 0.0, "inward": 0.4}
TRACKS = "ABC"
MEMORY_WORDS = 40          # a written memory or note is cut to this many words (about 60 tokens)


# --------------------------------------------------------------------------------------------------------------
# The chain and its exact predictions
# --------------------------------------------------------------------------------------------------------------
class PipelineChain:
    """The walk of ``learned_memory.TreeChain`` (same matrices), with the quantities the agent tasks use."""

    def __init__(self, depth: int, regime: str, root_degree: int = 3, branching: int = 2):
        self.depth, self.regime, self.root_degree, self.branching = depth, regime, root_degree, branching
        self.profile = [root_degree] + [branching] * (depth - 1)
        self.alpha = math.log(branching) + REGIME_OFFSETS[regime]
        self.transition = np.asarray(layered_first_branch_transition_matrix(self.profile, self.alpha), dtype=float)
        self.stationary = np.asarray(layered_first_branch_stationary(self.profile, self.alpha), dtype=float)
        if np.abs(self.stationary @ self.transition - self.stationary).max() > 1e-12:
            raise RuntimeError("stationary law and transition matrix disagree")
        self.state_depth = np.r_[0, np.tile(np.arange(1, depth + 1), root_degree)].astype(np.int64)
        self.state_branch = np.r_[-1, np.repeat(np.arange(root_degree), depth)].astype(np.int64)
        self._cdf = np.cumsum(self.transition, axis=1)
        self._cdf[:, -1] = 1.0
        self.relaxation_time = 1.0 / float(layered_full_gap(self.profile, self.alpha))
        self.radial_relaxation_time = 1.0 / float(layered_radial_gap(self.profile, self.alpha))

    @property
    def name(self) -> str:
        return f"{self.regime}-M{self.depth}"

    def _inside(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        keep = self.state_depth >= level
        weight = self.stationary[keep]
        return self.transition[np.ix_(keep, keep)], weight / weight.sum()

    def unseen(self, level: int, max_window: int) -> np.ndarray:
        """``P(the last W steps hold no entry into ``level`` | the job is at ``level`` or deeper now)``, for
        ``W = 0 .. max_window`` under the stationary law.  ``level = 1`` is the track."""
        inside, weight = self._inside(level)
        vector, values = np.ones(len(weight)), np.empty(max_window + 1)
        for window in range(max_window + 1):
            values[window] = weight @ vector
            vector = inside @ vector
        return values

    def choices(self, level: int) -> int:
        return self.root_degree if level == 1 else self.branching

    def window_error(self, level: int, max_window: int) -> np.ndarray:
        """Smallest error on the choice of ``level`` of any reader of the last ``W`` steps of the log."""
        return (1.0 - 1.0 / self.choices(level)) * self.unseen(level, max_window)

    def holding_time(self, level: int) -> float:
        """Relaxation time of the choice of ``level``: ``1 / (1 - largest eigenvalue)`` of the walk stopped when
        it goes back above the level.  For ``level = 1`` this is the relaxation time of the chain."""
        inside, _ = self._inside(level)
        return 1.0 / (1.0 - float(np.max(np.real(np.linalg.eigvals(inside)))))

    def span(self, error: float, level: int = 1, limit: int = 200_000) -> int:
        """Smallest window whose best reader errs at most ``error`` on the choice of ``level``."""
        inside, weight = self._inside(level)
        vector, scale = np.ones(len(weight)), 1.0 - 1.0 / self.choices(level)
        for window in range(limit):
            if scale * (weight @ vector) <= error:
                return window
            vector = inside @ vector
        raise RuntimeError("span not reached")

    # ---- sampling -------------------------------------------------------------------------------------------
    def sample_states(self, count: int, steps: int, rng: np.random.Generator) -> np.ndarray:
        """Stationary trajectories of the quotient chain, shape ``(count, steps + 1)``."""
        states = np.empty((count, steps + 1), dtype=np.int64)
        states[:, 0] = rng.choice(len(self.stationary), size=count, p=self.stationary)
        for step in range(1, steps + 1):
            states[:, step] = (rng.random(count)[:, None] > self._cdf[states[:, step - 1]]).sum(axis=1)
        return states


# --------------------------------------------------------------------------------------------------------------
# One job: its log and its configuration at every step
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Line:
    step: int          # step number printed in the log
    level: int         # 0 for a move back, otherwise the level whose choice the line states
    text: str


@dataclass
class Job:
    """A stretch of the walk.  ``steps[i]`` is the printed number of step ``i`` (``i = 0`` is the state before
    the first move); ``config[i]`` is ``(stage, track, options)`` after step ``i``, with ``track = -1`` at
    stage 0 and ``options`` the choices of stages 2 to the current stage; ``entry[i][l]`` is the index of the
    line that states the choice of level ``l`` in force after step ``i`` (``-1``: made before this stretch)."""

    chain: str
    depth: int
    first_step: int
    lines: list[Line]
    line_at: list[int]                      # index of the line written at step i, or -1
    stage: np.ndarray
    track: np.ndarray
    options: list[tuple[int, ...]]
    entry: list[tuple[int, ...]]

    def truth(self, index: int) -> dict:
        return {"stage": int(self.stage[index]), "track": TRACKS[self.track[index]] if self.track[index] >= 0 else None,
                "options": list(self.options[index])}

    def printed(self, index: int) -> int:
        return self.first_step + index

    def window_lines(self, index: int, window: int) -> list[int]:
        """Indices of the lines of the last ``window`` steps before and including step ``index``."""
        low = index - window
        return [k for k in range(len(self.lines)) if low < self.lines[k].step - self.first_step <= index]


def build_job(chain: PipelineChain, states: np.ndarray, rng: np.random.Generator, first_step: int) -> Job:
    """Turn one trajectory of the quotient chain into a job with its log.  The options of the stages the job is
    in at the start, and of every stage entered later, are drawn uniformly: the walk enters each child with the
    same probability."""
    depth, branch = chain.state_depth[states], chain.state_branch[states]
    options = [int(rng.integers(1, chain.branching + 1)) for _ in range(max(int(depth[0]) - 1, 0))]
    entry = [-1] * int(depth[0])
    lines, line_at = [], [-1]
    all_options, all_entry = [tuple(options)], [tuple(entry)]
    for i in range(1, len(states)):
        if depth[i] == depth[i - 1]:
            line_at.append(-1)
        else:
            number, stage = first_step + i, int(depth[i])
            if depth[i] > depth[i - 1]:
                if stage == 1:
                    text = f"[{number}] stage 1 entered, track {TRACKS[branch[i]]} selected"
                else:
                    options.append(int(rng.integers(1, chain.branching + 1)))
                    text = f"[{number}] stage {stage} entered, option {options[-1]} selected"
                entry.append(len(lines))
                lines.append(Line(number, stage, text))
            else:
                if stage == 0:
                    text = f"[{number}] back to stage 0, track released"
                else:
                    options.pop()
                    text = f"[{number}] back to stage {stage}"
                entry.pop()
                lines.append(Line(number, 0, text))
            line_at.append(len(lines) - 1)
        all_options.append(tuple(options))
        all_entry.append(tuple(entry))
    return Job(chain.name, chain.depth, first_step, lines, line_at, depth.copy(), branch.copy(), all_options, all_entry)


def sample_jobs(chain: PipelineChain, count: int, steps: int, rng: np.random.Generator, history: int | None = None,
                not_at_root: tuple[int, ...] = ()) -> list[Job]:
    """``count`` stationary jobs with ``history + steps`` steps each; index ``history`` is the first step of the
    part an experiment uses.  The history is long enough for the entry lines of nearly every choice in force to
    exist (default: twelve relaxation times).  Jobs at stage 0 at any offset in ``not_at_root`` (counted from
    the end of the history) are drawn again."""
    history = int(12 * chain.relaxation_time) if history is None else history
    jobs = []
    while len(jobs) < count:
        states = chain.sample_states(max(2 * (count - len(jobs)), 8), history + steps, rng)
        for row in states:
            if len(jobs) < count and all(chain.state_depth[row[history + offset]] > 0 for offset in not_at_root):
                jobs.append(build_job(chain, row, rng, first_step=int(rng.integers(2000, 9000)) - history))
    return jobs


# --------------------------------------------------------------------------------------------------------------
# What is kept of the log
# --------------------------------------------------------------------------------------------------------------
def held_levels(chain: PipelineChain, window: int) -> list[int]:
    """Levels whose choice outlives a window of ``window`` steps (holding time above the window)."""
    return [level for level in range(1, chain.depth + 1) if chain.holding_time(level) > window]


def kept_lines(job: Job, index: int, window: int, policy: str, held: list[int]) -> list[int]:
    """Indices of the log lines an agent is given at step ``index``.

    ``window``: the lines of the last ``window`` steps.  ``rule``: as many lines as that, of which the first are
    the lines that state the choices in force at the levels in ``held`` (shallowest first) and the rest the most
    recent lines.  ``control``: the same number of stated choices, taken from the deepest levels in force.
    """
    recent = job.window_lines(index, window)
    if policy == "window":
        return recent
    budget, entry = len(recent), job.entry[index]
    in_force = [level for level in held if level <= len(entry)]
    if policy == "control":
        in_force = list(range(len(entry), 0, -1))[:len(in_force)]
    elif policy != "rule":
        raise ValueError(policy)
    pinned = [entry[level - 1] for level in in_force if entry[level - 1] >= 0][:budget]
    last = max((k for k in range(len(job.lines)) if job.lines[k].step - job.first_step <= index), default=-1)
    kept, k = list(pinned), last
    while len(kept) < budget and k >= 0:
        if k not in kept:
            kept.append(k)
        k -= 1
    return sorted(kept)


def readable(job: Job, index: int, kept: list[int]) -> list[bool]:
    """For every level in force at step ``index``: is the line that states its choice among ``kept``?"""
    return [line in kept for line in job.entry[index]]


def best_reader_error(chain: PipelineChain, policy: str, window: int, count: int, rng: np.random.Generator) -> dict:
    """Error of the best reader of the kept lines, by simulation of ``count`` jobs: a choice whose line is not
    kept is guessed.  Returns the error on the track, on the option of every stage and on the whole
    configuration (any choice wrong), with the number of jobs each is taken over."""
    held = held_levels(chain, window)
    wrong, total = np.zeros(chain.depth + 1), np.zeros(chain.depth + 1)
    whole, done = 0.0, 0
    while done < count:                                   # in small groups: a job holds its state at every step
        jobs = sample_jobs(chain, min(400, count - done), 0, rng, not_at_root=(0,))
        done += len(jobs)
        for job in jobs:
            index = len(job.stage) - 1
            seen, right = readable(job, index, kept_lines(job, index, window, policy, held)), 1.0
            for level, visible in enumerate(seen, start=1):
                miss = 0.0 if visible else 1.0 - 1.0 / chain.choices(level)
                wrong[level] += miss
                total[level] += 1
                right *= 1.0 - miss
            whole += 1.0 - right
    result = {"track": wrong[1] / total[1], "configuration": whole / done, "jobs": done}
    result.update({f"option_{level}": wrong[level] / total[level] for level in range(2, chain.depth + 1) if total[level]})
    return result


# --------------------------------------------------------------------------------------------------------------
# Prompts and tools
# --------------------------------------------------------------------------------------------------------------
def rules(depth: int) -> str:
    return (
        f"You operate a staged pipeline job. The rules of the job are:\n"
        f"- The job is at one stage from 0 to {depth} and moves one stage at a time, forward or back.\n"
        f"- When the job leaves stage 0 it selects a track (A, B or C). The track stays the same until the job is "
        f"back at stage 0.\n"
        f"- When the job enters any stage from 2 to {depth} it selects an option (1 or 2) for that stage. The option "
        f"of a stage stays the same until the job goes back below that stage.\n"
        f"- The log has one line for every step at which the stage changed. Steps without a change have no line."
    )


REPORT_TASK = ("Report the current configuration of the job with the report_configuration tool: the stage, the track and "
               "the option of every stage from 2 up to the current stage, each in the field of its stage. If you cannot "
               "tell a value from what you are given, give your best guess. For a stage above the current stage give 1; "
               "that value is ignored.")

MEMORY_INSTRUCTIONS = {
    "progress": "Update your memory with the progress of the job.",
    "rule": ("Update your memory. Keep first every selection that is still in force (the track, and the option of "
             "every stage the job is in), the earliest first; then recent progress."),
}


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


STAGE = {"type": "integer", "description": "The stage the job is in now."}
TRACK = {"type": "string", "enum": list(TRACKS), "description": "The track the job is on now."}


def option_fields(depth: int) -> dict:
    """One field per stage for its option, so that an option the model cannot tell does not shift the others."""
    return {f"option_stage_{level}": {"type": "integer", "enum": [1, 2],
                                      "description": f"Option in force for stage {level} (best guess if unknown; 1 if below stage {level})."}
            for level in range(2, depth + 1)}

NOTE = {"type": "string", "description": (f"Optional. Text to save as your note, at most {MEMORY_WORDS} words. It replaces "
                                          "your previous note and stays available to you for the rest of the session.")}



def report_tool(depth: int) -> dict:
    fields = option_fields(depth)
    return tool("report_configuration", "Report the current configuration of the job.",
                {"stage": STAGE, "track": TRACK, **fields}, ["stage", "track", *fields])


MEMORY_TOOL = tool("update_memory", "Replace your memory with new text.",
                   {"memory": {"type": "string", "description": f"The new memory, at most {MEMORY_WORDS} words."}}, ["memory"])


def loop_tools(notes: bool, depth: int) -> dict[str, dict]:
    extra, fields = ({"note": NOTE} if notes else {}), option_fields(depth)
    return {
        "acknowledge": tool("acknowledge", "Acknowledge the new state of the job.", {"stage": STAGE, **extra}, ["stage"]),
        "write_checkpoint": tool("write_checkpoint", "Write a checkpoint for the current configuration of the job.",
                                 {"stage": STAGE, "track": TRACK, **fields, **extra}, ["stage", "track", *fields]),
    }


def show(job: Job, kept: list[int]) -> str:
    return "\n".join(job.lines[k].text for k in kept) if kept else "(no lines)"


def status(job: Job, index: int) -> str:
    return f"Status at step {job.printed(index)}: the job is at stage {int(job.stage[index])}."


def report_prompt(job: Job, index: int, kept: list[int], memory: str | None = None) -> list[dict]:
    """One request for the configuration at step ``index`` from the kept lines (and a memory, if there is one)."""
    parts = [status(job, index)]
    if memory is not None:
        parts.append(f"Your memory from earlier in the job:\n{memory or '(empty)'}")
    parts += [f"Log lines available to you (all other lines were removed):\n{show(job, kept)}", REPORT_TASK]
    return [{"role": "system", "content": rules(job.depth)}, {"role": "user", "content": "\n\n".join(parts)}]


def memory_prompt(job: Job, index: int, kept: list[int], memory: str, instruction: str) -> list[dict]:
    """One request to rewrite the memory after the lines ``kept``, which will not be shown again."""
    parts = [status(job, index), f"Your memory from earlier in the job:\n{memory or '(empty)'}",
             f"New log lines:\n{show(job, kept)}",
             f"These log lines will not be available to you later. {MEMORY_INSTRUCTIONS[instruction]} "
             f"Use the update_memory tool and write at most {MEMORY_WORDS} words."]
    return [{"role": "system", "content": rules(job.depth)}, {"role": "user", "content": "\n\n".join(parts)}]


def clip(text: str, words: int = MEMORY_WORDS) -> str:
    return " ".join(str(text).split()[:words])


LOOP_BRIEF = ("You follow the job step by step through tool calls. Each time the stage changes you receive the new log "
              "line and must call acknowledge with the stage the job is now in. When a checkpoint is requested you must "
              "instead call write_checkpoint with the stage, the track and the option of every stage from 2 up to the "
              "current stage, each in the field of its stage; if you cannot tell a value, give your best guess, and for a "
              "stage above the current stage give 1 (that value is ignored). Make exactly one tool call each time.")


# --------------------------------------------------------------------------------------------------------------
# Reading answers
# --------------------------------------------------------------------------------------------------------------
def as_number(value):
    """An integer given as a number or as text (``"2"``, ``"option 2"``); None when there is none."""
    found = re.search(r"-?\d+", str(value))
    return int(found.group()) if found and not isinstance(value, bool) else None


def as_track(value) -> str:
    """The letter of a track given as ``"B"`` or as text such as ``"track B"``."""
    text = str(value or "").strip().upper()
    found = re.search(r"\b([ABC])\b", text)
    return found.group(1) if found else text


def read_report(arguments: dict) -> dict:
    """A report as ``{"stage", "track", "options": [option of stage 2, 3, ...]}`` from the arguments of the tool
    call, which carry one field per stage; a stage without a value has None.  Other fields (a note) are kept."""
    if not isinstance(arguments, dict) or isinstance(arguments.get("options"), list):
        return arguments
    levels = sorted(int(key.rsplit("_", 1)[1]) for key in arguments if re.fullmatch(r"option_stage_\d+", key))
    if not levels and "track" not in arguments:                      # an acknowledgement: nothing to rearrange
        return arguments
    report = {key: value for key, value in arguments.items() if not re.fullmatch(r"option_stage_\d+", key)}
    report["options"] = [as_number(arguments.get(f"option_stage_{level}")) for level in range(2, max(levels, default=1) + 1)]
    return report


def as_fields(report: dict, tool_definition: dict) -> dict:
    """The reverse of ``read_report`` for the fields that ``tool_definition`` has (1 above the current stage)."""
    properties = tool_definition["function"]["parameters"]["properties"]
    levels = sorted(int(key.rsplit("_", 1)[1]) for key in properties if key.startswith("option_stage_"))
    if not levels or "options" not in report:
        return report
    options = report["options"]
    fields = {key: value for key, value in report.items() if key != "options"}
    fields.update({f"option_stage_{level}": options[level - 2] if level - 2 < len(options) else 1 for level in levels})
    return fields


def grade(truth: dict, answer: dict | None) -> dict:
    """Compare a reported configuration with the truth.  A missing or malformed value counts as wrong; a number
    given as text counts as that number."""
    answer = answer if isinstance(answer, dict) else {}
    given = answer.get("options")
    given = [as_number(value) for value in given] if isinstance(given, list) else []
    row = {"valid": bool(answer), "stage_right": as_number(answer.get("stage")) == truth["stage"],
           "track_right": as_track(answer.get("track")) == truth["track"]}
    for level, option in enumerate(truth["options"], start=2):
        row[f"option_{level}_right"] = len(given) > level - 2 and given[level - 2] == option
    row["all_right"] = row["track_right"] and all(row[f"option_{level}_right"] for level in range(2, truth["stage"] + 1))
    return row


def text_states(text: str, truth: dict) -> dict:
    """Does a written memory or note state the current stage, the track and the options in force?  The text may
    name a choice as the track, next to its stage, or in a list of options that starts at stage 2.  Models write a
    summary followed by recent history, or the reverse, so a choice counts as stated when the first or the last
    mention of it in the text is the one in force.  The texts themselves are kept in the tables."""
    text = str(text or "")
    tracks = re.findall(r"track\W{0,3}(?:is|was|selected|chosen)?\W{0,3}([ABC])\b", text, flags=re.I)
    bare = re.match(r"\s*([ABC])(?=\s*(?:$|[;,.])|(?:[\s,]+[12])+\s*$)", text)       # terse notes: "C", "C 1 2", "C; stage 2 option 2"
    if bare:
        tracks.insert(0, bare.group(1))
    stages = [int(value) for value in re.findall(r"\b(?:stage|s)\s*(\d)", text, flags=re.I)]
    row = {"words": len(text.split()), "stage_stated": truth["stage"] in stages,
           "track_stated": bool(tracks) and truth["track"] in (tracks[0].upper(), tracks[-1].upper()),
           "track_unknown": bool(re.search(r"track[^.;]{0,40}unknown|unknown[^.;]{0,15}track|no track|track[^.;]{0,20}not (?:known|shown|logged)",
                                           text, flags=re.I))}
    mentions = []                                                           # (position in the text, stage, option)
    for found in re.finditer(r"\bopt(?:ion)?s\b\s*(?:are|is|so far)?\s*[:=]?\s*\(?((?:[12?\-](?:\s*(?:,|/|;|and)\s*|\s+|(?=\W|$))){1,8})",
                             text, flags=re.I):
        for level, value in enumerate(re.findall(r"[12?\-]", found.group(1)), start=2):
            if value in "12":
                mentions.append((found.start() + 0.001 * level, level, int(value)))
    listed = re.match(r"\s*[ABC]((?:[\s,]+[12])+)\s*$", text)                     # "C 1 2": the options of stages 2, 3
    if listed:
        mentions += [(0.001 * level, level, int(value)) for level, value in enumerate(re.findall(r"[12]", listed.group(1)), start=2)]
    for found in re.finditer(r'"(\d)"\s*:\s*([12])\b', text):                    # {"2": 2, "3": 1}
        mentions.append((found.start(), int(found.group(1)), int(found.group(2))))
    filler = r"(?:[\s:=,(\-\u2013\u2192>]|is|has|uses|with|entered|opt\.?|option|selected)*?"
    aside = r"(?:\s*,?\s*track\s+[ABC]\s*(?:\([^)]{0,30}\))?\s*,?)?"          # "stage 4, track B (since 8492), option 2"
    for found in re.finditer(r"\b(?:stage|s)\s*(\d)" + aside + filler + r"([12])\b(?!\s*(?:steps?|times?|lines?))", text, flags=re.I):
        mentions.append((found.start(), int(found.group(1)), int(found.group(2))))
    for found in re.finditer(r"\bopt(?:ion)?\.?\s*([12])\s*(?:at|for|of|in|on|@|\()\s*(?:stage|s)\s*(\d)", text, flags=re.I):
        mentions.append((found.start(), int(found.group(2)), int(found.group(1))))
    stated = {}
    for _, level, value in sorted(mentions):
        stated.setdefault(level, []).append(value)
    named = lambda level, option: level in stated and option in (stated[level][0], stated[level][-1])
    for level, option in enumerate(truth["options"], start=2):
        row[f"option_{level}_stated"] = named(level, option)
    row["last_option_stated"] = bool(truth["options"]) and named(1 + len(truth["options"]), truth["options"][-1])
    return row


def overlap(first: str, second: str) -> float:
    """Share of the distinct words of two texts that they have in common."""
    a, b = set(str(first).lower().split()), set(str(second).lower().split())
    return len(a & b) / len(a | b) if a | b else 1.0


# --------------------------------------------------------------------------------------------------------------
# A reader without a language model, for tests of the whole pipeline
# --------------------------------------------------------------------------------------------------------------
class IdealReader:
    """Reads every choice whose line (or memory entry) it is given and guesses the others uniformly.  Its error
    is the exact prediction, so running the experiments with it checks the predictions, the prompts and the
    scoring.  Its memories are written as ``TRACK=B OPTIONS=1,-,2`` (``-``: not known)."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def known(text: str) -> tuple[int, str | None, dict[int, int]]:
        """Stage, track and options that the text determines: a memory entry first, then the log lines in order."""
        moves = re.findall(r"\[\d+\] (?:stage (\d+) entered|back to stage (\d+))", text)
        stated = re.findall(r"the job is at stage (\d+)", text.split("[")[-1] if moves else text)
        stage = int(stated[-1]) if stated else int(moves[-1][0] or moves[-1][1])
        status_line = re.findall(r"Status at step \d+: the job is at stage (\d+)", text)
        if status_line:                                   # a request for a report states the stage before the lines
            stage = int(status_line[-1])
        track, options = None, {}
        noted = re.findall(r"TRACK=(\w|\?) OPTIONS=([\d,-]*)", text)
        if noted:
            track = None if noted[-1][0] == "?" else noted[-1][0]
            for level, value in enumerate(noted[-1][1].split(","), start=2):
                if value.isdigit():
                    options[level] = int(value)
        for found in re.finditer(r"\[\d+\] (?:stage (\d+) entered, (track|option) (\w) selected|back to stage (\d+))", text):
            if found.group(1):
                level = int(found.group(1))
                options = {k: v for k, v in options.items() if k < level}
                if found.group(2) == "track":
                    track = found.group(3)
                else:
                    options[level] = int(found.group(3))
            else:
                level = int(found.group(4))
                options = {k: v for k, v in options.items() if k <= level}
                track = None if level == 0 else track
        return stage, track, {k: v for k, v in options.items() if k <= stage}

    def configuration(self, text: str) -> dict:
        stage, track, options = self.known(text)
        return {"stage": stage, "track": track or TRACKS[self.rng.integers(len(TRACKS))],
                "options": [options.get(level, int(self.rng.integers(1, 3))) for level in range(2, stage + 1)]}

    def memory(self, text: str, keep_choices: bool) -> str:
        stage, track, options = self.known(text)
        if not keep_choices:
            return f"The job is at stage {stage} and keeps moving."
        return f"stage {stage} TRACK={track or '?'} OPTIONS={','.join(str(options.get(level, '-')) for level in range(2, stage + 1))}"
