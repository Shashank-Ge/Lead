"""Surface realization of abstract programs into model-visible text.

Two disjoint template sets:

* ``A``: in-distribution (train/dev/calibration/test).
* ``B``: held-out paraphrases, used only for the OOD split. This tests whether a
  system learned the semantics or the templates.

A fixed rules preamble is prepended to every state. It is identical across examples, so
it carries no label information, and it states the semantics a solver must apply. A
system that is not told the authority/cancellation rules cannot be fairly expected to
apply them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from apex.data.state_machine import CancelEvent, Event, Program, SetEvent

BASE_TIME = datetime(2026, 3, 1, 0, 0)

RULES_PREAMBLE = (
    "Rules for reading these records:\n"
    "1. Each record has an effective time. Records may appear in any order; the order in "
    "which they are listed does not matter.\n"
    "2. A field's value is given by the record with the latest effective time at or before "
    "the time asked about.\n"
    "3. If two records set the same field at the same effective time, the more "
    "authoritative source wins: system of record > operations log > customer email = "
    "daily summary. If they are equally authoritative and disagree, the value cannot be "
    "determined.\n"
    "4. A cancelled record has no effect from the cancellation time onward.\n"
    "5. A temporary value applies only until its stated end time.\n"
    "6. A conditional record applies only if its condition held just before its "
    "effective time; if that cannot be established, the outcome cannot be determined.\n"
    "7. If no record establishes the value, it cannot be determined."
)

UNDETERMINED_TEXT = "Cannot be determined from the records"


def ts(minutes: int) -> str:
    return (BASE_TIME + timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M")


# template set -> kind -> variants
TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "A": {
        "set": (
            "[{t}] ({ref}) {ent} {prop} set to {val}.",
            "[{t}] ({ref}) Update: the {prop} of {ent} is now {val}.",
            "[{t}] ({ref}) {ent}: {prop} -> {val}.",
        ),
        "cond": (
            "[{t}] ({ref}) If {cent}'s {cprop} is {cval} at that time, {ent}'s {prop} "
            "becomes {val}.",
            "[{t}] ({ref}) Conditional update: {ent} {prop} -> {val}, only if {cent} "
            "{cprop} is {cval}.",
        ),
        "temp": (
            "[{t}] ({ref}) {ent}'s {prop} is temporarily {val} until {until}.",
            "[{t}] ({ref}) Temporary: {ent} {prop} -> {val} (ends {until}).",
        ),
        "cancel": (
            "[{t}] ({ref}) Record {target} is cancelled.",
            "[{t}] ({ref}) Reversal: record {target} is void.",
        ),
        "summary": ("Snapshot as of {t}: {ent} {prop} = {val}.",),
        "question": (
            "As of {t}, what is the {prop} of {ent}?",
            "What was {ent}'s {prop} at {t}?",
        ),
    },
    "B": {
        "set": (
            "At {t}, record {ref} changed {ent}'s {prop} to {val}.",
            "{ref}, effective {t}: {ent} now has {prop} {val}.",
        ),
        "cond": (
            "Effective {t}, provided {cent} has {cprop} {cval}, record {ref} sets {ent}'s "
            "{prop} to {val}.",
        ),
        "temp": ("From {t} until {until}, record {ref} places {ent}'s {prop} at {val}.",),
        "cancel": ("At {t}, record {ref} revokes record {target}.",),
        "summary": ("Recap (valid at {t}) lists {ent} with {prop} {val}.",),
        "question": ("Considering everything up to {t}, which {prop} does {ent} have?",),
    },
}


@dataclass(frozen=True)
class Rendered:
    state: str
    question: str
    template_id: str
    documents: tuple[tuple[str, str], ...]  # (doc id, text)


def render(program: Program, template_set: str, rng: random.Random) -> Rendered:
    tpl = TEMPLATES[template_set]
    style = {k: rng.randrange(len(v)) for k, v in tpl.items()}

    def line(e: Event) -> str:
        if isinstance(e, CancelEvent):
            return tpl["cancel"][style["cancel"]].format(t=ts(e.time), ref=e.id, target=e.target)
        assert isinstance(e, SetEvent)
        fields = {"t": ts(e.time), "ref": e.id, "ent": e.entity, "prop": e.prop, "val": e.value}
        if e.source == "daily summary":
            return tpl["summary"][style["summary"]].format(**fields)
        if e.condition is not None:
            c = e.condition
            return tpl["cond"][style["cond"]].format(
                **fields, cent=c.entity, cprop=c.prop, cval=c.value)
        if e.until is not None:
            return tpl["temp"][style["temp"]].format(**fields, until=ts(e.until))
        return tpl["set"][style["set"]].format(**fields)

    # group into documents by source, preserving ingestion order within and across docs
    docs: dict[str, list[str]] = {}
    for e in program.events:
        docs.setdefault(e.source, []).append(line(e))
    sections = []
    documents = []
    for i, (src, lines) in enumerate(docs.items(), start=1):
        body = "\n".join(lines)
        documents.append((f"doc{i}", body))
        sections.append(f"=== Document {i}: {src} ===\n{body}")
    state = RULES_PREAMBLE + "\n\n" + "\n\n".join(sections)
    q = program.query
    question = tpl["question"][style["question"]].format(t=ts(q.time), prop=q.prop, ent=q.entity)
    template_id = template_set + "." + "".join(str(style[k]) for k in sorted(style))
    return Rendered(state, question, template_id, tuple(documents))
