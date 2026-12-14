"""Build web/data.js from the repository's own research artifacts.

The console (web/index.html) renders whatever is in data.js, so it always reflects the
committed reports, registry, claims register and ADRs. Re-run after new experiments:

    python web/build_data.py

Standard library only. Nothing here invents numbers: every value is read from a file in
the repo, and the source path is carried alongside so the UI can cite it.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data.js"


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def md_table(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"^\|[\s\-|:]+\|$", line):
            continue
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows[1:]  # drop header


def section(md: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}.*?$(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else ""


# --------------------------------------------------------------------------- progress
progress = text("research/PROGRESS.md")
head = {
    "milestone": (re.search(r"\*\*Current milestone:\*\*\s*(.+?)\.\s", progress, re.S) or [None, ""])[1].replace("\n", " "),
    "status_line": (re.search(r"Status:\s*\*\*(.+?)\*\*", progress) or [None, ""])[1],
    "updated": (re.search(r"\*\*Last updated:\*\*\s*([\d-]+)", progress) or [None, ""])[1],
}

findings = []
for chunk in re.split(r"\n(?=\d\. )", section(progress, "Critical findings (they change the research plan)")):
    chunk = " ".join(chunk.split())
    m = re.match(r"\d\.\s+(.*)", chunk)
    if m:
        findings.append(m.group(1))

blockers = [" ".join(b.split()) for b in re.findall(r"^- (BLK-[^\n]*(?:\n  [^\n]*)*)", section(progress, "Blockers"), re.M)]
caveats = [" ".join(b.split()) for b in re.findall(r"^- (Sealing caveat[^\n]*(?:\n  [^\n]*)*)", section(progress, "Blockers"), re.M)]
next_tasks = [" ".join(t.split()) for t in re.findall(r"^\d\. (.*?)(?=\n\d\. |\Z)", section(progress, "Next dependent tasks (awaiting researcher decisions)"), re.S | re.M)]
compute = " ".join(section(progress, "Compute consumption").split())

# --------------------------------------------------------------------------- baselines
base = jload("reports/milestone1-dev-baselines.json")
models = base["models"]

KIND = {
    "b0-uniform": ("B0", "Uniform", "reference"),
    "b1-prior": ("B1", "Train-split prior", "reference"),
    "b2-tfidf-logreg": ("B2", "TF-IDF + logistic regression (temp-scaled)", "learned"),
    "b2-tfidf-logreg-uncalibrated": ("B2u", "TF-IDF + logistic regression (uncalibrated)", "learned"),
    "probe-last-mention": ("P1", "Probe: last mention", "probe"),
    "probe-naive-recency": ("P2", "Probe: naive recency", "probe"),
    "e008-template-parser+symbolic": ("E008", "Template parser + symbolic solver", "control"),
    "b7-symbolic-oracle-PRIVILEGED": ("B7", "Symbolic oracle (privileged gold events)", "oracle"),
}
leaderboard = []
for key, m in models.items():
    code, label, kind = KIND.get(key, (key, key, "other"))
    leaderboard.append({
        "id": key, "code": code, "label": label, "kind": kind,
        "accuracy": m["accuracy"], "ci": m["accuracy_ci95"], "nll": m["nll"], "brier": m["brier"],
        "ece": m["ece_top_label_15"], "aurc": m["aurc"],
        "answerable_acc": m["answerable_acc"], "unanswerable_acc": m["unanswerable_acc"],
        "invalid": m["invalid_rate"],
    })

families = sorted(next(iter(models.values()))["by_family"].keys())
by_family = {k: m["by_family"] for k, m in models.items()}
by_depth = {k: m["by_event_depth"] for k, m in models.items()}
recency = by_family["probe-naive-recency"]
solved_by_recency = [f for f in families if recency[f] >= 0.999]
discriminative = [f for f in families if f not in solved_by_recency]

pairs = []
for name, v in base["paired_comparisons"].items():
    if name.startswith("_"):
        continue
    a, b = name.split(" vs ")
    d = v["accuracy_diff"]
    pairs.append({"a": a, "b": b, "diff": d["estimate"], "lo": d["ci"][0], "hi": d["ci"][1],
                  "clusters": d["n_resampling_units"], "mcnemar_b": v["mcnemar"]["b"], "mcnemar_c": v["mcnemar"]["c"],
                  "p_two_sided": v["mcnemar"]["p_two_sided"]})
holm = {k: v for k, v in base["paired_comparisons"].get("_holm_on_accuracy_one_sided", {}).items()}
for p in pairs:
    h = holm.get(f"{p['a']} vs {p['b']}")
    p["holm_reject"] = h["reject"] if h else None
    p["holm_p"] = h["p_adjusted"] if h else None

# --------------------------------------------------------------------------- data integrity
val = jload("reports/data-validation.json")
splits = {k: {"n": s["n"], "templates": s.get("templates"), "undetermined": s.get("undetermined_rate_overall"),
              "answer_p": (s.get("answer_position") or {}).get("p_value")} for k, s in val["summaries"].items()}
family_counts = {k: s["families"] for k, s in val["summaries"].items() if "families" in s}

cont = jload("reports/contamination-audit.json")
contamination = [{"pair": k, "exact": v["exact"], "normalized": v["normalized"], "structure": v["structure"],
                  "program": v["program"], "skeleton": v["skeleton"], "near": v["near_duplicates"]["cross_pairs"]}
                 for k, v in cont["pairs"].items()]

freeze = jload("research/benchmark-freeze.json")
freeze_meta = {k: freeze[k] for k in ("benchmark", "status", "generator_version", "protocol_version", "schema_version", "created_at")}
freeze_meta["tracked_files"] = len(freeze["files"])

# --------------------------------------------------------------------------- registry / hypotheses / claims / adrs
registry = [{k: e.get(k) for k in ("experiment_id", "hypothesis_id", "title", "description", "status", "milestone",
                                    "dataset", "blocked_by", "conclusion")} for e in jload("reports/registry.json")]

hyp = []
hy_text = text("configs/hypotheses.yaml")
for m in re.finditer(r"^  (H\d):\n    role: (\w+)\n    statement: >-?\n((?:      .*\n)+)", hy_text, re.M):
    hyp.append({"id": m[1], "role": m[2], "statement": " ".join(m[3].split())})
hyp_status = (re.search(r"^status: (\w+)", hy_text, re.M) or [None, ""])[1]
for h in hyp:
    mm = re.search(rf"^  {h['id']}:.*?(?:endpoints?: (.+?)\n)", hy_text, re.S | re.M)
    h["endpoint"] = mm[1].strip() if mm else ""

claims = []
for r in md_table(text("paper/claims-register.md")):
    if len(r) >= 6:
        claims.append({"id": r[0], "claim": r[1], "required": r[2], "have": r[3], "need": r[4],
                       "status": re.sub(r"[*]", "", r[5]).split(" (")[0].strip()})

adrs = []
for r in md_table(text("research/decisions/README.md")):
    if len(r) >= 3:
        adrs.append({"id": re.sub(r"[\[\]]", "", re.sub(r"\(.*?\)", "", r[0])).strip(), "title": r[1], "status": r[2]})
# README links look like [ADR-001](file.md): keep file for the UI
for a, path in zip(adrs, sorted((ROOT / "research/decisions").glob("ADR-*.md"))):
    a["file"] = "research/decisions/" + path.name

# --------------------------------------------------------------------------- assemble
data = {
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git": {"commit": git("rev-parse", "--short", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit_date": git("log", "-1", "--format=%cs")},
    "progress": {**head, "findings": findings, "blockers": blockers, "caveats": caveats, "next": next_tasks, "compute": compute},
    "dataset": base["dataset"],
    "leaderboard": leaderboard,
    "families": families,
    "solved_by_recency": solved_by_recency,
    "discriminative": discriminative,
    "by_family": by_family,
    "by_depth": by_depth,
    "pairs": pairs,
    "splits": splits,
    "family_counts": family_counts,
    "validation_ok": val["ok"],
    "contamination": contamination,
    "contamination_scope": cont.get("scope_note", ""),
    "freeze": freeze_meta,
    "registry": registry,
    "hypotheses": {"status": hyp_status, "items": hyp},
    "claims": claims,
    "adrs": adrs,
}

OUT.write_text("/* Generated by web/build_data.py from the repo's reports. Do not edit by hand. */\n"
               "window.APEX = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n", encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size/1024:.1f} KB)  models={len(leaderboard)} "
      f"experiments={len(registry)} claims={len(claims)} adrs={len(adrs)} findings={len(findings)} "
      f"blockers={len(blockers)} next={len(next_tasks)} hyp={len(hyp)}")
