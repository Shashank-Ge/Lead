"""B6: Jev adapter (TypeSafe AI), via the OpenRouter Decisions API.

Interface source (verified 2026-12-03, see research/competitive-analysis.md):
OpenRouter API reference, "Submit a decisions questions-and-answers request".
``POST https://openrouter.ai/api/alpha/decisions``, Bearer auth. Request body:
``{model, state, questions: {name: {type: "choice", instructions, criteria: {option: guidance}}}}``.
The response has ``answers[name] = {type: "choice", choice, confidence, probabilities:
{option: p}}`` or ``{type: "refusal"}``, plus ``usage {input_tokens, output_tokens, cost}``.
The endpoint is marked **Alpha: the shape may change**. A response that does not match
the expected shape is recorded as INVALID, never coerced.

Option naming: Sun et al. (2026, arXiv:2609.26758) show that typed decision models
follow the option *name* over the bound definition. We therefore name options by their
visible text and bind no extra definition (``criteria[text] = text``). This choice is
frozen in configs/baselines/jev.yaml, and ``option_naming: id`` exists only as an
ablation.

No measurement has been made: no credentials are available (BLOCKED, E006).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal

from apex.baselines.base import BlockedError, Capabilities
from apex.schemas.decision import DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction, PredictionStatus, Telemetry

DEFAULT_URL = "https://openrouter.ai/api/alpha/decisions"
QUESTION_NAME = "answer"


@dataclass(frozen=True)
class JevConfig:
    model: str = "typesafe/jev-1.13"  # model id string from the OpenRouter example
    url: str = DEFAULT_URL
    api_key_env: str = "OPENROUTER_API_KEY"
    # provisional; a 10 s rule is reported for one JevBench leaderboard (UNVERIFIED)
    timeout_s: float = 10.0
    max_retries: int = 2  # retries on 429/5xx/network only; never on 4xx validation errors
    backoff_s: float = 2.0
    option_naming: Literal["text", "id"] = "text"


def build_payload(request: DecisionRequest, cfg: JevConfig) -> dict[str, Any]:
    names = [o.text if cfg.option_naming == "text" else o.id for o in request.input.options]
    if len(set(names)) != len(names):
        raise ValueError("option names must be unique")
    return {
        "model": cfg.model,
        "state": request.input.state,
        "questions": {
            QUESTION_NAME: {
                "type": "choice",
                "instructions": request.input.question,
                "criteria": {n: o.text for n, o in zip(names, request.input.options, strict=True)},
            }
        },
    }


def parse_response(body: dict[str, Any], request: DecisionRequest, cfg: JevConfig,
                   model_id: str, latency_ms: float, mocked: bool = False) -> DecisionPrediction:
    names = {(o.text if cfg.option_naming == "text" else o.id): o.id for o in request.input.options}
    usage = body.get("usage") or {}
    tel = Telemetry(latency_ms=latency_ms, input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"), cost_usd=usage.get("cost"),
                    provider_request_id=body.get("id"), mocked=mocked)
    base = {"request_id": request.request_id, "model_id": model_id, "telemetry": tel, "raw": body}
    ans = (body.get("answers") or {}).get(QUESTION_NAME)
    if not isinstance(ans, dict):
        return DecisionPrediction(**base, status=PredictionStatus.INVALID, error="missing answer")
    if ans.get("type") == "refusal":
        return DecisionPrediction(**base, status=PredictionStatus.REFUSAL, error="refusal")
    probs = ans.get("probabilities")
    if ans.get("type") != "choice" or not isinstance(probs, dict) or set(probs) != set(names):
        return DecisionPrediction(**base, status=PredictionStatus.INVALID,
                                  error="unexpected answer shape")
    try:
        mapped = {names[k]: float(v) for k, v in probs.items()}
    except (TypeError, ValueError):
        return DecisionPrediction(**base, status=PredictionStatus.INVALID, error="non-numeric")
    # Validation (sum to 1 etc.) is enforced by the runner, not repaired here.
    return DecisionPrediction(**base, probabilities=mapped)


class JevAdapter:
    def __init__(self, cfg: JevConfig | None = None, transport: Any = None) -> None:
        self.cfg = cfg or JevConfig()
        self.model_id = f"b6-jev:{self.cfg.model}:{self.cfg.option_naming}"
        self._transport = transport  # injected for mock tests; None -> real HTTP
        if transport is None and not os.environ.get(self.cfg.api_key_env):
            raise BlockedError(f"{self.cfg.api_key_env} not set; Jev measurements are BLOCKED")

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL, TaskType.BINARY}),
                            paid=True, notes="Hosted API; latency is network-inclusive.")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            result: dict[str, Any] = self._transport(payload)
            return result
        req = urllib.request.Request(
            self.cfg.url, data=json.dumps(payload).encode(), method="POST",
            headers={"Authorization": f"Bearer {os.environ[self.cfg.api_key_env]}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
            data: dict[str, Any] = json.loads(resp.read())
            return data

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        payload = build_payload(request, self.cfg)
        last_err = ""
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.perf_counter()
            try:
                body = self._post(payload)
                return parse_response(body, request, self.cfg, self.model_id,
                                      1000 * (time.perf_counter() - t0),
                                      mocked=self._transport is not None)
            except urllib.error.HTTPError as e:
                last_err = f"http {e.code}"
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except TimeoutError:
                return DecisionPrediction(request_id=request.request_id, model_id=self.model_id,
                                          status=PredictionStatus.TIMEOUT, error="timeout")
            except (urllib.error.URLError, OSError) as e:
                last_err = type(e).__name__  # message may contain URLs; keep it terse
            time.sleep(self.cfg.backoff_s * (2**attempt))
        return DecisionPrediction(request_id=request.request_id, model_id=self.model_id,
                                  status=PredictionStatus.ERROR, error=last_err)
