from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
from typing import Any

import httpx

from .models import JudgeSpec, QuestionRubric
from .prompt import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

RETRIABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class JudgeError(RuntimeError):
    pass


class NonRetriableJudgeError(JudgeError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        try:
            value = json.loads(fenced.group(1).strip())
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    if start < 0:
        raise JudgeError("Judge response contains no JSON object")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if in_string and char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start : index + 1])
                except json.JSONDecodeError as exc:
                    raise JudgeError(f"Malformed judge JSON: {exc}") from exc
                if not isinstance(value, dict):
                    raise JudgeError("Judge JSON is not an object")
                return value
    raise JudgeError("Judge response contains an unterminated JSON object")


def validate_assessment(value: dict[str, Any], rubric: QuestionRubric) -> list[dict[str, Any]]:
    raw_checks = value.get("checks")
    if not isinstance(raw_checks, list):
        raise JudgeError("Judge JSON must contain a checks list")
    expected = {check.check_id for check in rubric.checks}
    parsed: dict[str, dict[str, Any]] = {}
    for raw in raw_checks:
        if not isinstance(raw, dict):
            raise JudgeError("Every judge check must be an object")
        check_id = str(raw.get("check_id", "")).strip()
        if check_id not in expected:
            raise JudgeError(f"Unexpected or missing check_id: {check_id!r}")
        if check_id in parsed:
            raise JudgeError(f"Duplicate judge verdict for {check_id}")
        verdict = str(raw.get("verdict", "")).strip().upper()
        if verdict not in {"PASS", "FAIL"}:
            raise JudgeError(f"Invalid verdict for {check_id}: {verdict!r}")
        try:
            confidence = float(raw.get("confidence", 0.5))
        except (TypeError, ValueError) as exc:
            raise JudgeError(f"Invalid confidence for {check_id}") from exc
        if not math.isfinite(confidence):
            raise JudgeError(f"Non-finite confidence for {check_id}")
        parsed[check_id] = {
            "check_id": check_id,
            "verdict": verdict,
            "reason": str(raw.get("reason", "")).strip(),
            "answer_evidence": str(raw.get("answer_evidence", "")).strip(),
            "confidence": max(0.0, min(1.0, confidence)),
        }
    missing = expected.difference(parsed)
    if missing:
        raise JudgeError(f"Judge omitted checks: {sorted(missing)}")
    return [parsed[check.check_id] for check in rubric.checks]


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                pieces.append(block["text"])
        if pieces:
            return "\n".join(pieces)
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise JudgeError("Judge returned no textual content")


class AsyncJudgeClient:
    def __init__(
        self,
        spec: JudgeSpec,
        *,
        timeout_seconds: float,
        max_retries: int,
        max_tokens: int,
        temperature: float | None,
        json_mode: bool,
    ) -> None:
        self.spec = spec
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.json_mode = json_mode
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            headers={
                "Authorization": f"Bearer {spec.api_key}",
                "Content-Type": "application/json",
            },
        )

    async def __aenter__(self) -> "AsyncJudgeClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.client.aclose()

    async def grade(self, rubric: QuestionRubric, final_answer: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(rubric, final_answer)},
            ],
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(self.spec.extra_body)

        last_error: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            delay = 0.0
            try:
                response = await self.client.post(self.spec.url, json=body)
                if response.status_code >= 400:
                    detail = response.text[:1000]
                    error_type = (
                        JudgeError
                        if response.status_code in RETRIABLE_STATUS
                        else NonRetriableJudgeError
                    )
                    error = error_type(f"HTTP {response.status_code}: {detail}")
                    if response.status_code not in RETRIABLE_STATUS:
                        raise error
                    retry_after = response.headers.get("retry-after")
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            delay = 0.0
                    else:
                        delay = 0.0
                    raise error from None
                payload = response.json()
                message = payload["choices"][0]["message"]
                raw_text = _message_text(message)
                assessment = validate_assessment(extract_json_object(raw_text), rubric)
                return {
                    "checks": assessment,
                    "raw_response": raw_text,
                    "usage": payload.get("usage"),
                }
            except NonRetriableJudgeError as exc:
                last_error = exc
                break
            except (
                httpx.HTTPError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                JudgeError,
            ) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                wait = min(30.0, 2**attempt) + random.random() * 0.25
                if delay > wait:
                    wait = min(60.0, delay)
                logger.warning(
                    "Judge %s failed attempt %d/%d for %s: %s; retrying in %.2fs",
                    self.spec.name,
                    attempt + 1,
                    self.max_retries + 1,
                    rubric.question_id,
                    exc,
                    wait,
                )
                await asyncio.sleep(wait)
        raise JudgeError(
            f"Judge {self.spec.name} failed after {self.max_retries + 1} attempts: {last_error}"
        )
