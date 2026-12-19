from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request
import uuid

from .memory import Memory, MemoryContextItem, register_memory, require

DEFAULT_LOOM_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_LOOM_API_TOKEN_ENV = "LOOM_API_TOKEN"
DEFAULT_LOOM_ORG = "longmemeval_v2"
DEFAULT_LOOM_AGENT_ID = "longmemeval-v2"
DEFAULT_TOP_K = 20
DEFAULT_SEARCH_MODE = "hybrid"
DEFAULT_ALPHA = 0.5
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_STEPS_PER_TRAJECTORY = 200
DEFAULT_MAX_CHARS_PER_STEP = 2000
LOOM_STATE_FILENAME = "loom_state.json"


def _goal_to_text(raw_goal: Any) -> str:
    if isinstance(raw_goal, str):
        text = raw_goal.strip()
        return text if text else "<goal not found>"
    if isinstance(raw_goal, list):
        parts = [part.strip() for part in raw_goal if isinstance(part, str) and part.strip()]
        if parts:
            return " ".join(parts)
    return "<goal not found>"


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _state_text(state: Any, max_chars: int) -> str:
    if isinstance(state, str):
        return _truncate(state.strip(), max_chars)
    if isinstance(state, dict):
        parts: list[str] = []
        url = state.get("url")
        if isinstance(url, str) and url.strip():
            parts.append(f"URL: {url.strip()}")
        for key in ("observation", "axtree", "text", "content", "summary", "dom"):
            val = state.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
                break
        if parts:
            return _truncate("\n".join(parts), max_chars)
    return ""


def _action_text(action: Any, max_chars: int) -> str:
    if isinstance(action, str):
        return _truncate(action.strip(), max_chars)
    if isinstance(action, dict):
        for key in ("action", "command", "text", "raw"):
            val = action.get(key)
            if isinstance(val, str) and val.strip():
                return _truncate(val.strip(), max_chars)
        return _truncate(json.dumps(action, ensure_ascii=True, sort_keys=True), max_chars)
    return ""


def format_trajectory_messages(
    trajectory: dict[str, object],
    *,
    max_steps: int = DEFAULT_MAX_STEPS_PER_TRAJECTORY,
    max_chars_per_step: int = DEFAULT_MAX_CHARS_PER_STEP,
) -> tuple[str, list[dict[str, str]]]:
    """Convert a LongMemEval-V2 trajectory dict into Loom memory messages."""
    raw_id = trajectory.get("id")
    trajectory_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else uuid.uuid4().hex
    goal = _goal_to_text(trajectory.get("goal"))
    outcome = trajectory.get("outcome")
    start_url = trajectory.get("start_url")

    header_lines = [f"Trajectory ID: {trajectory_id}", f"Goal: {goal}"]
    if isinstance(start_url, str) and start_url.strip():
        header_lines.append(f"Start URL: {start_url.strip()}")
    if isinstance(outcome, str) and outcome.strip():
        header_lines.append(f"Outcome: {outcome.strip()}")

    messages: list[dict[str, str]] = [
        {"role": "user", "content": "\n".join(header_lines)},
    ]

    states = trajectory.get("states")
    actions = trajectory.get("actions")
    state_list = states if isinstance(states, list) else []
    action_list = actions if isinstance(actions, list) else []
    step_count = min(max(len(state_list), len(action_list)), max_steps)

    step_chunks: list[str] = []
    for idx in range(step_count):
        lines = [f"Step {idx}:"]
        if idx < len(state_list):
            st = _state_text(state_list[idx], max_chars_per_step)
            if st:
                lines.append(f"State: {st}")
        if idx < len(action_list):
            act = _action_text(action_list[idx], max_chars_per_step)
            if act:
                lines.append(f"Action: {act}")
        if len(lines) > 1:
            step_chunks.append("\n".join(lines))

    if step_chunks:
        messages.append({"role": "assistant", "content": "\n\n".join(step_chunks)})

    return trajectory_id, messages


@register_memory
class LoomMemory(Memory):
    """ClickHouse Loom HTTP memory backend for LongMemEval-V2.

    Connects to a running ClickHouse Loom server (https://github.com/ClickHouse/loom)
    using its standard /v1/memory.set_from_messages (or /v1/memory.set) and
    /v1/memory.search REST endpoints.
    """

    memory_type = "loom"

    def __init__(self, memory_params: dict[str, object]) -> None:
        super().__init__(memory_params)
        raw_base_url = memory_params.get("base_url") or os.environ.get(
            "LOOM_BASE_URL", DEFAULT_LOOM_BASE_URL
        )
        require(
            isinstance(raw_base_url, str) and raw_base_url.strip(),
            "loom base_url must be a non-empty string",
        )
        self.base_url = raw_base_url.strip().rstrip("/")

        token_env = memory_params.get("api_token_env", DEFAULT_LOOM_API_TOKEN_ENV)
        require(
            isinstance(token_env, str) and token_env.strip(),
            "loom api_token_env must be a non-empty string",
        )
        self.api_token_env = token_env.strip()

        raw_org = memory_params.get("org", DEFAULT_LOOM_ORG)
        require(isinstance(raw_org, str) and raw_org.strip(), "loom org must be a non-empty string")
        self.org = raw_org.strip()

        raw_namespace = memory_params.get("namespace")
        if isinstance(raw_namespace, str) and raw_namespace.strip():
            self.namespace = raw_namespace.strip()
        else:
            self.namespace = f"lmev2-{uuid.uuid4().hex[:12]}"

        raw_agent_id = memory_params.get("agent_id", DEFAULT_LOOM_AGENT_ID)
        require(
            isinstance(raw_agent_id, str) and raw_agent_id.strip(),
            "loom agent_id must be a non-empty string",
        )
        self.agent_id = raw_agent_id.strip()

        raw_ingest_mode = memory_params.get("ingest_mode", "messages")
        require(
            raw_ingest_mode in ("messages", "direct"),
            f"loom ingest_mode must be 'messages' or 'direct', got {raw_ingest_mode!r}",
        )
        self.ingest_mode = str(raw_ingest_mode)

        self.top_k = int(memory_params.get("top_k", DEFAULT_TOP_K))
        require(self.top_k > 0, "loom top_k must be positive")

        raw_search_mode = memory_params.get("search_mode", DEFAULT_SEARCH_MODE)
        require(
            isinstance(raw_search_mode, str) and raw_search_mode.strip(),
            "loom search_mode must be a non-empty string",
        )
        self.search_mode = raw_search_mode.strip()

        self.alpha = float(memory_params.get("alpha", DEFAULT_ALPHA))
        self.timeout_seconds = float(memory_params.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
        self.max_steps_per_trajectory = int(
            memory_params.get("max_steps_per_trajectory", DEFAULT_MAX_STEPS_PER_TRAJECTORY)
        )
        self.max_chars_per_step = int(
            memory_params.get("max_chars_per_step", DEFAULT_MAX_CHARS_PER_STEP)
        )
        self._inserted_trajectory_ids: list[str] = []

    def _auth_token(self) -> str:
        return os.environ.get(self.api_token_env, "").strip()

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        token = self._auth_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req = urllib_request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Loom HTTP {exc.code} on {path}: {detail}") from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(f"Loom connection error on {path}: {exc.reason}") from exc

        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        require(isinstance(parsed, dict), f"Loom {path} returned non-object JSON")
        return parsed

    def insert(self, trajectory: dict[str, object]) -> None:
        trajectory_id, messages = format_trajectory_messages(
            trajectory,
            max_steps=self.max_steps_per_trajectory,
            max_chars_per_step=self.max_chars_per_step,
        )
        if trajectory_id in self._inserted_trajectory_ids:
            return

        if self.ingest_mode == "direct":
            content = "\n\n".join(m["content"] for m in messages)
            payload: dict[str, Any] = {
                "org": self.org,
                "namespace": self.namespace,
                "agent_id": self.agent_id,
                "memory_key": f"trajectory:{trajectory_id}",
                "content": content,
                "metadata": {"trajectory_id": trajectory_id},
            }
            self._post_json("/v1/memory.set", payload)
        else:
            payload = {
                "org": self.org,
                "namespace": self.namespace,
                "agent_id": self.agent_id,
                "session_id": trajectory_id,
                "messages": messages,
            }
            self._post_json("/v1/memory.set_from_messages", payload)

        self._inserted_trajectory_ids.append(trajectory_id)

    def query(
        self,
        query: str,
        query_image: str | None = None,
    ) -> list[MemoryContextItem]:
        _ = query_image
        payload: dict[str, Any] = {
            "org": self.org,
            "namespace": self.namespace,
            "query": query,
            "top_k": self.top_k,
            "search_mode": self.search_mode,
            "alpha": self.alpha,
            "namespace_scope": "this",
        }
        resp = self._post_json("/v1/memory.search", payload)
        hits = resp.get("results") or []
        require(isinstance(hits, list), "Loom /v1/memory.search results must be a list")

        items: list[MemoryContextItem] = []
        for idx, hit in enumerate(hits, start=1):
            if not isinstance(hit, dict):
                continue
            excerpt = str(hit.get("content_excerpt") or hit.get("content") or "").strip()
            if not excerpt:
                continue
            key = str(hit.get("memory_key") or "").strip()
            prefix = f"[Memory {idx} | {key}] " if key else f"[Memory {idx}] "
            items.append({"type": "text", "value": prefix + excerpt})
        return items

    def _save_backend(self, output_dir: Path) -> None:
        state = {
            "base_url": self.base_url,
            "org": self.org,
            "namespace": self.namespace,
            "agent_id": self.agent_id,
            "inserted_trajectory_ids": list(self._inserted_trajectory_ids),
        }
        (output_dir / LOOM_STATE_FILENAME).write_text(
            json.dumps(state, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    def _load_backend(self, input_dir: Path) -> None:
        state_path = input_dir / LOOM_STATE_FILENAME
        if not state_path.exists():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        require(isinstance(state, dict), "Invalid loom_state.json")
        if isinstance(state.get("namespace"), str) and state["namespace"].strip():
            self.namespace = state["namespace"].strip()
        if isinstance(state.get("org"), str) and state["org"].strip():
            self.org = state["org"].strip()
        if isinstance(state.get("inserted_trajectory_ids"), list):
            self._inserted_trajectory_ids = [
                str(tid) for tid in state["inserted_trajectory_ids"] if isinstance(tid, str) and tid
            ]
