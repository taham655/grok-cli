from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .terminal import TerminalUI


APPROVALS_FILENAME = ".grok"
APPROVALS_VERSION = 1


class ApprovalStore:
    def __init__(self, workspace: Path) -> None:
        self.path = workspace / APPROVALS_FILENAME

    def is_approved(self, tool_name: str, params: dict[str, Any]) -> bool:
        fingerprint = self._fingerprint(tool_name, params)
        data = self._load()
        for record in data.get("approvals", []):
            if record.get("tool_name") == tool_name and record.get("fingerprint") == fingerprint:
                return True
        return False

    def remember(self, tool_name: str, params: dict[str, Any], params_preview: str) -> None:
        fingerprint = self._fingerprint(tool_name, params)
        data = self._load()
        approvals = data.setdefault("approvals", [])

        for record in approvals:
            if record.get("tool_name") == tool_name and record.get("fingerprint") == fingerprint:
                return

        approvals.append(
            {
                "tool_name": tool_name,
                "fingerprint": fingerprint,
                "params_preview": params_preview,
            }
        )
        self._save(data)

    def _fingerprint(self, tool_name: str, params: dict[str, Any]) -> str:
        payload = json.dumps(
            {"tool_name": tool_name, "params": params},
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": APPROVALS_VERSION, "approvals": []}

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"version": APPROVALS_VERSION, "approvals": []}

        if not isinstance(data, dict):
            return {"version": APPROVALS_VERSION, "approvals": []}

        approvals = data.get("approvals", [])
        if not isinstance(approvals, list):
            approvals = []

        return {
            "version": data.get("version", APPROVALS_VERSION),
            "approvals": approvals,
        }

    def _save(self, data: dict[str, Any]) -> None:
        payload = json.dumps(data, indent=2, sort_keys=True)
        self.path.write_text(payload + "\n", encoding="utf-8")


class ApprovalManager:
    def __init__(self, workspace: Path, ui: TerminalUI | None = None) -> None:
        self.store = ApprovalStore(workspace)
        self.ui = ui

    def request(self, tool_name: str, params: dict[str, Any]) -> bool:
        if self.store.is_approved(tool_name, params):
            return True

        params_preview = self._build_preview(params)
        choice = self._prompt_user(tool_name, params_preview)

        if choice == "yes_for_folder":
            self.store.remember(tool_name, params, params_preview)
            return True
        if choice == "yes":
            return True
        return False

    def _prompt_user(self, tool_name: str, params_preview: str) -> str:
        if self.ui is not None:
            return self.ui.prompt_approval(tool_name, params_preview)

        print(f"Approval required for {tool_name}")
        if params_preview:
            print(params_preview)
        while True:
            choice = input("[y] yes once  [f] yes for this folder  [n] no > ").strip().lower()
            normalized = self._normalize_choice(choice)
            if normalized is not None:
                return normalized

    def _normalize_choice(self, choice: str) -> str | None:
        if choice in {"y", "yes"}:
            return "yes"
        if choice in {"f", "folder", "yes for this folder", "yes to this for this folder"}:
            return "yes_for_folder"
        if choice in {"n", "no"}:
            return "no"
        return None

    def _build_preview(self, params: dict[str, Any]) -> str:
        lines: list[str] = []
        for key, value in params.items():
            text = repr(value) if isinstance(value, str) else str(value)
            flattened = " ".join(text.split())
            if len(flattened) > 180:
                flattened = flattened[:177] + "..."
            lines.append(f"{key}: {flattened}")
        return "\n".join(lines)
