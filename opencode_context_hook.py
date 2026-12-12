"""Pass OpenCode's context ownership through the Responses and Chat bridges."""
from __future__ import annotations

from typing import Any

from litellm.exceptions import ContextWindowExceededError
from litellm.integrations.custom_logger import CustomLogger


def _is_opencode_request(data: dict) -> bool:
    # LiteLLM snapshots the incoming HTTP headers here before calling hooks.
    headers = data.get("proxy_server_request", {}).get("headers", {})
    return bool(headers.get("x-opencode-client"))


class OpenCodeContextHook(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: Any, cache: Any, data: dict, call_type: str,
    ) -> dict | None:
        if call_type not in ("aresponses", "acompletion") or not _is_opencode_request(data):
            return None
        data["extra_body"] = {**(data.get("extra_body") or {}), "gateway_preserve_context": True}
        return data

    async def async_post_call_failure_hook(
        self, request_data: dict, original_exception: Exception, user_api_key_dict: Any,
        traceback_str: str | None = None,
    ) -> None:
        if isinstance(original_exception, ContextWindowExceededError) and _is_opencode_request(request_data):
            # LiteLLM 1.108 uses its HTTP status as the wire code. Friday Gateway
            # classifies the top-level error type as well as the code.
            original_exception.type = "context_length_exceeded"


opencode_context_hook = OpenCodeContextHook()
