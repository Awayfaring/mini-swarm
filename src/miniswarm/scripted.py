"""Scripted model replies for tests and `--scripted` dry runs (no API, no key).

ScriptedResponseModel is mini-swe-agent's LitellmResponseModel with the API call replaced: each call returns the next
scripted reply as a Responses-API response, so mini's parsing, format errors, observations and cost accounting run.
A reply is a string (one bash command), a list of output items (`fc`, `reasoning`, `msg` build them), a dict
{"output": [...], "usage": {...}, "cost": 0.01, "status": ...}, or {"error": "<litellm exception name>"} to raise that
API error. The last reply repeats when the script runs out.
"""

import copy
import itertools
import json
import time
from pathlib import Path
from typing import Any

from minisweagent.models.litellm_response_model import LitellmResponseModel, LitellmResponseModelConfig

_ids = itertools.count(1)


def fc(command: str, call_id: str | None = None) -> dict:
    """A `bash` function_call output item."""
    n = next(_ids)
    return {"type": "function_call", "id": f"fc_{n}", "call_id": call_id or f"call_{n}", "name": "bash",
            "arguments": json.dumps({"command": command}), "status": "completed"}


def reasoning(enc: str = "enc") -> dict:
    """A reasoning output item carrying encrypted_content."""
    return {"type": "reasoning", "id": f"rs_{next(_ids)}", "summary": [], "encrypted_content": enc}


def msg(text: str) -> dict:
    """An assistant message output item."""
    return {"type": "message", "id": f"msg_{next(_ids)}", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


class ScriptedResponseModelConfig(LitellmResponseModelConfig):
    model_name: str = "scripted"
    replies: list[Any] | str = []
    """The replies, or the path of a JSON file holding them."""
    cost_tracking: str = "ignore_errors"


class _Response(dict):
    """A response as a dict whose keys are also attributes (mini reads `response.output`)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class ScriptedResponseModel(LitellmResponseModel):
    def __init__(self, **kwargs):
        super().__init__(config_class=ScriptedResponseModelConfig, **kwargs)
        replies = self.config.replies
        self.replies = json.loads(Path(replies).read_text()) if isinstance(replies, str) else list(replies)
        self.inputs: list[list[dict]] = []      # every request's input, as it would have been sent
        self.kwargs: list[dict] = []            # and its extra arguments (tool_choice)
        self._i = 0

    def _query(self, messages: list[dict], **kwargs) -> dict:
        self.inputs.append(copy.deepcopy(messages))
        self.kwargs.append(kwargs)
        if not self.replies:
            raise RuntimeError("the script has no replies")
        reply = copy.deepcopy(self.replies[min(self._i, len(self.replies) - 1)])
        self._i += 1
        if isinstance(reply, dict) and "error" in reply:
            import litellm

            raise getattr(litellm.exceptions, reply["error"])(message=f"scripted {reply['error']}", model="scripted",
                                                              llm_provider="openai")
        if isinstance(reply, str):
            reply = {"output": [fc(reply)]}
        elif isinstance(reply, list):
            reply = {"output": reply}
        out = reply["output"]
        usage = reply.get("usage") or {"input_tokens": len(json.dumps(messages)) // 4,
                                       "output_tokens": len(json.dumps(out)) // 4}
        return _Response(id=f"resp_{next(_ids)}", object="response", created_at=int(time.time()),
                         model=self.config.model_name, status=reply.get("status", "completed"),
                         incomplete_details=reply.get("incomplete_details"), output=out, usage=usage,
                         _cost=reply.get("cost", 0.0))

    def _calculate_cost(self, response) -> dict[str, float]:
        return {"cost": response.pop("_cost", 0.0)}
