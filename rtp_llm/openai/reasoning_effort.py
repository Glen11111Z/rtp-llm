"""Model-specific reasoning effort validation without JSON type coercion."""

from typing import Any, Callable, Dict, Optional

V41_EFFORT_BUDGETS = {
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}


def normalize_v41_reasoning_effort(value: Any) -> int:
    # The request converter handles `none` as a thinking switch. Explicitly
    # enabled thinking with `none` uses the recipe's default effort.
    if value is None or value == "none":
        return 75
    if type(value) is int and 1 <= value <= 100:
        return value
    if type(value) is str and value in V41_EFFORT_BUDGETS:
        return V41_EFFORT_BUDGETS[value]
    raise ValueError(
        "reasoning_effort must be an integer in 1..100 or "
        "none/minimal/low/medium/high/xhigh/max"
    )


def _normalize_effort(value, default, table, number_fn, message):
    if value is None:
        return default
    if type(value) is str and value in table:
        return table[value]
    result = number_fn(value)
    if result is None:
        raise ValueError(message)
    return result


INKLING2_EFFORT_LEVELS = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}


def normalize_inkling2_reasoning_effort(value: Any) -> float:
    return _normalize_effort(
        value,
        0.9,
        INKLING2_EFFORT_LEVELS,
        lambda v: float(v) if type(v) in (int, float) and 0.0 <= v <= 0.99 else None,
        "reasoning_effort must be a number in [0.0, 0.99] or none/minimal/low/medium/high/xhigh/max",
    )


HY4_EFFORT_VALUES = {
    "no_think": "no_think",
    "none": "no_think",
    "minimal": "no_think",
    "low": "high",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def normalize_hy4_reasoning_effort(value: Any) -> str:
    """Normalize OpenAI / Mint reasoning_effort values into Hy4's ``no_think|high|max`` enum."""
    return _normalize_effort(
        value,
        "high",
        HY4_EFFORT_VALUES,
        lambda v: (
            ("max" if v >= 90 else "high")
            if type(v) is int and 1 <= v <= 100
            else None
        ),
        "reasoning_effort must be an integer in 1..100 or no_think/none/minimal/low/medium/high/xhigh/max",
    )


ERNIE55_EFFORT_VALUES = {
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def normalize_ernie55_reasoning_effort(value: Any) -> str:
    """Normalize OpenAI / Mint reasoning_effort values into ERNIE-5.5's ``none|low|medium|high`` enum."""
    return _normalize_effort(
        value,
        "high",
        ERNIE55_EFFORT_VALUES,
        lambda v: (
            ("low" if v <= 33 else ("medium" if v <= 66 else "high"))
            if type(v) is int and 1 <= v <= 100
            else None
        ),
        "reasoning_effort must be an integer in 1..100 or none/minimal/low/medium/high/xhigh/max",
    )


def extract_raw_reasoning_effort(request: Any, ctk: Dict[str, Any]) -> Any:
    if request.reasoning_effort is not None:
        return request.reasoning_effort
    return ctk["reasoning_effort"] if "reasoning_effort" in ctk else None


def _ctk_thinking_type(ctk: Dict[str, Any]) -> Any:
    thinking = ctk["thinking"] if "thinking" in ctk else None
    return thinking["type"] if type(thinking) is dict and "type" in thinking else None


def is_request_thinking_disabled(request: Any, ctk: Dict[str, Any]) -> bool:
    return (
        request.disable_thinking()
        or (request.thinking is not None and request.thinking.type == "disabled")
        or ("thinking_mode" in ctk and ctk["thinking_mode"] == "disabled")
        or _ctk_thinking_type(ctk) == "disabled"
    )


def resolve_request_reasoning_effort(
    request: Any,
    normalizer: Callable[[Any], Any],
    *,
    disabled_value: Any,
    enabled_value: Any = None,
    default_disabled: bool = False,
    strip_str: bool = False,
    ctk: Optional[Dict[str, Any]] = None,
) -> Any:
    """Resolve effective request reasoning effort across thinking switches, ctk, and extra_configs."""
    from rtp_llm.config.generate_config import ThinkingMode

    if ctk is None:
        ctk = request.get_chat_template_kwargs() or {}
    if is_request_thinking_disabled(request, ctk):
        return disabled_value
    raw_effort = extract_raw_reasoning_effort(request, ctk)
    if raw_effort is not None:
        if strip_str and type(raw_effort) is str:
            raw_effort = raw_effort.strip()
        return normalizer(raw_effort)
    if enabled_value is not None:
        if (
            (request.thinking is not None and request.thinking.type == "enabled")
            or _ctk_thinking_type(ctk) == "enabled"
            or request.enable_thinking is True
            or ("enable_thinking" in ctk and ctk["enable_thinking"] is True)
            or ("thinking_mode" in ctk and ctk["thinking_mode"] == "enabled")
        ):
            return enabled_value
    if (
        request.extra_configs is not None
        and "thinking_mode" in request.extra_configs.model_fields_set
        and request.extra_configs.thinking_mode != ThinkingMode.UNSPECIFIED
    ):
        if request.extra_configs.thinking_mode == ThinkingMode.DISABLED:
            return disabled_value
        if enabled_value is not None:
            return enabled_value
    if default_disabled:
        return disabled_value
    return normalizer(None) if enabled_value is None else enabled_value


def validate_reasoning_effort_for_model(value: Any, model_type: str) -> None:
    if model_type in ("deepseek_v41", "deepseek_v41_dspark"):
        normalize_v41_reasoning_effort(value)
    elif model_type in ("inkling2", "inkling2_loop"):
        normalize_inkling2_reasoning_effort(value)
    elif model_type in (
        "hy_v4_flash",
        "hy_v4_flash_dfly",
        "hy_v4",
        "hy_v4_dfly",
        "hy_v4_vl",
    ):
        normalize_hy4_reasoning_effort(value)
    elif model_type in ("ernie5_5", "ernie5_5_moe"):
        normalize_ernie55_reasoning_effort(value)
    elif value is not None and type(value) is not str:
        raise ValueError("reasoning_effort must be a string for this model")
