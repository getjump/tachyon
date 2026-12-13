"""Render Qwen3.5 chat-template fixtures with the reference Jinja template.

    .venv/bin/python rust/tachyon-model/src/qwen3_5/golden/template_cases.py \
        <Qwen3.5 checkpoint dir> rust/tachyon-model/src/qwen3_5/golden/template_cases.json

Any Qwen3.5 checkpoint works: the 0.8B base and mlx-community's 4-bit chat
models ship the same chat template (a `chat_template.jinja` file or the
`chat_template` key of `tokenizer_config.json`). The cases stay text-only, the
part of the template the Rust renderer implements. Tool schemas and call
arguments are written with alphabetically sorted keys: the Rust renderer sorts
them, the reference keeps the order it is given.
"""
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city (\u00b0C).",
        "parameters": {
            "properties": {
                "city": {"description": "City name", "type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
            "type": "object",
        },
    },
}
CLOCK = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Local time.",
        "parameters": {"properties": {}, "type": "object"},
    },
}


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


ASK = {"role": "user", "content": "Weather in Oslo and Rome?"}
CALLS = {
    "role": "assistant",
    "content": "",
    "tool_calls": [call("get_weather", city="Oslo", days=3), call("get_time")],
}
RESULTS = [
    {"role": "tool", "content": "-3 and snow"},
    {"role": "tool", "content": "14:05"},
]
cases = [
    ("user_only", [{"role": "user", "content": "Hi there"}], {}),
    (
        "system_thinking_off",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        {"enable_thinking": False},
    ),
    ("thinking_on", [{"role": "user", "content": "Prove it."}], {"enable_thinking": True}),
    (
        "effort_is_ignored",
        [{"role": "user", "content": "Prove it."}],
        {"reasoning_effort": "high"},
    ),
    (
        "earlier_reasoning_is_dropped",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
            {"role": "user", "content": "C"},
        ],
        {"enable_thinking": True},
    ),
    (
        "reasoning_after_the_query_is_kept",
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
        ],
        {},
    ),
    (
        "reasoning_inside_the_content",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "<think>\nfirst\n</think>\n\nB"},
        ],
        {},
    ),
]
# Tool cases: each is (name, messages, kwargs, tools).
tool_cases = [
    ("tools_user_only", [ASK], {}, [WEATHER, CLOCK]),
    (
        "tools_with_system_thinking_on",
        [{"role": "system", "content": "Be brief."}, ASK],
        {"enable_thinking": True},
        [WEATHER],
    ),
    (
        "tool_call_without_content",
        [ASK, CALLS],
        {"enable_thinking": False},
        [WEATHER, CLOCK],
    ),
    (
        "tool_call_with_content_and_reasoning",
        [
            ASK,
            {
                "role": "assistant",
                "content": "Checking.",
                "reasoning_content": "Two lookups.",
                "tool_calls": [call("get_weather", city="Oslo")],
            },
        ],
        {"enable_thinking": True},
        [WEATHER],
    ),
    (
        "tool_results_share_a_user_turn",
        [ASK, CALLS] + RESULTS,
        {"enable_thinking": False},
        [WEATHER, CLOCK],
    ),
    (
        "tool_results_then_thinking_on",
        [ASK, CALLS] + RESULTS,
        {"enable_thinking": True},
        [WEATHER, CLOCK],
    ),
    (
        "final_answer_after_tools",
        [ASK, CALLS] + RESULTS
        + [
            {
                "role": "assistant",
                "content": "Oslo is -3, the time is 14:05.",
                "reasoning_content": "Combine.",
            },
            {"role": "user", "content": "And tomorrow?"},
        ],
        {"enable_thinking": True},
        [WEATHER, CLOCK],
    ),
    (
        "result_separated_by_an_assistant_turn",
        [
            ASK,
            {"role": "assistant", "content": "", "tool_calls": [call("get_time")]},
            {"role": "tool", "content": "14:05"},
            {"role": "assistant", "content": "", "tool_calls": [call("get_time")]},
            {"role": "tool", "content": "14:06"},
        ],
        {},
        [CLOCK],
    ),
    (
        "argument_types",
        [
            {"role": "user", "content": "Go."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call(
                        "f",
                        a=True,
                        b=None,
                        c=1.5,
                        d=[1, "x"],
                        e={"k": "v", "n": 2},
                        f="line 1\nline 2",
                        g=False,
                        h=7,
                    )
                ],
            },
        ],
        {},
        [],
    ),
]
out = []
for name, messages, kwargs, *rest in [(*c, []) if len(c) == 3 else c for c in cases + tool_cases]:
    tools = rest[0]
    text = tok.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    out.append({"name": name, "messages": messages, "tools": tools, "kwargs": kwargs, "text": text})
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(len(out), "cases")
