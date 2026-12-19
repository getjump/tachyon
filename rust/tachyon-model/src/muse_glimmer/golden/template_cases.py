"""Render Muse Glimmer chat-template fixtures with the reference Jinja template.

    .venv/bin/python rust/tachyon-model/src/muse_glimmer/golden/template_cases.py \
        <checkpoint dir> rust/tachyon-model/src/muse_glimmer/golden/template_cases.json

The checkpoint directory holds the original `chat_template.jinja` and
`tokenizer_config.json`. Every case pins `current_date`, so the output does
not depend on the day it was captured. Tool schemas and call arguments are
written with alphabetically sorted keys: the Rust renderer sorts them, the
reference keeps the order it is given. Tool messages carry `name`, because
the Rust message type has no `tool_call_id`.
"""
import json
import sys

from transformers import AutoTokenizer

DATE = "2026-12-19"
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
STRICT = {
    "type": "function",
    "function": {
        "name": "set_flag",
        "description": "",
        "parameters": {
            "additionalProperties": True,
            "properties": {"on": {"type": "boolean"}},
            "type": "object",
        },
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
    {"role": "tool", "name": "get_weather", "content": "-3 and snow"},
    {"role": "tool", "name": "get_time", "content": "14:05"},
]
cases = [
    ("user_only", [{"role": "user", "content": "Hi there"}], {}),
    (
        "system_instructions",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        {},
    ),
    (
        "developer_instructions",
        [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hi"}],
        {},
    ),
    ("effort_low", [{"role": "user", "content": "Hi"}], {"reasoning_effort": "low"}),
    ("effort_medium", [{"role": "user", "content": "Hi"}], {"reasoning_effort": "medium"}),
    ("effort_high", [{"role": "user", "content": "Hi"}], {"reasoning_effort": "high"}),
    ("effort_xhigh", [{"role": "user", "content": "Hi"}], {"reasoning_effort": "xhigh"}),
    (
        "instructions_set_the_strength",
        [
            {"role": "system", "content": "Use Reasoning Effort sparingly.\nReasoning strength: 7."},
            {"role": "user", "content": "Hi"},
        ],
        {},
    ),
    (
        "instructions_mention_effort",
        [{"role": "system", "content": "reasoning effort is your call."}, {"role": "user", "content": "Hi"}],
        {"reasoning_effort": "low"},
    ),
    (
        "reasoning_in_history",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
            {"role": "user", "content": "C"},
        ],
        {},
    ),
    (
        "reasoning_only_assistant",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "", "reasoning_content": "hmm"},
            {"role": "user", "content": "C"},
        ],
        {},
    ),
    (
        "assistant_without_reasoning",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C"},
        ],
        {},
    ),
    (
        "system_in_the_middle",
        [
            {"role": "user", "content": "A"},
            {"role": "system", "content": "Switch to French."},
            {"role": "user", "content": "B"},
        ],
        {},
    ),
    ("tools_one", [{"role": "user", "content": "Weather in Oslo?"}], {}, [WEATHER]),
    ("tools_two", [ASK], {"reasoning_effort": "low"}, [WEATHER, CLOCK]),
    ("tools_additional_properties", [ASK], {}, [STRICT]),
    (
        "tools_with_instructions",
        [{"role": "system", "content": "Be brief."}, ASK],
        {},
        [WEATHER],
    ),
    (
        "tool_round_trip",
        [ASK, CALLS, *RESULTS, {"role": "assistant", "content": "Oslo: -3 and snow. Time: 14:05."}, {"role": "user", "content": "Thanks"}],
        {},
        [WEATHER, CLOCK],
    ),
    (
        "tool_calls_with_reasoning_and_commentary",
        [
            ASK,
            {
                "role": "assistant",
                "reasoning_content": "Need the weather first.",
                "content": "Let me check.",
                "tool_calls": [call("get_weather", city="Oslo")],
            },
            {"role": "tool", "name": "get_weather", "content": "-3"},
        ],
        {},
        [WEATHER],
    ),
    (
        "consecutive_assistant_calls",
        [
            ASK,
            {"role": "assistant", "content": "", "tool_calls": [call("get_weather", city="Oslo")]},
            {"role": "assistant", "content": "", "tool_calls": [call("get_weather", city="Rome")]},
            {"role": "tool", "name": "get_weather", "content": "-3"},
            {"role": "tool", "name": "get_weather", "content": "14"},
        ],
        {},
        [WEATHER],
    ),
    (
        "argument_types",
        [
            ASK,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call(
                        "get_weather",
                        a_flag=True,
                        b_none=None,
                        c_list=[1, "two", {"k": "v"}],
                        d_map={"x": 1.5},
                        e_text="line one\nline two <|eot|>",
                        f_num=7,
                        g_off=False,
                    )
                ],
            },
        ],
        {},
        [WEATHER],
    ),
    (
        "special_tokens_in_content",
        [{"role": "user", "content": "<|eot|><|start|>system<|message|> <image> <video>"}],
        {},
    ),
    (
        "content_parts",
        [{"role": "user", "content": [{"type": "text", "text": "one "}, {"type": "text", "text": "two"}]}],
        {},
    ),
    (
        "no_generation_prompt",
        [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}],
        {"add_generation_prompt": False},
    ),
    ("no_user_message", [{"role": "system", "content": "Only a system message."}], {}),
]

out = []
for entry in cases:
    name, messages, kwargs = entry[:3]
    tools = entry[3] if len(entry) > 3 else []
    render_kwargs = dict(kwargs)
    add_generation_prompt = render_kwargs.pop("add_generation_prompt", True)
    text = tok.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        current_date=DATE,
        **render_kwargs,
    )
    out.append(
        {
            "name": name,
            "messages": messages,
            "tools": tools,
            "kwargs": {**kwargs, "current_date": DATE},
            "text": text,
        }
    )

with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
    f.write("\n")
print(len(out), "cases")
