"""Render ZAYA chat-template fixtures with the reference Jinja template."""
import json, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
        "days": {"type": "integer", "enum": [1, 3, 7]}}, "required": ["city"]}}}
cases = [
  ("user_only_hybrid", [{"role": "user", "content": "Hi there"}], None, {}),
  ("system_off", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}], None, {"enable_thinking": False}),
  ("thinking_on", [{"role": "user", "content": "Prove it."}], None, {"enable_thinking": True}),
  ("multi_turn_reasoning", [
      {"role": "user", "content": "A"},
      {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
      {"role": "user", "content": "C"}], None, {}),
  ("tools_call_response", [
      {"role": "system", "content": "You are helpful."},
      {"role": "user", "content": "Weather in Paris for 3 days?"},
      {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}]},
      {"role": "tool", "content": "{\"temp\": 21}"},
      {"role": "tool", "content": "{\"rain\": false}"}], [weather], {"enable_thinking": False}),
]
out = []
for name, msgs, tools, kw in cases:
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **kw)
    out.append({"name": name, "messages": msgs, "tools": tools or [], "kwargs": kw, "text": text})
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(len(out), "cases")
