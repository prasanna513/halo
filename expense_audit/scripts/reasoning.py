"""Prompt additions for Muse Glimmer: reasoning strength and a token-budget notice.

The Muse Glimmer renderer appends "Reasoning strength: high." to the system prompt unless the
prompt already names a strength, so naming one here overrides the default.
"""


def with_reasoning(messages, strength: str = "", budget: int = 0):
    lines = []
    if budget:
        lines.append(f"You have a budget of {budget} tokens for your whole reply, reasoning included. "
                     "A reply cut off at the budget scores zero, so reason concisely and always finish "
                     "with the JSON.")
    if strength:
        lines.append(f"Reasoning strength: {strength}.")
    if not lines:
        return messages
    out = [dict(m) for m in messages]
    extra = "\n\n" + "\n\n".join(lines)
    if out and out[0]["role"] == "system":
        out[0]["content"] = out[0]["content"] + extra
    else:
        out.insert(0, {"role": "system", "content": extra.strip()})
    return out
