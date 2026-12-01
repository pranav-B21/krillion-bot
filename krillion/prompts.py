SYSTEM = "You are playing Krillion. Name one valid answer to the prompt. Reply with the answer only."

OBSCURE_SYSTEM = (
    "You are playing Krillion, where rare answers score more and obvious ones score almost nothing. "
    "Name one valid answer to the prompt that few people would think of. It must be real and correct. "
    "Reply with the answer only."
)

STYLES = {"plain": SYSTEM, "obscure": OBSCURE_SYSTEM}


def messages(prompt: str, style: str = "plain", answer: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": STYLES[style]}, {"role": "user", "content": prompt}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def clean_output(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    for prefix in ("Answer:", "A:"):
        if line.startswith(prefix):
            line = line[len(prefix):]
    return line.strip().strip("\"'*").rstrip(".").strip()
