import re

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


def list_messages(prompt: str, max_guesses: int = 5) -> list[dict]:
    system = (
        "You are playing Krillion, where rare answers score more. "
        f"Name up to {max_guesses} distinct, real, correct answers that few people would think of. "
        "Put each answer on its own line inside <answer> and </answer> tags."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def parse_final_list(text: str) -> list[str]:
    text = re.sub(r"<think\b[^>]*>.*?(?:</think\s*>|\Z)", "", text, flags=re.I | re.S)
    # If the model omitted the opening <think> tag, drop everything before a stray </think>.
    if re.search(r"</think\s*>", text, flags=re.I):
        text = re.split(r"</think\s*>", text, flags=re.I)[-1]
    answers = re.findall(r"<answer\s*>(.*?)(?:</answer\s*>|\Z)", text, flags=re.I | re.S)
    if answers:
        # Some models wrap each guess in its own <answer> block; keep them all.
        text = "\n".join(answers)
    guesses = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("~~~", "```")):
            continue
        line = re.sub(r"^(?:[-*•+]\s+|\d+[.)]\s+)", "", line)
        guess = clean_output(line)
        if guess:
            guesses.append(guess)
    return guesses


STYLES["list"] = list_messages("")[0]["content"]
