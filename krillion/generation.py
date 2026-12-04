"""Shared MLX generation for evaluation and rejection sampling."""

from krillion.prompts import list_messages, messages


def prompt_ids(tokenizer, prompt, style, max_guesses=5):
    chat = list_messages(prompt, max_guesses) if style == "list" else messages(prompt, style)
    return tokenizer.apply_chat_template(chat, add_generation_prompt=True)


def generate(
    model, tokenizer, prompts, style, n, temp, max_tokens, *,
    max_guesses=5, logprobs=False, completion_batch_size=256,
):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    ids = [prompt_ids(tokenizer, prompt, style, max_guesses) for prompt in prompts]
    out = batch_generate(
        model, tokenizer, [tokens for tokens in ids for _ in range(n)], max_tokens=max_tokens,
        sampler=make_sampler(temp=temp, top_p=0.95) if temp > 0 else None,
        completion_batch_size=completion_batch_size,
        prefill_batch_size=min(64, completion_batch_size), return_logprobs=logprobs,
    )
    scores = [None] * len(out.texts)
    if logprobs:
        scores = [sum(row) / len(row) if row else None for row in out.logprobs]
    samples = list(zip(out.texts, scores))
    return [samples[i:i + n] for i in range(0, len(samples), n)]
