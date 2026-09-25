"""Answer scoring for eval.

MCQ: deterministic log-prob scoring of each answer-letter continuation, then a softmax
     over options -> class probabilities (used for accuracy, ECE, multi-class Brier).
Generative (GSM8K): greedy decoding; confidence = length-normalized sequence probability
     of the generated answer (used for accuracy, ECE, binary Brier).

Both scorers come in single-example and batched flavors. The batched versions process
several dataset rows in one forward pass to better utilize the GPU; their numerics are
kept as close as possible to the single-example path (MCQ is bit-identical; GSM8K can
differ on rare borderline tokens due to padding-induced float reductions).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


class _StopAfterMarker(StoppingCriteria):
    """Stop generation ~lookahead tokens after the first '####' appears per row.

    Greedy GSM8K decoding reliably reaches a real "#### <answer>" conclusion early,
    then degenerates into repeating/escalating loops for the rest of the token
    budget (confirmed empirically: 19/20 sampled generations ran to
    gsm8k_max_new_tokens without emitting EOS -- see
    scripts/inspect_gsm8k_generations.py). That wastes compute and, worse, pollutes
    both the extracted answer (see extract_final_number) and the length-normalized
    confidence (averaged over mostly-degenerate tokens). This bounds the runaway
    instead of relying on EOS. Only tracks whole-batch completion (fine here since
    the GSM8K eval path is always called with batch_size=1).
    """

    def __init__(self, tokenizer, prompt_len: int, lookahead: int = 24):
        self.tok = tokenizer
        self.prompt_len = prompt_len
        self.lookahead = lookahead
        self.marker_step: Optional[List[Optional[int]]] = None

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        n, step = input_ids.shape[0], input_ids.shape[1]
        if self.marker_step is None:
            self.marker_step = [None] * n
        for i in range(n):
            if self.marker_step[i] is None:
                text = self.tok.decode(input_ids[i, self.prompt_len :], skip_special_tokens=True)
                if "####" in text:
                    self.marker_step[i] = step
        return all(m is not None and step - m >= self.lookahead for m in self.marker_step)


@torch.no_grad()
def score_mcq(model, tokenizer, prompt: str, num_options: int, device) -> np.ndarray:
    """Return class-probability vector over the options (length num_options)."""
    return score_mcq_batch(model, tokenizer, [prompt], [num_options], device)[0]


@torch.no_grad()
def score_mcq_batch(
    model, tokenizer, prompts: List[str], nums_options: List[int], device
) -> List[np.ndarray]:
    """Batched MCQ scoring.

    Builds one row per (example, option), runs them all through a single padded forward
    pass, then reduces each example's option log-probs into a class-probability vector.
    Padding is right-aligned and never overlaps an option span, so per-example results are
    identical to calling score_mcq() one example at a time.
    """
    all_seqs: List[List[int]] = []
    all_spans: List[Tuple[int, int]] = []
    groups: List[Tuple[int, int]] = []  # (start_row, num_options) per example
    for prompt, num_options in zip(prompts, nums_options):
        letters = _LETTERS[:num_options]
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        group_start = len(all_seqs)
        for letter in letters:
            cont = tokenizer(" " + letter, add_special_tokens=False)["input_ids"]
            if not cont:
                cont = tokenizer(letter, add_special_tokens=False)["input_ids"]
            all_seqs.append(list(prompt_ids) + list(cont))
            all_spans.append((len(prompt_ids), len(prompt_ids) + len(cont)))
        groups.append((group_start, num_options))

    max_len = max(len(s) for s in all_seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(all_seqs), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(all_seqs), max_len), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, : len(s)] = 1
    input_ids = input_ids.to(device)
    attn = attn.to(device)

    logits = model(input_ids=input_ids, attention_mask=attn).logits

    # Reduce each row's option log-prob WITHOUT materializing a full-vocab
    # log-softmax over every position. The naive `logits.float()` +
    # `log_softmax(logits)` allocates two [rows, seq_len, vocab] tensors, which
    # for a large-vocab model on long prompts is tens of GB and OOMs. Instead we
    # only upcast + softmax the 1-2 positions per row that predict the option
    # tokens; results are bit-identical to the full-tensor path.
    row_lp = np.zeros(len(all_seqs), dtype=np.float64)
    for i, (start, end) in enumerate(all_spans):
        # positions start-1 .. end-2 predict the option tokens at start .. end-1
        pos = torch.arange(start - 1, end - 1, device=device)
        sel = logits[i, pos, :].float()  # [span, vocab] -- small slice only
        lsm = torch.log_softmax(sel, dim=-1)
        toks = input_ids[i, start:end]
        row_lp[i] = lsm.gather(-1, toks.unsqueeze(-1)).squeeze(-1).sum().item()

    del logits

    results: List[np.ndarray] = []
    for group_start, num_options in groups:
        option_lp = row_lp[group_start : group_start + num_options].copy()
        option_lp -= option_lp.max()
        probs = np.exp(option_lp)
        probs /= probs.sum()
        results.append(probs)
    return results


@torch.no_grad()
def generate_gsm8k(
    model, tokenizer, prompt: str, max_new_tokens: int, device
) -> Tuple[str, float]:
    """Greedy-decode an answer; return (generated_text, confidence)."""
    text, conf = generate_gsm8k_batch(model, tokenizer, [prompt], max_new_tokens, device)
    return text[0], conf[0]


@torch.no_grad()
def generate_gsm8k_batch(
    model, tokenizer, prompts: List[str], max_new_tokens: int, device
) -> Tuple[List[str], List[float]]:
    """Batched greedy GSM8K decoding -> (texts, confidences).

    Uses left-padding so every prompt's last real token sits at the same index, which is
    required for correct batched generation. Confidence per row is the length-normalized
    sequence probability of that row's generated tokens, computed via a single re-score
    forward pass; tokens generated after a row's EOS are excluded from the average.
    """
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    finally:
        tokenizer.padding_side = prev_side

    attn = enc["attention_mask"]
    prompt_len = enc["input_ids"].shape[1]  # left-padded => identical for all rows

    stopping = StoppingCriteriaList([_StopAfterMarker(tokenizer, prompt_len)])
    gen_out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=stopping,
    )
    gen_ids = gen_out[:, prompt_len:]  # [B, gen_len]
    gen_len = gen_ids.shape[1]
    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

    if gen_len == 0:
        return texts, [0.0] * len(prompts)

    # Per-row mask of "real" generated tokens: keep everything up to and including the
    # first EOS, drop the trailing padding the batch had to generate for finished rows.
    eos_id = tokenizer.eos_token_id
    is_eos = (gen_ids == eos_id).long()
    eos_before = torch.cumsum(is_eos, dim=1) - is_eos  # count of EOS strictly before pos
    gen_mask = (eos_before == 0).to(torch.float32)  # [B, gen_len]

    # Re-score the full sequence in one forward pass.
    full_attn = torch.cat([attn, gen_mask.long()], dim=1)
    logits = model(input_ids=gen_out, attention_mask=full_attn).logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)

    # Positions prompt_len-1 .. prompt_len+gen_len-2 predict the generated tokens.
    pred_pos = torch.arange(prompt_len - 1, prompt_len - 1 + gen_len, device=device)
    sel = log_probs[:, pred_pos, :]  # [B, gen_len, vocab]
    token_lps = sel.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)  # [B, gen_len]

    denom = gen_mask.sum(dim=1)
    mean_lp = (token_lps * gen_mask).sum(dim=1) / denom.clamp(min=1.0)
    conf = torch.where(denom > 0, torch.exp(mean_lp), torch.zeros_like(mean_lp))
    return texts, [float(c) for c in conf.cpu().numpy()]
