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

    # Run the decoder body once and apply the LM head only at the positions that predict
    # option tokens. The full [rows, seq_len, vocab] logits (which DeepSeek's modeling code
    # also upcasts to fp32) reach several GB on RACE and are never needed.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base.config, "pretraining_tp", 1) != 1:
        raise ValueError("pretraining_tp > 1 is not supported")
    hidden = base.model(input_ids=input_ids, attention_mask=attn, use_cache=False)[0]
    rows, pos, toks = [], [], []
    for i, (start, end) in enumerate(all_spans):
        # positions start-1 .. end-2 predict the option tokens at start .. end-1
        for t in range(start, end):
            rows.append(i)
            pos.append(t - 1)
            toks.append(t)
    rows_t = torch.tensor(rows, device=device)
    lsm = torch.log_softmax(base.lm_head(hidden[rows_t, torch.tensor(pos, device=device)]).float(), dim=-1)
    tok_lp = lsm.gather(-1, input_ids[rows_t, torch.tensor(toks, device=device)].unsqueeze(-1)).squeeze(-1)
    row_lp_t = torch.zeros(len(all_seqs), dtype=torch.float64, device=device)
    row_lp_t.index_add_(0, rows_t, tok_lp.double())
    row_lp = row_lp_t.cpu().numpy()
    del hidden, lsm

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

    # Re-score in chunks of rows: a full [B, L, V] float32 logit tensor is ~7 GB at B=32
    # for a 152k vocabulary. Only the generated positions are upcast and normalised.
    full_attn = torch.cat([attn, gen_mask.long()], dim=1)
    pred_pos = torch.arange(prompt_len - 1, prompt_len - 1 + gen_len, device=device)
    chunks = []
    for r0 in range(0, gen_out.shape[0], 4):
        lg = model(input_ids=gen_out[r0:r0 + 4], attention_mask=full_attn[r0:r0 + 4]).logits
        sel = lg[:, pred_pos, :].float()
        del lg
        lsm = torch.log_softmax(sel, dim=-1)
        chunks.append(lsm.gather(-1, gen_ids[r0:r0 + 4].unsqueeze(-1)).squeeze(-1))
        del sel, lsm
    token_lps = torch.cat(chunks, 0)  # [B, gen_len]

    denom = gen_mask.sum(dim=1)
    mean_lp = (token_lps * gen_mask).sum(dim=1) / denom.clamp(min=1.0)
    conf = torch.where(denom > 0, torch.exp(mean_lp), torch.zeros_like(mean_lp))
    return texts, [float(c) for c in conf.cpu().numpy()]
