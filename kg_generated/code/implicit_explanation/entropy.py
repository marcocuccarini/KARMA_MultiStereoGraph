"""Entropy utilities for model-generation probability distributions."""
from __future__ import annotations
import math
from typing import Any


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0)


def token_entropy_from_scores(scores: list[object], top_k: int | None = 50) -> dict[str, float]:
    """Calculate normalized entropy for each generated token.

    ``transformers.generate(..., output_scores=True)`` returns one logits tensor
    per generated step.

    By default (``top_k=50``), entropy at each step is computed over only the
    top-k candidate tokens, renormalized to sum to 1, and normalized by
    ``log(k)`` -- NOT the full vocabulary. This matters a lot in practice:
    normalizing by ``log(vocab_size)`` (the old, and still-available,
    behavior -- pass ``top_k=None``) uses an enormous denominator for modern
    tokenizers (e.g. ~log(256000) =~ 12.4 nats for Gemma 4's vocab). Almost
    all of that vocabulary is essentially impossible at any given step
    (foreign scripts, byte-fallback tokens, etc.) and contributes ~0 to the
    entropy numerator regardless of how genuinely ambiguous the model is
    among the handful of tokens that actually matter -- so even a real,
    meaningful ambiguity (e.g. a 60/25/15% split across three plausible
    words) produces a normalized entropy so small relative to that huge
    denominator that confidence ends up pinned near 1.0 for nearly every
    example, with almost no variance left to distinguish "the model is
    sure" from "the model is torn." This was observed directly: switching
    the generator model changed almost nothing about *why* the confidence
    was uniformly high, because the flaw is in the normalization, not the
    model. Restricting to the top-k plausible candidates and normalizing by
    ``log(k)`` measures what actually varies -- the spread of belief among
    tokens that could plausibly come next -- and is far less sensitive to
    vocabulary size or a particular model's baseline confidence style.
    If ``top_k`` is ``None`` or is not smaller than the step's vocabulary,
    the full vocabulary is used for that step (this is also the automatic
    fallback for tiny synthetic vocabularies in tests).

    The per-token normalized entropies are then combined with an
    entropy-weighted mean (weight = the token's own entropy), not a plain
    arithmetic mean: ``sum(e_i**2) / sum(e_i)``. A short JSON-only response
    is mostly deterministic scaffolding (``{``, ``"explanation"``, ``:``,
    punctuation) whose normalized entropy is near zero; a plain average lets
    those tokens dilute the signal and pushes confidence artificially high
    regardless of how uncertain the model actually is about the handful of
    semantically meaningful tokens. Weighting by entropy makes near-zero
    tokens self-exclude (they contribute almost nothing to either the
    numerator or the denominator), so genuinely uncertain tokens dominate
    the result instead of being masked by confident boilerplate.
    Confidence is one minus this weighted mean.
    """
    if not scores:
        raise ValueError("No generation scores were returned by the model.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to calculate generation entropy.") from exc
    values: list[float] = []
    with torch.no_grad():
        for step_index, score in enumerate(scores):
            logits = torch.as_tensor(score).float()
            # Different generate() wrappers (a plain causal LM vs. a
            # multimodal image-text-to-text model such as Gemma 4) can
            # return a score tensor shaped (batch, vocab), or occasionally
            # with an extra singleton dimension. Squeeze down to the
            # batch-0 vocab vector instead of assuming score[0] is already
            # a flat 1-D vector -- silently misreading the shape here is
            # how a wrong "vocab_size" or a near-uniform slice sneaks in
            # and produces a confidence stuck at 0 or 1.
            if logits.dim() > 1:
                logits = logits[0]
                while logits.dim() > 1:
                    if logits.shape[0] != 1:
                        raise ValueError(
                            f"Unexpected generation-score shape at step {step_index}: "
                            f"{tuple(torch.as_tensor(score).shape)}. Expected a "
                            "(batch, vocab) tensor with batch size 1."
                        )
                    logits = logits.squeeze(0)
            vocab_size = int(logits.numel())
            if vocab_size < 2:
                raise ValueError("Generation scores must contain at least two vocabulary entries.")
            if top_k is not None and top_k < vocab_size:
                logits_for_entropy, _ = torch.topk(logits, top_k)
                denom = math.log(top_k)
            else:
                logits_for_entropy = logits
                denom = math.log(vocab_size)
            log_probs = torch.log_softmax(logits_for_entropy, dim=-1)
            probs = log_probs.exp()
            # Some models -- notably multimodal checkpoints like Gemma 4,
            # which suppress image/audio-only vocabulary entries during
            # text-only generation -- return -inf logits for banned tokens.
            # Naively computing (probs * log_probs).sum() then hits
            # 0 * -inf = NaN for those tokens, which silently poisons the
            # entropy of the WHOLE generation (every downstream value
            # becomes NaN, and depending on how a caller displays/rounds
            # NaN this can look like a value stuck at 0 or at 1). xlogy is
            # the standard correct definition of x*log(y): it treats
            # 0 * log(0) as exactly 0 instead of NaN.
            entropy = float(-torch.special.xlogy(probs, probs).sum().item())
            if not math.isfinite(entropy):
                raise ValueError(
                    f"Non-finite entropy at generation step {step_index}; the model's "
                    "logits contain NaN/Inf that isn't just suppressed-token masking. "
                    "Check the model/checkpoint for corrupted weights or a bad dtype cast."
                )
            values.append(entropy / denom)
    total_weight = sum(values)
    mean = (sum(v * v for v in values) / total_weight) if total_weight > 0 else 0.0
    confidence = 1.0 - mean
    if not math.isfinite(mean) or not math.isfinite(confidence):
        raise ValueError("Computed entropy/confidence is not finite; check the model's generation scores.")
    return {"mean_normalized_entropy": mean, "confidence": confidence, "token_count": float(len(values))}


def token_entropy_from_logprobs(top_logprobs: list[dict[str, Any]]) -> dict[str, float]:
    """Top-k-logprobs entropy estimate, used by the Ollama backend.

    Ollama's native chat/generate API (``logprobs=True, top_logprobs=N``,
    N up to 20) returns only the top-N candidate tokens per step, not full
    vocabulary logits like ``transformers.generate(..., output_scores=True)``
    does. Each step's returned candidates plus one bucket for the remaining
    probability mass are treated as the token's effective support, and
    entropy is normalized by ``log(len(support))`` -- the same top-k
    normalization idea as ``token_entropy_from_scores``'s default
    ``top_k=50``, just capped at Ollama's 20-candidate limit and with the
    leftover mass folded in as one extra bucket rather than discarded.

    Aggregation matches :func:`token_entropy_from_scores`: an
    entropy-weighted mean (weight = the token's own entropy), not a plain
    arithmetic mean, so confident boilerplate tokens self-exclude instead of
    diluting genuinely uncertain ones.
    """
    values: list[float] = []
    for token in top_logprobs or []:
        candidates = token.get("top_logprobs") or []
        raw = [math.exp(float(x["logprob"])) for x in candidates if "logprob" in x]
        if not raw:
            continue
        mass = min(1.0, sum(raw))
        probs = raw + ([max(0.0, 1.0 - mass)] if mass < 1.0 - 1e-12 else [])
        total = sum(probs)
        probs = [p / total for p in probs]
        h = _entropy(probs)
        max_h = math.log(len(probs)) if len(probs) > 1 else 1.0
        normalized = h / max_h if max_h else 0.0
        values.append(normalized)
    if not values:
        raise ValueError("No token log-probabilities were returned.")
    total_weight = sum(values)
    mean = (sum(v * v for v in values) / total_weight) if total_weight > 0 else 0.0
    confidence = 1.0 - mean
    if not math.isfinite(mean) or not math.isfinite(confidence):
        raise ValueError("Computed entropy/confidence is not finite; check the model's returned logprobs.")
    return {"mean_normalized_entropy": mean, "confidence": confidence, "token_count": float(len(values))}