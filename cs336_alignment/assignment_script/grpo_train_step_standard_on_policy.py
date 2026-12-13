from typing import Callable, Literal

import torch
from torch.optim import Optimizer
from transformers import PreTrainedTokenizerBase

from .aggregate_loss_across_microbatch_sequence import aggregate_loss_across_microbatch
from .compute_grpo_reward import compute_group_normalized_rewards
from .compute_policy_gradient_loss_on_policy import compute_policy_gradient_loss
from .get_response_logprob import get_response_log_probs
from .get_rollout_reward import compute_rollout_rewards
from .tokenize_prompt_and_output import tokenize_prompt_and_output


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Update the policy once from cleared gradients and reset them afterward."""
    if (
        baseline != "mean"
        or advantage_normalizer != "std"
        or importance_reweighting_method != "none"
        or loss_normalization != "sequence"
    ):
        raise NotImplementedError("Only standard on-policy GRPO is supported")

    batch_size = len(rollout_responses)
    if (
        batch_size == 0
        or len(repeated_prompts) != batch_size
        or len(repeated_ground_truths) != batch_size
    ):
        raise ValueError("Prompts, responses, and ground truths must have the same nonzero length")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths
    )
    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    response_mask = tokenized["response_mask"].bool()
    scored_responses = response_mask.any(dim=1)

    device = next(model.parameters()).device
    batch_loss = torch.zeros((), device=device, dtype=torch.float32)
    entropy_sum = torch.zeros_like(batch_loss)
    num_microbatches = min(gradient_accumulation_steps, batch_size)

    try:
        for indices in torch.arange(batch_size).tensor_split(num_microbatches):
            # Responses with no scored tokens contribute zero to the batch loss.
            indices = indices[scored_responses[indices]]
            if indices.numel() == 0:
                continue

            mask = response_mask[indices].to(device)
            scores = get_response_log_probs(
                model,
                tokenized["input_ids"][indices].to(device),
                tokenized["labels"][indices].to(device),
                return_token_entropy=True,
            )
            token_entropy = scores.pop("token_entropy").detach()
            entropy_sum += token_entropy.masked_select(mask).sum(dtype=torch.float32)

            per_token_loss, _ = compute_policy_gradient_loss(
                advantages[indices].to(device), scores["log_probs"]
            )
            microbatch_loss = aggregate_loss_across_microbatch(per_token_loss, mask)
            # Preserve the average over the full batch when microbatch sizes differ.
            scaled_loss = microbatch_loss * (indices.numel() / batch_size)
            scaled_loss.backward()
            batch_loss += scaled_loss.detach()

        if max_grad_norm is None:
            grad_norm = torch.nn.utils.get_total_norm(
                param.grad for param in model.parameters() if param.grad is not None
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)

    metadata = {
        **reward_metadata,
        **advantage_metadata,
        "loss": batch_loss,
        "grad_norm": grad_norm,
        "token_entropy": entropy_sum / max(response_mask.sum().item(), 1),
    }
    return batch_loss, metadata
