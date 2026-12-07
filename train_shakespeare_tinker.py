#!/usr/bin/env python3
"""Train a Shakespearean sonnet writer on Tinker (Stage 1: SFT on 154 Sonnets, Stage 2: Verifiable-Meter RL)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import tinker
from tinker import types

from shakespeare_reward import score_sonnet

EXTREME_ROOT = Path("/Volumes/Extreme/bard-atelier")
SONNETS_PATH = EXTREME_ROOT / "datasets" / "shakespeare_sonnets.json"
CKPT_OUT = EXTREME_ROOT / "shakespeare_checkpoint.json"

SYSTEM_PROMPT = (
    "You are William Shakespeare writing for the 1609 Quarto. Compose an original 14-line "
    "Shakespearean sonnet in strict 10-syllable iambic pentameter with exact ABAB CDCD EFEF GG rhymes. "
    "Translate any modern subject into concrete Early Modern imagery and metaphor—NEVER use modern "
    "tech words (no cyber, circuit, algorithm, artificial, digital, robot, machine, code). "
    "Use compressed syntax, enjambment, mid-line caesuras, and restraint. "
    "Output ONLY the 14 lines, with no title or commentary."
)

RL_THEMES = [
    "a painter who sees geometry inside a human face",
    "a flying machine sketched in ink by candlelight",
    "time stealing beauty yet art preserving it forever",
    "a storm over Venice turning marble into silver",
    "two rivals whose brushstrokes quarrel yet harmonize",
    "an apprentice learning patience before a blank canvas",
    "winter frost melting at the first breath of April",
    "a mirrored room where shadow argues with light",
    "a merchant ship lost beyond the edge of the map",
    "an astronomer measuring a fading star at dawn",
    "a wooden bridge spanning a divided city",
    "a silent workshop where dreams are carved in stone",
]


def make_prompt_tokens(tokenizer, user_prompt: str) -> list[int]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            out = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            out = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
        if hasattr(out, "input_ids"):
            return list(out.input_ids)
        if isinstance(out, dict) and "input_ids" in out:
            return list(out["input_ids"])
        return list(out)
    text = f"System: {SYSTEM_PROMPT}\nUser: {user_prompt}\nAssistant:\n"
    return list(tokenizer.encode(text))


def build_sft_datum(tokenizer, user_prompt: str, sonnet_text: str) -> types.Datum:
    prompt_ids = list(make_prompt_tokens(tokenizer, user_prompt))
    comp_ids = list(tokenizer.encode(sonnet_text.strip(), add_special_tokens=False))
    if tokenizer.eos_token_id is not None:
        comp_ids.append(tokenizer.eos_token_id)

    full = prompt_ids + comp_ids
    weights = [0.0] * len(prompt_ids) + [1.0] * len(comp_ids)
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy_or_list(full[1:])
            if hasattr(types.TensorData, "from_numpy_or_list")
            else full[1:],
            "weights": weights[1:],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--sft-steps", type=int, default=20)
    parser.add_argument("--sft-batch", type=int, default=8)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--rl-steps", type=int, default=12)
    parser.add_argument("--rl-group", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    sonnets = json.loads(SONNETS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(sonnets)} Shakespeare sonnets.")

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=args.base_model, rank=args.rank, seed=args.seed).result()
    tokenizer = tc.get_tokenizer()
    print(f"Created Tinker LoRA training client on {args.base_model} (rank={args.rank})")

    # --- STAGE 1: SFT on the 154 Sonnets ---
    print(f"\n=== Stage 1: SFT ({args.sft_steps} steps, batch={args.sft_batch}) ===")
    for step in range(1, args.sft_steps + 1):
        batch_items = random.sample(sonnets, min(args.sft_batch, len(sonnets)))
        batch: list[types.Datum] = []
        for s in batch_items:
            first_line = s["lines"][0]
            user_prompt = f"Compose a Shakespearean sonnet beginning with the spirit of: \"{first_line}\""
            batch.append(build_sft_datum(tokenizer, user_prompt, s["text"]))

        fb = tc.forward_backward(batch, "cross_entropy").result()
        tc.optim_step(types.AdamParams(learning_rate=args.sft_lr)).result()
        loss_val = fb.metrics.get("loss:sum", fb.metrics.get("loss:mean", 0.0))
        if step == 1 or step % 5 == 0 or step == args.sft_steps:
            print(f"  [SFT {step:02d}/{args.sft_steps}] metrics={dict(fb.metrics)} (loss={loss_val:.4f})")

    # --- STAGE 2: Verifiable-Meter RL (GRPO) ---
    print(f"\n=== Stage 2: Verifiable Sonnet RL ({args.rl_steps} steps, G={args.rl_group}) ===")
    for step in range(1, args.rl_steps + 1):
        sampler = tc.save_weights_and_get_sampling_client(name=f"shakespeare-rl-step-{step}").result()
        themes = random.sample(RL_THEMES, min(2, len(RL_THEMES)))
        rl_data: list[types.Datum] = []
        step_rewards: list[float] = []

        for theme in themes:
            prompt_str = f"Compose a Shakespearean sonnet about {theme}."
            prompt_ids = list(make_prompt_tokens(tokenizer, prompt_str))
            model_in = types.ModelInput.from_ints(prompt_ids)
            sample_resp = sampler.sample(
                prompt=model_in,
                num_samples=args.rl_group,
                sampling_params=types.SamplingParams(max_tokens=220, temperature=0.85, top_p=0.95),
            ).result()

            scores = []
            decoded = []
            for seq in sample_resp.sequences:
                txt = tokenizer.decode(seq.tokens, skip_special_tokens=True)
                sc_obj = score_sonnet(txt, topic=theme)
                scores.append(sc_obj.total)
                decoded.append((seq, sc_obj, txt))

            mean_r = sum(scores) / max(len(scores), 1)
            step_rewards.extend(scores)

            for seq, sc_obj, _ in decoded:
                adv = sc_obj.total - mean_r
                if abs(adv) < 1e-6 or not seq.logprobs:
                    continue
                comp_ids = list(seq.tokens)
                comp_lps = list(seq.logprobs)
                full = prompt_ids + comp_ids
                lps_full = [0.0] * len(prompt_ids) + comp_lps
                adv_full = [0.0] * len(prompt_ids) + [adv] * len(comp_ids)
                rl_data.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(full[:-1]),
                        loss_fn_inputs={
                            "target_tokens": full[1:],
                            "logprobs": lps_full[1:],
                            "advantages": adv_full[1:],
                        },
                    )
                )

        if rl_data:
            tc.forward_backward(rl_data, "importance_sampling").result()
            tc.optim_step(types.AdamParams(learning_rate=args.rl_lr)).result()

        avg_r = sum(step_rewards) / max(len(step_rewards), 1)
        max_r = max(step_rewards) if step_rewards else 0.0
        print(f"  [RL  {step:02d}/{args.rl_steps}] avg_reward={avg_r:.3f} max_reward={max_r:.3f} (datums={len(rl_data)})")

    # Save final sampler checkpoint
    saved = tc.save_weights_for_sampler(name="shakespeare-bard-v1").result()
    meta = {
        "base_model": args.base_model,
        "sampler_path": saved.path,
        "rank": args.rank,
        "sft_steps": args.sft_steps,
        "rl_steps": args.rl_steps,
    }
    CKPT_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved final Shakespeare checkpoint -> {CKPT_OUT}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
