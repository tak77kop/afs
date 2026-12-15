#!/usr/bin/env python3
"""Run the trained AFS model on a turn from the training CSV.

This uses the same prompt builder as train_transition_model.py so the inference
input follows the training format exactly. The selected CSV row provides the
history, current coordinates, and target coordinates; family_profiles.csv
provides the member profiles.

Example:
    python3 experiments/neural_network/run_transition_model.py \
        --model-dir experiments/neural_network/output_3epochs/language_model \
        --heads experiments/neural_network/output_3epochs/prediction_heads.pt \
        --training-csv training_data.csv \
        --profiles-csv family_profiles.csv \
        --turn-id S0_T2
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def required_text(row: dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def build_profile_context(rows: list[dict[str, str]]) -> dict[str, str]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        family_id = required_text(row, "family_id")
        role = required_text(row, "member_role")
        if family_id and role:
            grouped.setdefault(family_id, []).append(row)
    contexts = {}
    for family_id, members in grouped.items():
        members.sort(key=lambda item: (int(item.get("member_order") or 0), item["member_role"]))
        roster = required_text(members[0], "family_members")
        lines = [
            f"- {required_text(member, 'member_role')}: "
            f"{required_text(member, 'personality_profile') or '(no profile provided)'}"
            for member in members
        ]
        contexts[family_id] = "\n".join([
            f"家族メンバー: {roster or ', '.join(m['member_role'] for m in members)}",
            "各メンバーの性格・特徴:",
            *lines,
        ])
    return contexts


def make_prompt(row: dict[str, str], profile_context: str, history_turns: int) -> str:
    try:
        history = json.loads(required_text(row, "history_before_json") or "[]")
    except json.JSONDecodeError:
        history = []
    if not isinstance(history, list):
        history = []
    history = history[-history_turns:] if history_turns > 0 else []
    history_lines = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        utterance = str(turn.get("utterance", "")).strip()
        if utterance:
            speaker = str(turn.get("speaker", "unknown")).strip()
            recipient = str(turn.get("recipient", "")).strip()
            directed = f" -> {recipient}" if recipient else ""
            history_lines.append(f"{speaker}{directed}: {utterance}")
    history_text = "\n".join(history_lines) if history_lines else "(会話履歴なし)"
    return (
        "あなたは家族会話シミュレーションの次の発話を予測します。\n"
        f"家族の特徴:\n{profile_context}\n"
        f"現在のFACES状態座標: x={required_text(row, 'state_before_x') or 'unknown'}, "
        f"y={required_text(row, 'state_before_y') or 'unknown'}\n"
        f"目標とするFACES状態座標: x={required_text(row, 'target_x') or 'unknown'}, "
        f"y={required_text(row, 'target_y') or 'unknown'}\n"
        f"直近の会話履歴:\n{history_text}\n"
        "次に話す人と発話を出力してください。\n"
        "次に話す人:"
    )


def resolve_hidden_size(config) -> int:
    for key in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, key, None)
        if value:
            return int(value)
    raise ValueError("Could not determine hidden size from the model config.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--training-csv", type=Path, default=Path("training_data.csv"))
    parser.add_argument("--profiles-csv", type=Path, default=Path("family_profiles.csv"))
    parser.add_argument("--turn-id", required=True)
    parser.add_argument("--session-id")
    parser.add_argument("--history-turns", type=int, default=12)
    parser.add_argument("--max-prompt-tokens", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install torch and transformers before running inference.") from exc

    turns = read_csv(args.training_csv)
    matches = [
        row for row in turns
        if required_text(row, "turn_id") == args.turn_id
        and (not args.session_id or required_text(row, "session_id") == args.session_id)
    ]
    if not matches:
        raise SystemExit(f"No CSV row found for turn_id={args.turn_id!r}.")
    if len(matches) > 1:
        raise SystemExit("That turn_id occurs in multiple sessions; pass --session-id too.")
    row = matches[0]

    family_id = required_text(row, "family_id")
    profiles = build_profile_context(read_csv(args.profiles_csv))
    if family_id not in profiles:
        raise SystemExit(f"No family profile found for family_id={family_id!r}.")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable in this runtime.")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS was requested but is unavailable in this runtime.")
    device = torch.device(device_name)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        use_fast=True,
        fix_mistral_regex=True,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_dir).to(device)
    model.eval()
    prompt = make_prompt(row, profiles[family_id], args.history_turns)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_prompt_tokens,
    ).to(device)

    checkpoint = torch.load(args.heads, map_location=device, weights_only=True)
    hidden_size = resolve_hidden_size(model.config)
    labels = checkpoint["speaker_labels"]
    speaker_head = torch.nn.Linear(hidden_size, len(labels)).to(device)
    state_head = torch.nn.Linear(hidden_size, 2).to(device)
    speaker_head.load_state_dict(checkpoint["speaker_head"])
    state_head.load_state_dict(checkpoint["state_head"])
    speaker_head.eval()
    state_head.eval()

    with torch.no_grad():
        outputs = model(
            **encoded,
            output_hidden_states=True,
            return_dict=True,
        )
        last_prompt_hidden = outputs.hidden_states[-1][0, -1].unsqueeze(0)
        speaker_logits = speaker_head(last_prompt_hidden)
        speaker = labels[int(speaker_logits.argmax(dim=-1).item())]
        state_xy = torch.sigmoid(state_head(last_prompt_hidden))[0] * 100.0

        generated = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    continuation = generated[0, encoded["input_ids"].shape[1]:]
    print(f"入力に使った turn_id: {args.turn_id}")
    print(f"実行デバイス: {device}")
    print(f"話者分類ヘッドの予測: {speaker}")
    print(f"会話後の状態予測座標: x={state_xy[0].item():.2f}, y={state_xy[1].item():.2f}")
    print("\n文章生成ヘッドの出力:")
    print(tokenizer.decode(continuation, skip_special_tokens=True))


if __name__ == "__main__":
    main()
