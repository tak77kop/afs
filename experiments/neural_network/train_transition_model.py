#!/usr/bin/env python3
"""Train a small AFS dialogue/state-transition baseline from the exported CSVs.

Dependencies:
    pip install torch "transformers<5" sentencepiece

Example:
    python3 experiments/neural_network/train_transition_model.py \
        --training-csv training_data.csv \
        --profiles-csv family_profiles.csv \
        --output-dir experiments/neural_network/output

Each CSV row is one dialogue turn. The model receives the recent history,
current FACES coordinates, the desired target coordinates, and the family
member profiles. It learns to predict the next speaker and utterance. The
post-conversation FACES coordinates are learned only from segment-final rows,
where those values are present in the CSV.

This is an experimental baseline, not a claim that a model trained on a small
number of sessions will generalize to new families.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv", type=Path, default=Path("training_data.csv"),
        help="A training_data CSV file or a directory containing training_data*.csv files.",
    )
    parser.add_argument(
        "--profiles-csv", type=Path, default=Path("family_profiles.csv"),
        help="A family_profiles CSV file or a directory containing family_profiles*.csv files.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("experiments/neural_network/output"),
    )
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-prompt-tokens", type=int, default=768)
    parser.add_argument("--max-response-tokens", type=int, default=192)
    parser.add_argument("--history-turns", type=int, default=12)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speaker-loss-weight", type=float, default=0.5)
    parser.add_argument("--state-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--device", default="auto",
        help="auto (CUDA if available, otherwise CPU), cpu, cuda, or mps",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_paths(path: Path, prefix: str) -> list[Path]:
    """Accept one CSV or recursively collect files with the expected prefix."""
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Expected a CSV file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"CSV file or directory not found: {path}")
    matches = sorted(p for p in path.rglob(f"{prefix}*.csv") if p.is_file())
    if not matches:
        raise FileNotFoundError(
            f"No {prefix}*.csv files found under directory: {path}"
        )
    return matches


def read_csv_collection(path: Path, prefix: str, dedupe_key: tuple[str, ...]) -> list[dict[str, str]]:
    """Read and merge CSV files, dropping identical duplicate records."""
    files = csv_paths(path, prefix)
    merged: dict[tuple[str, ...], dict[str, str]] = {}
    for csv_path in files:
        for row_number, row in enumerate(read_csv(csv_path), start=2):
            key = tuple(required_text(row, field) for field in dedupe_key)
            if not all(key):
                raise ValueError(
                    f"Missing deduplication field {dedupe_key} at {csv_path}:{row_number}"
                )
            previous = merged.get(key)
            if previous is None:
                merged[key] = row
            elif previous != row:
                raise ValueError(
                    f"Conflicting duplicate record for {dedupe_key}={key} "
                    f"(found in {csv_path}:{row_number}). Resolve the conflicting CSV rows first."
                )
    print(f"Read {len(files)} {prefix}*.csv file(s); {len(merged)} unique rows.")
    for csv_path in files:
        print(f"  - {csv_path}")
    return list(merged.values())


def required_text(row: dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def parse_float(row: dict[str, str], key: str) -> float | None:
    raw = required_text(row, key)
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not (-1e6 < value < 1e6):
        return None
    return value


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "y"}


def build_profile_context(rows: list[dict[str, str]]) -> dict[str, str]:
    """Join one-row-per-member profiles into a stable prompt section."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        family_id = required_text(row, "family_id")
        role = required_text(row, "member_role")
        if not family_id or not role:
            continue
        grouped.setdefault(family_id, []).append(row)

    result: dict[str, str] = {}
    for family_id, members in grouped.items():
        members.sort(key=lambda item: (int(item.get("member_order") or 0), item["member_role"]))
        lines = []
        for member in members:
            role = required_text(member, "member_role")
            personality = required_text(member, "personality_profile")
            lines.append(f"- {role}: {personality or '(no profile provided)'}")
        roster = required_text(members[0], "family_members")
        result[family_id] = "\n".join([
            f"家族メンバー: {roster or ', '.join(m['member_role'] for m in members)}",
            "各メンバーの性格・特徴:",
            *lines,
        ])
    return result


def render_history(history_json: str, history_turns: int) -> list[str]:
    try:
        history = json.loads(history_json or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(history, list):
        return []
    history = history[-history_turns:] if history_turns > 0 else []
    lines = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker", "unknown")).strip()
        recipient = str(turn.get("recipient", "")).strip()
        utterance = str(turn.get("utterance", "")).strip()
        if not utterance:
            continue
        directed = f" -> {recipient}" if recipient else ""
        lines.append(f"{speaker}{directed}: {utterance}")
    return lines


def make_prompt(
    row: dict[str, str], profile_context: str, history_turns: int
) -> str:
    current_x = required_text(row, "state_before_x") or "unknown"
    current_y = required_text(row, "state_before_y") or "unknown"
    target_x = required_text(row, "target_x") or "unknown"
    target_y = required_text(row, "target_y") or "unknown"
    history = render_history(required_text(row, "history_before_json"), history_turns)
    history_text = "\n".join(history) if history else "(会話履歴なし)"
    return (
        "あなたは家族会話シミュレーションの次の発話を予測します。\n"
        f"家族の特徴:\n{profile_context}\n"
        f"現在のFACES状態座標: x={current_x}, y={current_y}\n"
        f"目標とするFACES状態座標: x={target_x}, y={target_y}\n"
        f"直近の会話履歴:\n{history_text}\n"
        "次に話す人と発話を出力してください。\n"
        "次に話す人:"
    )


@dataclass
class Example:
    prompt: str
    response: str
    speaker: str
    state_after: tuple[float, float] | None
    session_id: str
    turn_id: str


def make_examples(
    turns: list[dict[str, str]],
    profiles: dict[str, str],
    history_turns: int,
) -> tuple[list[Example], dict[str, int]]:
    examples: list[Example] = []
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for row in turns:
        family_id = required_text(row, "family_id")
        if not family_id or family_id not in profiles:
            skip("family_profile_missing")
            continue
        speaker = required_text(row, "next_speaker")
        utterance = required_text(row, "utterance")
        if not speaker or not utterance:
            skip("speaker_or_utterance_missing")
            continue
        if required_text(row, "parse_status") == "needs_review":
            skip("parse_status_needs_review")
            continue
        try:
            json.loads(required_text(row, "history_before_json") or "[]")
        except json.JSONDecodeError:
            skip("invalid_history_json")
            continue

        state_after = None
        if parse_bool(required_text(row, "is_segment_end")):
            after_x = parse_float(row, "state_after_x")
            after_y = parse_float(row, "state_after_y")
            if after_x is not None and after_y is not None:
                state_after = (after_x, after_y)
            else:
                skip("segment_end_without_state_after")

        response = f" {speaker}\n発話: {utterance}"
        examples.append(Example(
            prompt=make_prompt(row, profiles[family_id], history_turns),
            response=response,
            speaker=speaker,
            state_after=state_after,
            session_id=required_text(row, "session_id") or "unknown-session",
            turn_id=required_text(row, "turn_id") or "unknown-turn",
        ))
    return examples, skipped


def split_by_session(
    examples: list[Example], validation_fraction: float, seed: int
) -> tuple[list[Example], list[Example]]:
    sessions = sorted({example.session_id for example in examples})
    if len(sessions) < 2 or validation_fraction <= 0:
        return examples, []
    shuffled = list(sessions)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    validation_sessions = set(shuffled[:validation_count])
    train = [ex for ex in examples if ex.session_id not in validation_sessions]
    validation = [ex for ex in examples if ex.session_id in validation_sessions]
    if not train or not validation:
        return examples, []
    return train, validation


def choose_device(requested: str, torch: Any) -> Any:
    if requested != "auto":
        if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS device was requested, but MPS is unavailable.")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but CUDA is unavailable.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Some PyTorch/MPS combinations can abort the entire Python process with
    # an Objective-C exception during matrix operations. Keep auto mode stable
    # on Macs; MPS remains available as an explicit opt-in via --device mps.
    return torch.device("cpu")


def encode_examples(examples: list[Example], tokenizer: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for example in examples:
        prompt_ids = tokenizer.encode(
            example.prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_prompt_tokens,
        )
        response_ids = tokenizer.encode(
            example.response,
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_response_tokens,
        )
        if tokenizer.eos_token_id is not None:
            response_ids = response_ids + [tokenizer.eos_token_id]
        if not prompt_ids or not response_ids:
            continue
        encoded.append({
            "prompt_ids": prompt_ids,
            "input_ids": prompt_ids + response_ids,
            "prompt_length": len(prompt_ids),
            "speaker": example.speaker,
            "state_after": example.state_after,
            "turn_id": example.turn_id,
        })
    return encoded


def make_batch(items: list[dict[str, Any]], pad_id: int, device: Any, torch: Any) -> dict[str, Any]:
    max_length = max(len(item["input_ids"]) for item in items)
    input_ids = torch.full((len(items), max_length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(items), max_length), dtype=torch.long)
    labels = torch.full((len(items), max_length), -100, dtype=torch.long)
    for index, item in enumerate(items):
        ids = item["input_ids"]
        length = len(ids)
        input_ids[index, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[index, :length] = 1
        labels[index, item["prompt_length"]:length] = torch.tensor(
            ids[item["prompt_length"]:], dtype=torch.long
        )
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
        "prompt_lengths": [item["prompt_length"] for item in items],
        "speakers": [item["speaker"] for item in items],
        "states": [item["state_after"] for item in items],
        "turn_ids": [item["turn_id"] for item in items],
    }


def resolve_hidden_size(config: Any) -> int:
    for key in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, key, None)
        if value:
            return int(value)
    raise ValueError("Could not determine hidden size from the selected model config.")


def run_epoch(
    model: Any,
    head_speaker: Any,
    head_state: Any,
    items: list[dict[str, Any]],
    speaker_to_id: dict[str, int],
    optimizer: Any,
    device: Any,
    args: argparse.Namespace,
    torch: Any,
    training: bool,
) -> dict[str, float]:
    model.train(training)
    head_speaker.train(training)
    head_state.train(training)
    shuffled = list(items)
    if training:
        random.shuffle(shuffled)
    totals = {"loss": 0.0, "lm_loss": 0.0, "speaker_loss": 0.0, "state_loss": 0.0}
    speaker_correct = 0
    speaker_total = 0
    state_total = 0
    batch_count = 0
    total_batches = (len(shuffled) + args.batch_size - 1) // args.batch_size

    for start in range(0, len(shuffled), args.batch_size):
        batch_items = shuffled[start:start + args.batch_size]
        batch = make_batch(batch_items, model.config.pad_token_id, device, torch)
        grad_context = torch.enable_grad() if training else torch.no_grad()
        with grad_context:
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = output.hidden_states[-1]
            pooled = torch.stack([
                hidden[index, prompt_length - 1]
                for index, prompt_length in enumerate(batch["prompt_lengths"])
            ])
            speaker_logits = head_speaker(pooled)
            speaker_labels = torch.tensor(
                [speaker_to_id[label] for label in batch["speakers"]],
                dtype=torch.long,
                device=device,
            )
            speaker_loss = torch.nn.functional.cross_entropy(speaker_logits, speaker_labels)
            predicted_speakers = speaker_logits.argmax(dim=-1)
            speaker_correct += int((predicted_speakers == speaker_labels).sum().item())
            speaker_total += len(batch_items)

            state_indices = [
                index for index, value in enumerate(batch["states"]) if value is not None
            ]
            if state_indices:
                truth = torch.tensor(
                    [batch["states"][index] for index in state_indices],
                    dtype=torch.float32,
                    device=device,
                ) / 100.0
                predicted = torch.sigmoid(head_state(pooled[state_indices]))
                state_loss = torch.nn.functional.mse_loss(predicted, truth)
                state_total += len(state_indices)
            else:
                state_loss = pooled.sum() * 0.0

            lm_loss = output.loss
            total_loss = (
                lm_loss
                + args.speaker_loss_weight * speaker_loss
                + args.state_loss_weight * state_loss
            )
            losses = {
                "language-model": lm_loss,
                "speaker": speaker_loss,
                "state": state_loss,
                "total": total_loss,
            }
            bad_losses = [name for name, value in losses.items() if not torch.isfinite(value).all()]
            if bad_losses:
                raise FloatingPointError(
                    f"Non-finite {', '.join(bad_losses)} loss in batch "
                    f"{start // args.batch_size + 1}/{total_batches}; "
                    f"turn_ids={batch['turn_ids']}. No optimizer update was applied."
                )
            if training:
                optimizer.zero_grad(set_to_none=True)
                parameters = (
                    list(model.parameters())
                    + list(head_speaker.parameters())
                    + list(head_state.parameters())
                )
                named_parameters = (
                    [(f"model.{name}", parameter) for name, parameter in model.named_parameters()]
                    + [(f"speaker_head.{name}", parameter) for name, parameter in head_speaker.named_parameters()]
                    + [(f"state_head.{name}", parameter) for name, parameter in head_state.named_parameters()]
                )
                if batch_count == 0 and device.type != "mps":
                    # Isolate task objectives on the first batch without
                    # updating weights, to identify the source of NaN gradients.
                    component_results = []
                    components = (
                        ("language-model", lm_loss),
                        ("speaker", speaker_loss),
                        ("state", state_loss),
                    )
                    for component_index, (component_name, component_loss) in enumerate(components):
                        optimizer.zero_grad(set_to_none=True)
                        component_loss.backward(retain_graph=True)
                        bad_names = [
                            name for name, parameter in named_parameters
                            if parameter.grad is not None
                            and not torch.isfinite(parameter.grad).all()
                        ]
                        component_results.append(
                            f"{component_name} loss={component_loss.item():.6g}, "
                            f"nonfinite_gradients={bad_names[:8] or 'none'}"
                        )
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        "First-batch gradient diagnostic: "
                        + "; ".join(component_results),
                        flush=True,
                    )
                    if any("nonfinite_gradients=['" in result for result in component_results):
                        raise FloatingPointError(
                            "NaN gradient found during first-batch diagnostic; "
                            f"turn_ids={batch['turn_ids']}. No optimizer update was applied."
                        )
                elif batch_count == 0 and device.type == "mps":
                    print(
                        "First-batch component-by-component gradient diagnostic skipped on MPS "
                        "to avoid retaining multiple large computation graphs.",
                        flush=True,
                    )
                total_loss.backward()
                bad_parameters = []
                for name, parameter in named_parameters:
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        bad_parameters.append(name)
                if bad_parameters:
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        f"Non-finite gradient in batch "
                        f"{start // args.batch_size + 1}/{total_batches}; "
                        f"turn_ids={batch['turn_ids']}; "
                        f"losses={{lm: {lm_loss.item()}, speaker: {speaker_loss.item()}, "
                        f"state: {state_loss.item()}}}; "
                        f"first_bad_parameters={bad_parameters[:12]}. "
                        "No optimizer update was applied."
                    )
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    max_norm=1.0,
                )
                optimizer.step()
        if batch_count == 0:
            torch.autograd.set_detect_anomaly(False)

        totals["loss"] += float(total_loss.detach().cpu())
        totals["lm_loss"] += float(lm_loss.detach().cpu())
        totals["speaker_loss"] += float(speaker_loss.detach().cpu())
        totals["state_loss"] += float(state_loss.detach().cpu())
        batch_count += 1
        if training and (batch_count % 10 == 0 or batch_count == total_batches):
            print(
                f"  batch {batch_count}/{total_batches}: "
                f"loss={float(total_loss.detach().cpu()):.4f} "
                f"lm={float(lm_loss.detach().cpu()):.4f}",
                flush=True,
            )

    divisor = max(1, batch_count)
    return {
        **{key: value / divisor for key, value in totals.items()},
        "speaker_accuracy": speaker_correct / max(1, speaker_total),
        "state_examples": float(state_total),
    }


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")
    random.seed(args.seed)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Install them with: "
            "pip install torch transformers sentencepiece"
        ) from exc

    profile_rows = read_csv_collection(
        args.profiles_csv,
        "family_profiles",
        ("family_id", "member_role"),
    )
    profile_contexts = build_profile_context(profile_rows)
    raw_rows = read_csv_collection(
        args.training_csv,
        "training_data",
        ("session_id", "turn_id"),
    )
    examples, skipped = make_examples(raw_rows, profile_contexts, args.history_turns)
    if not examples:
        raise SystemExit("No usable training rows were found in the CSV files.")

    train_examples, validation_examples = split_by_session(
        examples, args.validation_fraction, args.seed
    )
    sessions = sorted({example.session_id for example in examples})
    if not validation_examples:
        print(
            "WARNING: only one usable session is available (or validation was disabled). "
            "Training will use all rows, so this run cannot measure generalization."
        )
    if len(sessions) < 3:
        print(
            f"WARNING: data contains {len(sessions)} session(s) and "
            f"{sum(example.state_after is not None for example in examples)} "
            "post-state labels. Treat the result as a pipeline smoke test."
        )
    print(f"Usable turns: {len(examples)}; train: {len(train_examples)}; validation: {len(validation_examples)}")
    if skipped:
        print("Skipped rows:", json.dumps(skipped, ensure_ascii=False, sort_keys=True))

    # The default Qwen checkpoint provides tokenizer.json, avoiding the
    # SentencePiece/protobuf conversion path that failed with the prior model.
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    device = choose_device(args.device, torch)
    model.to(device)

    train_items = encode_examples(train_examples, tokenizer, args)
    validation_items = encode_examples(validation_examples, tokenizer, args)
    if not train_items:
        raise SystemExit("The tokenizer produced no usable training sequences.")

    speaker_labels = sorted({example.speaker for example in examples})
    speaker_to_id = {speaker: index for index, speaker in enumerate(speaker_labels)}
    hidden_size = resolve_hidden_size(model.config)
    head_speaker = torch.nn.Linear(hidden_size, len(speaker_labels)).to(device)
    head_state = torch.nn.Linear(hidden_size, 2).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters())
        + list(head_speaker.parameters())
        + list(head_state.parameters()),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    best_validation_loss = float("inf")
    best_state: dict[str, Any] | None = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, head_speaker, head_state, train_items, speaker_to_id,
            optimizer, device, args, torch, training=True,
        )
        line = f"Epoch {epoch}/{args.epochs} train={train_metrics}"
        if validation_items:
            validation_metrics = run_epoch(
                model, head_speaker, head_state, validation_items, speaker_to_id,
                optimizer, device, args, torch, training=False,
            )
            line += f" validation={validation_metrics}"
            if validation_metrics["loss"] < best_validation_loss:
                best_validation_loss = validation_metrics["loss"]
                best_state = {
                    "speaker": {k: v.detach().cpu().clone() for k, v in head_speaker.state_dict().items()},
                    "state": {k: v.detach().cpu().clone() for k, v in head_state.state_dict().items()},
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                }
        print(line)

    if best_state is not None:
        model.load_state_dict(best_state["model"])
        head_speaker.load_state_dict(best_state["speaker"])
        head_state.load_state_dict(best_state["state"])

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "language_model"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save({
        "speaker_head": head_speaker.state_dict(),
        "state_head": head_state.state_dict(),
        "speaker_labels": speaker_labels,
        "model_name": args.model_name,
        "state_coordinate_scale": 100.0,
        "input_fields": [
            "history_before_json", "state_before_x", "state_before_y",
            "target_x", "target_y", "family_profiles.csv",
        ],
        "output_fields": ["next_speaker", "utterance", "state_after_x", "state_after_y"],
    }, output_dir / "prediction_heads.pt")
    metadata = {
        "model_name": args.model_name,
        "epochs": args.epochs,
        "seed": args.seed,
        "training_rows": len(train_examples),
        "validation_rows": len(validation_examples),
        "session_count": len(sessions),
        "speaker_labels": speaker_labels,
        "state_after_label_count": sum(ex.state_after is not None for ex in examples),
        "warning": "Small experimental dataset; results may overfit and are not validated for generalization.",
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved model and prediction heads to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
