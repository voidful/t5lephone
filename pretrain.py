"""Check a T5lephone CSV or train a ByT5-tokenized sequence-to-sequence model."""
import argparse
import csv
from pathlib import Path
import re

from telephone.masking import read_pairs
from telephone.training import PhonePairs, load_model


def check_csv(path, source_limit, target_limit):
    count = 0
    maxima = [0, 0]
    for count, pair in enumerate(read_pairs(path), 1):
        for i, (text, limit) in enumerate(zip(pair, (source_limit, target_limit))):
            # Each sentinel is one extra token, all other characters use UTF-8 bytes.
            size = len(re.sub(r"<extra_id_\d+>", "#", text).encode("utf-8")) + 1  # EOS
            if size > limit:
                field = "source" if i == 0 else "target"
                raise ValueError(f"Row {count}: {field} has {size} ByT5 tokens (limit {limit}).")
            maxima[i] = max(maxima[i], size)
    if not count:
        raise ValueError("No training pairs found.")
    print(f"Checked {count} pairs. Longest ByT5 source/target with EOS: {maxima[0]}/{maxima[1]}.")
    return count


def train(args):
    from transformers import ByT5Tokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    if args.save_dir.exists() and (not args.save_dir.is_dir() or any(args.save_dir.iterdir())):
        raise ValueError("Choose an empty --save_dir.")
    tokenizer = ByT5Tokenizer()
    data = PhonePairs(args.input_csv, tokenizer, args.max_source_length, args.max_target_length)
    model = load_model(args.model, local_files_only=args.local_files_only)
    if model.get_input_embeddings().num_embeddings < len(tokenizer):
        raise ValueError("Model vocabulary is too small for the ByT5 tokenizer.")
    options = TrainingArguments(
        output_dir=str(args.save_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        report_to=args.report_to,
        logging_steps=1,
        seed=args.seed,
        use_cpu=args.cpu,
    )
    trainer = Trainer(
        model=model,
        args=options,
        train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    trainer.train()
    trainer.save_model()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.save_dir)
        print(f"Saved model and tokenizer to {args.save_dir}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True, help="Headerless source,target CSV")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate all rows offline without training")
    mode.add_argument("--train", action="store_true", help="Load weights and train on the validated data")
    parser.add_argument("--model", help="ByT5-compatible model ID or local directory")
    parser.add_argument("--save_dir", type=Path)
    parser.add_argument("--max_source_length", type=int, default=1024)
    parser.add_argument("--max_target_length", type=int, default=200)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_steps", type=int, default=-1, help="Positive update limit overrides epochs")
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--report_to", choices=("none", "wandb"), default="none")
    args = parser.parse_args(argv)
    if args.train and (not args.model or not args.save_dir):
        parser.error("--train requires --model and --save_dir")
    if min(args.batch, args.epochs, args.grad_accum, args.save_steps) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Batch size, epoch count, gradient accumulation, save steps and rate must be positive.")
    if args.max_steps != -1 and args.max_steps <= 0:
        parser.error("--max_steps must be positive or -1")
    try:
        check_csv(args.input_csv, args.max_source_length, args.max_target_length)
        if args.train:
            train(args)
    except ImportError as error:
        parser.error(f"{error}. Install training dependencies with pip install '.[train]'.")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
