"""Training helpers. Keep preparation and validation free of model imports."""
import warnings

from .masking import read_pairs


def load_model(name, local_files_only=False):
    from transformers import AutoModelForSeq2SeqLM

    model, info = AutoModelForSeq2SeqLM.from_pretrained(
        name, local_files_only=local_files_only, output_loading_info=True
    )
    missing = set(info.get("missing_keys", []))
    # Some Transformers versions create independent random encoder/decoder
    # embeddings when the legacy LongT5 checkpoint stores only shared.weight.
    # The separately trained output projection must remain untouched.
    if (model.config.model_type == "longt5" and
            missing == {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}):
        model.set_input_embeddings(model.shared)
        warnings.warn("Reconnected both LongT5 input embeddings to the checkpoint's shared.weight.")
    elif missing:
        raise ValueError(f"Missing checkpoint weights: {sorted(missing)}")
    return model


class PhonePairs:
    """Validate once, tokenize lazily, and never silently truncate a span."""
    def __init__(self, path, tokenizer, max_source_length, max_target_length):
        self.rows = list(read_pairs(path))
        if not self.rows:
            raise ValueError("The training CSV is empty.")
        self.tokenizer = tokenizer
        self.limits = (max_source_length, max_target_length)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        source, target = self.rows[index]
        features = self.tokenizer(source, truncation=False)
        features["labels"] = self.tokenizer(target, truncation=False)["input_ids"]
        for key, limit in zip(("input_ids", "labels"), self.limits):
            if len(features[key]) > limit:
                raise ValueError(f"Row {index + 1}: {key} exceeds {limit}. Split it or increase the limit.")
        return features
