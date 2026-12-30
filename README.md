# T5lephone

Convert English text or 16 kHz speech into compact phone codes. Turn those
codes into masked inputs and targets for ByT5-style **pretraining**. These
examples do not include downstream task labels for supervised fine-tuning.

[Examples](example) · [Python package](pyproject.toml) · [Dependencies](requirements.txt)

## First example without a download

From a checkout, Python 3.9+ alone can preview the IPA input and validate the
bundled pairs. No model, eSpeak, package install or network is needed here.

```sh
python -m telephone --ipa "h ə l oʊ"
python pretrain.py --check --input_csv example/example_out_t5.csv
```

```text
IPA: h ə l oʊ
Phone code: h@lO
UTF-8 bytes: [104, 64, 108, 79]
Checked 35 pairs. Longest ByT5 source/target with EOS: 386/69.
```

The compact string is the input to the tokenizer. Raw UTF-8 bytes and model
IDs have different meanings. For this string the standard ByT5 tokenizer gives
`[107, 67, 111, 82, 1]` including EOS. You can check another pair file with the
same command, including [the longer example](example/example2_out_t5.csv).

## Convert English text

Use a virtual environment, preferably Python 3.11 or 3.12. Install eSpeak NG
(or eSpeak) with its shared library, then run

```sh
python -m pip install .
python -m telephone --text hello
```

```python
from telephone import Telephonemizer

phones = Telephonemizer()
print(phones.convert_text("hello"))  # h@lO on eSpeak 1.48
```

The text backend uses US English. Non-Latin letters, including mixed input
such as `Hello 世界`, raise `ValueError` before conversion. Otherwise eSpeak can
produce the same letter names for different words. The error identifies the
Unicode code point and its position. Accents, numbers and punctuation are
allowed. This check cannot identify the language of Latin text.

Use `--ipa` or the CSV converter's `--input-format ipa` for phonemes you have
already verified. A mixed-script text batch stops at the affected line
without publishing a partial file. The separate Wikipedia collection script
skips such sentences and prints a count.

Pronunciation can vary across speech engines. If phonemizer cannot locate
eSpeak, set `PHONEMIZER_ESPEAK_LIBRARY` to the shared library file. The
project retains its historical ordered IPA replacements within each phone.
Stress marks are omitted and some sounds share codes. Unknown characters may
remain Unicode. This notation cannot be inverted to recover the original text.

## Prepare a training CSV

```sh
python data_processing/data_preprocessing_t5.py --data example/example.txt --poisson_lam 20 --mask_prob 0.15 --seed 42 --output_name pairs.csv
python pretrain.py --check --input_csv pairs.csv
```

- Use one nonblank example per line. The default `--input-format ipa` expects
  space-separated phones. Use `--input-format text` for ordinary English or
  `--input-format code` for compact strings such as `h@lO` (character units).
- The output has two columns without a header. Existing files are protected.
  Choose a new output path or explicitly pass `--overwrite` for a prior output.
- Each example masks a rounded fraction of units, at least one. A one-phone
  example masks that phone entirely. Poisson lengths are clipped to the
  remaining budget. Separate spans have at least one visible unit between them.
  `--mask_prob` and `--total_mask_prob` are aliases. The same seed, input and
  NumPy version give the same pairs across worker counts.

The first line of [example.txt](example/example.txt) maps to `anerkEz@m`.
Here is the first [saved pair](example/example_out_t5.csv).

| Masked input | Target |
| --- | --- |
| `anerkEz@<extra_id_0>` | `<extra_id_0>m<extra_id_1>` |

Put `m` back at marker 0 to reconstruct the phone code. The final marker in
the target closes the last missing span, following
[T5 span corruption, Figure 2](https://arxiv.org/pdf/1910.10683#page=13).
The generator verifies every reconstruction. The offline checker rejects
empty targets, unmatched markers and overly long pairs before training.
Regenerate older T5 CSVs with empty targets or missing final sentinels.
The separate BART example uses full-sequence targets and is outside this format.

## Train deliberately

Install the training extra with `python -m pip install '.[train]'`. This command
loads a model, performs one optimizer update and writes a new directory. It
can require a large download and substantial RAM. Use a compatible local
checkpoint and `--local-files-only` to stay offline.

```sh
python pretrain.py --train --input_csv pairs.csv --model google/byt5-small --save_dir run-1 --max_steps 1 --batch 1
```

Use `--cpu` to force CPU execution. For a full run, set `--epochs`, `--batch`
and `--grad_accum`, and omit the one-step cap. A nonempty destination is rejected.
The trainer uses ByT5 IDs, dynamically pads each batch, ignores padded labels,
and saves the model and tokenizer after training. External experiment tracking
is off by default. Install WandB separately and opt in with `--report_to wandb`
if needed. All examples are validated before loading weights.

## Convert a waveform

Install `python -m pip install '.[speech]'` and use mono floating-point samples
at 16,000 Hz. The example reads a local PCM16 WAV. The first call to
`convert_voice` loads the [CTC phone model](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft).
This separate model may produce different phones from eSpeak.

```python
import wave
import numpy as np
from telephone import Telephonemizer

with wave.open("my-16k-mono.wav", "rb") as wav:
    assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
    samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") / 32768.0
print(Telephonemizer().convert_voice(samples, sampling_rate=16000))
```

For a local speech checkpoint use `Telephonemizer(audio_model="path/to/model", local_files_only=True)`.
For text-only use, `Telephonemizer(load_audio_model=False)` explicitly disables speech.

## Published checkpoints

| Model | Hugging Face |
| --- | --- |
| ByT5 | [phoneme_byt5_v2](https://huggingface.co/voidful/phoneme_byt5_v2) |
| mT5 | [phoneme-mt5](https://huggingface.co/voidful/phoneme-mt5) |
| LongT5 local | [phoneme-longt5-local](https://huggingface.co/voidful/phoneme-longt5-local) |
| LongT5 global | [phoneme-longt5-global](https://huggingface.co/voidful/phoneme-longt5-global) |

`telephone.training.load_model` handles legacy LongT5 checkpoints that store
the encoder and decoder inputs only as `shared.weight`. It reconnects those
inputs when both aliases are reported missing, leaving the output head intact.
Check tokenizer compatibility for the selected model before training.

Run the offline tests with `python -m unittest -v` after installing the base dependencies.
