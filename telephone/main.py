"""Convert English text or 16 kHz speech to the project's compact phone notation."""
import os
from pathlib import Path
import shutil
import unicodedata

DEFAULT_AUDIO_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def encode_phone(phone):
    # Preserve the historical ordered replacements used by the published examples.
    # Apply only to phone data, never to T5 sentinel strings.
    for ipa, code in _phn2word_mapping_table.items():
        phone = phone.replace(ipa, code)
    return phone


def _prepare_espeak():
    try:
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError as error:
        raise RuntimeError("Install phonemizer to convert English text or audio.") from error
    if not os.getenv("PHONEMIZER_ESPEAK_LIBRARY") and not EspeakBackend.is_available():
        # macOS can find the Homebrew binary but miss its sibling shared library.
        for name in ("espeak-ng", "espeak"):
            program = shutil.which(name)
            if program:
                library = Path(program).resolve().parents[1] / "lib" / f"lib{name}.dylib"
                if library.is_file():
                    EspeakWrapper.set_library(str(library))
                    break
    if not EspeakBackend.is_available():
        raise RuntimeError("Install eSpeak NG or set PHONEMIZER_ESPEAK_LIBRARY to its shared library.")
    return EspeakBackend


class UnsupportedScriptError(ValueError):
    """The English backend would read a character name instead of the word."""


class Telephonemizer:
    def __init__(self, load_audio_model=True, *, audio_model=DEFAULT_AUDIO_MODEL, local_files_only=False):
        self.load_audio_model = load_audio_model
        self.audio_model = audio_model
        self.local_files_only = local_files_only
        self.backend = None
        self.model = None
        self.processor = None

    def text_phones(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter non-empty English text.")
        for position, char in enumerate(text, 1):
            if char.isalpha() and "LATIN" not in unicodedata.name(char, ""):
                raise UnsupportedScriptError(
                    f"Expected English text with Latin letters. Found U+{ord(char):04X} "
                    f"at character {position}. For other scripts, supply space-separated IPA instead."
                )
        if self.backend is None:
            backend = _prepare_espeak()
            from phonemizer.separator import Separator
            self.separator = Separator(phone=" ", word="\t", syllable="")
            self.backend = backend(language="en-us", language_switch="remove-flags")
        result = self.backend.phonemize([text.strip()], separator=self.separator, strip=True)
        phones = result[0].split() if result else []
        if not phones:
            raise ValueError("No phones found. Include speech sounds or words.")
        return phones

    def convert_text(self, text):
        return "".join(encode_phone(phone) for phone in self.text_phones(text))

    def convert_voice(self, audio_array, sampling_rate=16000):
        if not self.load_audio_model:
            raise ValueError("Enable load_audio_model=True before calling convert_voice.")
        if sampling_rate != 16000:
            raise ValueError("Resample to 16000 Hz before calling convert_voice.")
        import numpy as np
        samples = np.asarray(audio_array, dtype=np.float32)
        if samples.ndim != 1 or samples.size < 400 or not np.isfinite(samples).all():
            raise ValueError("Provide at least 400 finite samples as a mono waveform.")
        try:
            import torch
            from transformers import AutoModelForCTC, AutoProcessor
        except ImportError as error:
            raise RuntimeError("Install the speech extra with pip install '.[speech]'.") from error
        if self.model is None:
            _prepare_espeak()
            options = {"local_files_only": self.local_files_only}
            self.processor = AutoProcessor.from_pretrained(self.audio_model, **options)
            self.model = AutoModelForCTC.from_pretrained(self.audio_model, **options).eval()
        inputs = self.processor(samples, sampling_rate=sampling_rate, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        phones = self.processor.batch_decode(logits.argmax(dim=-1))[0].split()
        return "".join(encode_phone(phone) for phone in phones)


_phn2word_mapping_table = {'ð': 'T',
                           'ə': '@',
                           'ʌ': 'u',
                           'v': 'v',
                           'æ': 'a',
                           'n': 'n',
                           'd': 'd',
                           'ɪ': 'i',
                           't': 't',
                           'uː': 'U',
                           'eɪ': 'A',
                           'w': 'w',
                           'z': 'z',
                           'ɔ': 'o',
                           'f': 'f',
                           'ɔːɹ': 'Wr',
                           'ɹ': 'r',
                           'ɔː': 'W',
                           'b': 'b',
                           'aɪ': 'I',
                           'h': 'h',
                           'iː': 'E',
                           'i': 'E',
                           'm': 'm',
                           'ɜː': '3',
                           'tʃ': 'tS',
                           'ʃ': 'S',
                           's': 's',
                           'ɑːɹ': '~r',
                           'ɑː': '~',
                           'ɛɹ': 'er',
                           'ɛ': 'e',
                           'ɚ': 'er',
                           'l': 'l',
                           'oʊ': 'O',
                           'ʊ': 'U',
                           'ʊɹ': 'Ur',
                           'ŋ': 'N',
                           'oːɹ': 'Or',
                           'oː': 'O',
                           'ɡ': 'g',
                           'ɾ': 'd',
                           'p': 'p',
                           'θ': 'D',
                           'ɐ': '@',
                           'aʊ': '^U',
                           'ᵻ': 'i',
                           'j': 'j',
                           'ɪɹ': 'ir',
                           'k': 'k',
                           'əl': '@l',
                           'iə': 'E@',
                           'dʒ': 'dZ',
                           'ʒ': 'Z',
                           'ɔɪ': 'oi',
                           'ʔ': '|',
                           'n̩': 'n',
                           'aɪɚ': 'Ier',
                           'aɪə': 'I@',
                           'iːː': 'E',
                           'x': 'H',
                           'r': 'r',
                           'ɑ̃': 'A',
                           'ɡʲ': 'g',
                           }
