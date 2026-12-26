import argparse

from .main import Telephonemizer
from .masking import encode_line


def main():
    parser = argparse.ArgumentParser(description="Preview phone codes and UTF-8 bytes without an audio model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="English text (requires eSpeak)")
    source.add_argument("--ipa", help="Space-separated IPA phones")
    args = parser.parse_args()
    try:
        phones = Telephonemizer(False).text_phones(args.text) if args.text is not None else args.ipa.split()
        compact = "".join(encode_line(" ".join(phones)))
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    print("IPA:", " ".join(phones))
    print("Phone code:", compact)
    print("UTF-8 bytes:", list(compact.encode("utf-8")))


if __name__ == "__main__":
    main()
