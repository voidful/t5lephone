"""Convert English Wikipedia sentences, reporting unsupported writing systems."""

from telephone import Telephonemizer
from telephone.main import UnsupportedScriptError


def convert_sentences(doc, clean, converter):
    rows = []
    skipped = 0
    for sentence in doc.splitlines():
        if len(sentence) <= 100:
            continue
        cleaned = clean(sentence)
        text = cleaned.replace(" ", "").replace("ˈ", "").replace("ˌ", "").strip()
        if not text:
            continue
        try:
            code = converter.convert_text(text)
        except UnsupportedScriptError:
            skipped += 1
            continue
        rows.append([cleaned, code])
    return rows, skipped


def main():
    import nlp2
    from datasets import load_dataset
    from tqdm.auto import tqdm

    converter = Telephonemizer(load_audio_model=False)
    dataset = load_dataset("wikipedia", "20200501.en")
    rows = []
    skipped = 0
    for document in tqdm(dataset["train"]):
        batch, excluded = convert_sentences(document["text"], nlp2.clean_all, converter)
        rows.extend(batch)
        skipped += excluded
    print(f"Skipped {skipped} sentences with non-Latin letters.")
    nlp2.write_csv(rows, "wiki_pt.csv")


if __name__ == "__main__":
    main()
