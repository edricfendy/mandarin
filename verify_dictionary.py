"""Verify generated vocab readings, senses and classifiers against the structured dictionary."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOCAB = ROOT / "data" / "vocab.json"
SOURCE = ROOT / "complete-hsk-vocabulary.json"


def unique(values):
    result, seen = [], set()
    for value in values:
        value = str(value or "").strip()
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result


def expected_readings(entry):
    grouped = {}
    for form in entry.get("forms", []):
        pinyin = str((form.get("transcriptions") or {}).get("pinyin") or "").strip()
        group = grouped.setdefault(pinyin, {"p": pinyin, "t": [], "m": [], "cl": []})
        traditional = form.get("traditional")
        group["t"].extend(traditional if isinstance(traditional, list) else [traditional])
        for meaning in form.get("meanings") or []:
            group["m"].extend(part.strip() for part in re.split(r"[;；]", str(meaning)) if part.strip())
        group["cl"].extend(form.get("classifiers") or [])
    return [
        {"p": group["p"], "t": unique(group["t"]), "m": unique(group["m"]), "cl": unique(group["cl"])}
        for group in grouped.values()
    ]


def main():
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_hanzi = {}
    for item in vocab:
        hanzi = item.get("h")
        if not hanzi or hanzi in by_hanzi:
            raise ValueError(f"Missing or duplicate app vocabulary key: {hanzi!r}")
        by_hanzi[hanzi] = item

    source_by_hanzi = {item.get("simplified"): item for item in source}
    if set(by_hanzi) != set(source_by_hanzi):
        raise ValueError("Vocabulary coverage mismatch between app and dictionary source.")

    sense_count = classifier_count = multi_reading_count = regional_count = 0
    for hanzi, source_entry in source_by_hanzi.items():
        actual = by_hanzi[hanzi]
        expected = expected_readings(source_entry)
        actual_readings = actual.get("r")
        if not isinstance(actual_readings, list) or not actual_readings:
            raise ValueError(f"Missing structured readings for {hanzi}")
        normalized_actual = []
        for reading in actual_readings:
            classifiers = [item.get("h") if isinstance(item, dict) else item for item in reading.get("cl", [])]
            normalized_actual.append({
                "p": reading.get("p", ""), "t": unique(reading.get("t", [])),
                "m": unique(reading.get("m", [])), "cl": unique(classifiers),
            })
        if normalized_actual != expected:
            raise ValueError(f"Structured data differs from source for {hanzi}")
        if not actual.get("p") or not actual.get("e"):
            raise ValueError(f"Missing pinyin or meaning for {hanzi}")
        sense_count += sum(len(reading["m"]) for reading in expected)
        classifier_count += sum(len(reading["cl"]) for reading in expected)
        if len(expected) > 1:
            multi_reading_count += 1
        regional_count += sum(
            1 for reading in expected for meaning in reading["m"]
            if re.search(r"\((?:PRC|non-PRC)\)\s*$", meaning, re.I)
        )

    print(f"Verified {len(vocab):,} entries against {len(source):,} source entries.")
    print(f"Pronunciation-grouped sense items: {sense_count:,}")
    print(f"Classifier associations: {classifier_count:,}")
    print(f"Entries with multiple readings: {multi_reading_count:,}")
    print(f"PRC / non-PRC tagged senses: {regional_count:,}")
    print("PASS: no missing entries, readings, senses or classifier associations.")


if __name__ == "__main__":
    main()
