"""Verify coverage and integrity of structured Mandarin dictionary data."""
import json
import re
from pathlib import Path

VOCAB = Path(__file__).resolve().parent / "data" / "vocab.json"

def main():
    data = json.loads(VOCAB.read_text(encoding="utf-8"))
    if len(data) != 11470:
        raise SystemExit(f"Expected 11,470 entries; found {len(data):,}")

    seen = set()
    readings = senses = classifiers = multi_reading = 0
    errors = []
    for item in data:
        hanzi = item.get("h")
        if not hanzi or hanzi in seen:
            errors.append(f"Missing or duplicate headword: {hanzi!r}")
        seen.add(hanzi)
        if not item.get("p") or not item.get("e"):
            errors.append(f"{hanzi}: missing base pinyin or original gloss")
        groups = item.get("r")
        if not isinstance(groups, list) or not groups:
            errors.append(f"{hanzi}: missing structured reading groups")
            continue
        if len(groups) > 1:
            multi_reading += 1
        for group in groups:
            readings += 1
            if not group.get("p"):
                errors.append(f"{hanzi}: reading without pinyin")
            meanings = group.get("m")
            if not isinstance(meanings, list) or not meanings:
                errors.append(f"{hanzi}: reading without meanings")
            for meaning in meanings or []:
                if re.search(r"\bCL\s*:", meaning, re.I):
                    errors.append(f"{hanzi}: classifier abbreviation still in a meaning")
            for classifier in group.get("cl") or []:
                if not classifier.get("h"):
                    errors.append(f"{hanzi}: classifier missing its Chinese form")
                classifiers += 1
            senses += len(meanings or [])

    for word in ("按键", "爱心", "安眠药", "坝"):
        entry = next((item for item in data if item.get("h") == word), None)
        if not entry or not entry.get("r"):
            errors.append(f"Missing curated entry: {word}")

    if errors:
        print("\n".join(errors[:100]))
        raise SystemExit(f"FAILED: {len(errors)} problem(s)")
    print(f"PASS: {len(data):,} entries; {readings:,} readings; {senses:,} sense fragments; {classifiers:,} classifier links.")
    print(f"Entries with multiple readings: {multi_reading:,}. Original source gloss field 'e' is preserved.")

if __name__ == "__main__":
    main()
