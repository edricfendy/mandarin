"""Build the app vocabulary using structured CC-CEDICT meanings and existing HSK metadata."""
import csv
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_SRC = ROOT / "hsk_all_by_length.csv"
DICT_SRC = ROOT / "complete-hsk-vocabulary.json"
DST_DIR = ROOT / "data"
DST = DST_DIR / "vocab.json"


def normalize_pinyin(text):
    if not text:
        return ""
    normalized = unicodedata.normalize("NFD", text.lower())
    without_tones = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    clean = re.sub(r"[^a-z0-9 ]+", " ", without_tones)
    return re.sub(r"\s+", " ", clean).strip()


def parse_official_hsk(levels_text):
    matches = re.findall(r"(?:newest|new|old)-(\d+)", levels_text or "")
    return min((int(match) for match in matches), default=None)


def unique(values):
    result, seen = [], set()
    for value in values:
        value = str(value or "").strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def build_readings(entry, classifier_pinyin):
    grouped = {}
    for form in entry.get("forms", []):
        pinyin = str((form.get("transcriptions") or {}).get("pinyin") or "").strip()
        if not pinyin:
            raise ValueError(f"Missing pinyin for {entry.get('simplified')!r}")
        group = grouped.setdefault(pinyin, {"p": pinyin, "t": [], "m": [], "cl": []})
        traditional = form.get("traditional")
        group["t"].extend(traditional if isinstance(traditional, list) else [traditional])
        for meaning in form.get("meanings") or []:
            group["m"].extend(part.strip() for part in re.split(r"[;；]", str(meaning)) if part.strip())
        group["cl"].extend(form.get("classifiers") or [])

    readings = []
    for group in grouped.values():
        readings.append({
            "p": group["p"],
            "t": unique(group["t"]),
            "m": unique(group["m"]),
            "cl": [
                {"h": classifier, "p": classifier_pinyin.get(classifier, "")}
                for classifier in unique(group["cl"])
            ],
        })
    if not readings:
        raise ValueError(f"No pronunciation forms for {entry.get('simplified')!r}")
    return readings


def flatten_readings(readings):
    parts = []
    for reading in readings:
        meanings = "; ".join(reading["m"])
        if len(readings) > 1:
            parts.append(f"{reading['p']}: {meanings}")
        elif meanings:
            parts.append(meanings)
    classifiers = unique(
        classifier["h"] for reading in readings for classifier in reading["cl"]
    )
    result = " | ".join(parts)
    if classifiers:
        result += ("; " if result else "") + "CL:" + ",".join(classifiers)
    return result


def main():
    for source in (CSV_SRC, DICT_SRC):
        if not source.exists():
            raise FileNotFoundError(f"Missing required source: {source}")

    with CSV_SRC.open(encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    with DICT_SRC.open(encoding="utf-8") as handle:
        dictionary_entries = json.load(handle)

    metadata_by_word = {}
    for row in csv_rows:
        hanzi = (row.get("hanzi_simplified") or "").strip()
        if hanzi:
            if hanzi in metadata_by_word:
                raise ValueError(f"Duplicate HSK metadata row for {hanzi!r}")
            metadata_by_word[hanzi] = row

    dictionary_by_word = {}
    for entry in dictionary_entries:
        hanzi = (entry.get("simplified") or "").strip()
        if hanzi:
            if hanzi in dictionary_by_word:
                raise ValueError(f"Duplicate dictionary entry for {hanzi!r}")
            dictionary_by_word[hanzi] = entry

    missing_dictionary = sorted(set(metadata_by_word) - set(dictionary_by_word))
    missing_metadata = sorted(set(dictionary_by_word) - set(metadata_by_word))
    if missing_dictionary or missing_metadata:
        raise ValueError(
            "Vocabulary coverage mismatch. "
            f"Missing dictionary entries: {len(missing_dictionary)}; "
            f"missing HSK metadata entries: {len(missing_metadata)}."
        )

    classifier_pinyin = {}
    for entry in dictionary_entries:
        forms = entry.get("forms") or []
        if entry.get("simplified") and forms:
            classifier_pinyin[entry["simplified"]] = str(
                (forms[0].get("transcriptions") or {}).get("pinyin") or ""
            )

    rows = [metadata_by_word[entry["simplified"].strip()] for entry in dictionary_entries]
    frequency_ranks = []
    for row in rows:
        try:
            frequency_ranks.append(float(row.get("frequency_rank", "")))
        except (ValueError, TypeError):
            frequency_ranks.append(None)

    max_frequency = max((rank for rank in frequency_ranks if rank is not None), default=999999)
    frequency_ranks = [
        rank if rank is not None else max_frequency + 100000
        for rank in frequency_ranks
    ]
    ranked = sorted(range(len(rows)), key=lambda index: frequency_ranks[index])
    proficiency = [0] * len(rows)
    for rank_position, original_index in enumerate(ranked):
        proficiency[original_index] = min(int(rank_position * 10 / len(rows)) + 1, 10)

    output = []
    for index, entry in enumerate(dictionary_entries):
        hanzi = (entry.get("simplified") or "").strip()
        row = metadata_by_word[hanzi]
        readings = build_readings(entry, classifier_pinyin)
        pinyin = " / ".join(unique(reading["p"] for reading in readings))
        try:
            char_count = int(row.get("character_count", 0))
        except (ValueError, TypeError):
            char_count = len(hanzi)
        hsk = parse_official_hsk(row.get("hsk_levels", ""))
        example_zh = (row.get("example_zh") or "").strip()
        example_en = (row.get("example_en") or "").strip()
        length_label = "1 char" if char_count == 1 else f"{char_count} chars" if char_count <= 3 else "4+ chars"
        output.append({
            "h": hanzi, "p": pinyin, "e": flatten_readings(readings), "r": readings,
            "pos": entry.get("pos") or [], "c": char_count,
            "f": round(frequency_ranks[index]), "l": hsk,
            "v": proficiency[index], "ll": length_label,
            "pk": normalize_pinyin(pinyin), "xz": example_zh, "xe": example_en,
        })

    DST_DIR.mkdir(exist_ok=True)
    with DST.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"Wrote {len(output):,} entries to {DST}")
    print("Dictionary meanings/readings/classifiers: complete-hsk-vocabulary.json")
    print("HSK/frequency/proficiency/examples: hsk_all_by_length.csv")


if __name__ == "__main__":
    main()
