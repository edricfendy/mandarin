"""Build structured learner-facing readings without overwriting source meanings.

The existing data/vocab.json "e" field is the retained English source gloss.
This script parses it into pronunciation-specific "r" groups and separates
classifiers. It intentionally does not regenerate or replace English glosses
from CSV or from a second dictionary snapshot.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOCAB = ROOT / "data" / "vocab.json"
SOURCE = ROOT / "complete-hsk-vocabulary.json"

CURATED = {
    "按键": [{
        "p": "àn jiàn", "t": ["按鍵"],
        "m": [
            "Noun: a key or button on a device",
            "Noun: a keystroke (one press of a keyboard key)",
            "Verb: to press a key or button"
        ],
        "cl": [{"h": "个", "p": "gè"}]
    }],
    "爱心": [{
        "p": "ài xīn", "t": ["愛心"],
        "m": [
            "Noun: compassion — a caring concern for others",
            "Usage: describes charitable activities, for example 爱心义卖 (charity bazaar)",
            "Symbol: a heart symbol (♥)"
        ],
        "cl": [{"h": "片", "p": "piàn", "note": "used in 一片爱心"}]
    }],
    "安眠药": [{
        "p": "ān mián yào", "t": ["安眠藥"],
        "m": ["Noun: sleeping medication used to treat insomnia or other sleep disorders"],
        "cl": [{"h": "粒", "p": "lì", "note": "used for individual pill or tablet units"}]
    }],
    "坝": [{
        "p": "bà", "t": ["壩"],
        "m": [
            "Noun: a dam, dike or embankment",
            "Regional: a plain or flat area, especially in place names in Southwest China",
            "Dialectal: a sandbar or shoal"
        ],
        "cl": [{"h": "条", "p": "tiáo"}]
    }]
}

def unique(values):
    output, seen = [], set()
    for value in values:
        value = str(value or "").strip()
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output

def pinyin_number_to_tone(value):
    tones = {"a":"āáǎà", "e":"ēéěè", "i":"īíǐì", "o":"ōóǒò", "u":"ūúǔù", "ü":"ǖǘǚǜ"}
    def convert(match):
        syllable = match.group(1).lower().replace("v", "ü")
        tone = int(match.group(2))
        if tone == 5:
            return syllable
        if syllable.endswith(("ui", "iu")):
            index = next((i for i in range(len(syllable)-1, -1, -1) if syllable[i] in "aeiouü"), -1)
        else:
            index = syllable.find("a")
            if index < 0:
                index = syllable.find("e")
            if index < 0 and "ou" in syllable:
                index = syllable.find("o")
            if index < 0:
                index = next((i for i in range(len(syllable)-1, -1, -1) if syllable[i] in "aeiouü"), -1)
        if index < 0:
            return syllable
        marks = tones.get(syllable[index], "")
        return syllable[:index] + (marks[tone-1] if marks else syllable[index]) + syllable[index+1:]
    return re.sub(r"([a-züv]+)([1-5])", convert, str(value or ""), flags=re.I)

def parse_classifiers(value):
    output = []
    for part in str(value or "").split(","):
        chars = re.findall(r"[\u3400-\u9fff]+", part)
        if not chars:
            continue
        pinyin = re.search(r"\[([^\]]+)\]", part)
        output.append({
            "h": chars[-1],
            "p": pinyin_number_to_tone(pinyin.group(1)) if pinyin else ""
        })
    result, seen = [], set()
    for item in output:
        key = (item["h"], item["p"])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result

def source_metadata():
    if not SOURCE.exists():
        return {}
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    return {item.get("simplified"): item for item in raw if item.get("simplified")}

def parse_entry(item, metadata):
    if item.get("h") in CURATED:
        return CURATED[item["h"]]
    pinyins = [part.strip() for part in re.split(r"\s*/\s*", str(item.get("p") or "")) if part.strip()]
    raw = str(item.get("e") or "").strip()
    groups = []
    raw_groups = re.split(r"\s+\|\s+", raw) if raw else []
    for index, raw_group in enumerate(raw_groups):
        pinyin = pinyins[min(index, max(0, len(pinyins)-1))] if pinyins else ""
        body = raw_group.strip()
        prefix = re.match(r"^([^:]{1,24}):\s*(.*)$", body)
        if prefix and (not pinyins or prefix.group(1).strip().lower() in {p.lower() for p in pinyins}):
            pinyin, body = prefix.group(1).strip(), prefix.group(2)
        classifiers = []
        def remove_classifier(match):
            classifiers.extend(parse_classifiers(match.group(1)))
            return ""
        body = re.sub(r"\s*(?:;\s*)?\(?CL:\s*([^;)]+)\)?", remove_classifier, body, flags=re.I).strip()
        meanings = unique(re.split(r"[;；]", body))
        groups.append({"p": pinyin, "t": [], "m": meanings, "cl": classifiers})

    if not groups and raw:
        groups.append({"p": pinyins[0] if pinyins else "", "t": [], "m": [raw], "cl": []})
    if len(pinyins) > len(groups):
        for pinyin in pinyins[len(groups):]:
            groups.append({"p": pinyin, "t": [], "m": [], "cl": []})

    entry = metadata.get(item.get("h"), {})
    forms = entry.get("forms") or []
    for group in groups:
        form = next(
            (form for form in forms
             if str((form.get("transcriptions") or {}).get("pinyin") or "").strip().lower()
             == str(group["p"]).strip().lower()),
            None
        )
        if form and form.get("traditional"):
            traditional = form["traditional"]
            group["t"] = unique(traditional if isinstance(traditional, list) else [traditional])
    return groups

def main():
    if not VOCAB.exists():
        raise FileNotFoundError(VOCAB)
    data = json.loads(VOCAB.read_text(encoding="utf-8"))
    if len(data) != 11470:
        raise ValueError(f"Expected 11,470 entries, found {len(data):,}")
    metadata = source_metadata()
    seen = set()
    for item in data:
        hanzi = item.get("h")
        if not hanzi or hanzi in seen:
            raise ValueError(f"Missing or duplicate headword: {hanzi!r}")
        seen.add(hanzi)
        source_entry = metadata.get(hanzi, {})
        item["r"] = parse_entry(item, metadata)
        if source_entry:
            item["pos"] = source_entry.get("pos") or []
    temporary = VOCAB.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(VOCAB)
    print(f"Structured {len(data):,} entries. Original English field 'e' was retained unchanged.")

if __name__ == "__main__":
    main()
