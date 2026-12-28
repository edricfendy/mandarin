# Dictionary data attribution

The vocabulary fields `p` (pinyin), `pk` (searchable pinyin) and `e` (English meanings) in `data/vocab.json` are adapted from **CC-CEDICT**, the community-maintained Chinese-English dictionary published by MDBG.

- Source: https://www.mdbg.net/chinese/dictionary?page=cc-cedict
- Snapshot used: 25 December 2026 (125,660 dictionary entries)
- License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- License text: https://creativecommons.org/licenses/by-sa/4.0/

The adapted fields have been reorganised for the app: common lowercase lexical readings are prioritised, multiple pronunciations are retained and labelled separately, and definitions are grouped under the matching pronunciation. The original app's proficiency, HSK, frequency and example fields are not sourced from CC-CEDICT.

The adapted dictionary fields are distributed under CC BY-SA 4.0. Credit belongs to MDBG, the CC-CEDICT editors and contributors, and the original CEDICT project created by Paul Andrew Denisowski.

## Example sentences

`data/examples.json` contains Chinese-English sentence pairs from the **Tatoeba Project** and its contributors.

- Source: https://tatoeba.org/
- Obtained through the npm package `tatoeba-sentence-pairs-in-mandarin-chinese-english`, version 0.20260520.0
- License: Creative Commons Attribution 2.0 France (CC BY 2.0 FR)
- License text: https://creativecommons.org/licenses/by/2.0/fr/

Changes made: traditional characters were converted to simplified, sentences were filtered and grouped by vocabulary word (see `scripts/build-examples.py`).
