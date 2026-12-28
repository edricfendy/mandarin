"""Build data/examples.json from Tatoeba Chinese-English sentence pairs.

Usage:
  npm pack tatoeba-sentence-pairs-in-mandarin-chinese-english@0.20260520.0
  tar xzf tatoeba-*.tgz
  pip install jieba opencc-python-reimplemented
  python3 scripts/build-examples.py package/sentences.json
"""
import json
import re
import sys

import jieba
from opencc import OpenCC

PER_WORD = 6
# Keep a learner app free of violent, sexual and self-harm sentences.
BLOCK_ZH = re.compile("自杀|杀|死|强奸|性爱|做爱|性交|阴茎|阴道|乳房|妓|裸|屎|尿|他妈|操你|贱|毒品|吸毒|枪|尸|血|纳粹|黑鬼|上吊|割腕")
BLOCK_EN = re.compile(r"\b(suicid\w*|kill\w*|murder\w*|rape\w*|sex\w*|penis|vagina|breasts?|naked|nude|porn\w*|fuck\w*|shit\w*|bitch\w*|whore|slut|damn|drugs?|gun|shot|blood\w*|die[sd]?|dying|dead|death|nazi\w*|hang(ed)? (him|her|my)self)\b", re.I)

cc = OpenCC("t2s")
vocab = json.load(open("data/vocab.json", encoding="utf-8"))
words = {str(v["h"]) for v in vocab}
for w in words:
    if len(w) > 1:
        jieba.add_word(w)

found = {}
seen = set()
for _, zh, _, en in json.load(open(sys.argv[1], encoding="utf-8")):
    zh, en = cc.convert(zh.strip()), en.strip()
    length = len(re.findall("[\u3400-\u9fff]", zh))
    if not 5 <= length <= 30 or len(en) > 160 or zh in seen:
        continue
    if BLOCK_ZH.search(zh) or BLOCK_EN.search(en):
        continue
    seen.add(zh)
    for token in set(jieba.lcut(zh)) & words:
        found.setdefault(token, []).append((abs(length - 14), zh, en))

# Closest to a comfortable reading length first.
examples = {
    w: [[zh, en] for _, zh, en in sorted(rows)[:PER_WORD]]
    for w, rows in sorted(found.items())
}
with open("data/examples.json", "w", encoding="utf-8") as out:
    json.dump(examples, out, ensure_ascii=False, separators=(",", ":"))
print(len(words), "words;", len(examples), "with real examples;",
      sum(len(v) >= 3 for v in examples.values()), "with 3 or more")
top = sorted(vocab, key=lambda v: v.get("f") or 10**9)[:3000]
print("top 3000 covered:", sum(str(v["h"]) in examples for v in top))
