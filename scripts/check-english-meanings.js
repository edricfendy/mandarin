"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");

global.window = global;
require(path.join(__dirname, "..", "english-meanings.js"));

const vocabulary = require(path.join(__dirname, "..", "data", "vocab.json"));
assert.ok(global.MandarinEnglish, "English meaning resolver should be available");

global.MandarinEnglish.prepare(vocabulary);

const byHanzi = new Map(vocabulary.map((item) => [item.h, item]));
const reviewedExamples = {
  "好": ["hǎo", "good; well; fine; okay"],
  "和": ["hé", "and; with; together"],
  "要": ["yào", "to want; to need; have to; will"],
  "说": ["shuō", "to speak; to say; to tell; to explain"],
  "都": ["dōu", "all; both; entirely"],
  "看": ["kàn", "to see; to look at; to watch; to read"],
  "吗": ["ma", "question particle"],
  "行": ["xíng", "to walk; to go; to do; capable; okay; all right"],
  "转": ["zhuǎn", "to turn; to change direction; to transfer"],
  "派": ["pài", "to send; to assign; to appoint; group; faction"],
  "把": ["bǎ", "to hold; to take; object marker used to introduce the object before the verb"],
  "看到": ["kàn dào", "to see; to catch sight of"],
  "见到": ["jiàn dào", "to see; to meet"],
  "体检": ["tǐ jiǎn", "medical check-up; physical examination"],
  "按键": ["àn jiàn", "button or key (on a device); keystroke; to press a button"],
};

for (const [hanzi, [pinyin, meaning]] of Object.entries(reviewedExamples)) {
  const item = byHanzi.get(hanzi);
  assert.ok(item, `Expected vocabulary item: ${hanzi}`);
  assert.equal(item.learnerPinyin, pinyin, `Unexpected primary pinyin for ${hanzi}`);
  assert.equal(item.learnerMeaning, meaning, `Unexpected learner meaning for ${hanzi}`);
}

const missing = vocabulary.filter((item) => !item.learnerMeaning || !item.learnerPinyin);
assert.equal(missing.length, 0, "Every vocabulary entry must have a learner meaning and primary pinyin");

const overlong = vocabulary.filter((item) => item.learnerMeaning.length > 115);
assert.equal(overlong.length, 0, "Learner meanings should remain concise");

const embeddedHanzi = vocabulary.filter((item) => /[\u3400-\u9fff]/.test(item.learnerMeaning));
assert.equal(embeddedHanzi.length, 0, "English learner meanings should not contain Hanzi");

const classifierLabels = vocabulary.filter((item) =>
  /\bCL\s*:/i.test(item.learnerMeaning) ||
  /\bCL\s*:/i.test(global.MandarinEnglish.dictionaryMeaning(item))
);
assert.equal(classifierLabels.length, 0, "Learner meanings and full dictionary references should not contain classifier labels");

const classifierEntry = byHanzi.get("按键");
assert.equal(
  global.MandarinEnglish.dictionaryMeaning(classifierEntry),
  "button or key (on a device); keystroke; to press a button",
  "Dictionary reference should remove CL metadata while retaining later English senses"
);

console.log(`English meanings verified for ${vocabulary.length.toLocaleString()} vocabulary entries.`);
