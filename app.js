const DATA_URL = "data/vocab.json";
const PAGE_SIZE = 100;

function dictionaryMeaningHTML(item, options) {
  if (window.MandarinDictionary && typeof window.MandarinDictionary.render === "function") return window.MandarinDictionary.render(item, options || {});
  return escapeHtml(item && item.e || "Meaning not available");
}
function dictionaryMeaningText(item) {
  if (window.MandarinDictionary && typeof window.MandarinDictionary.text === "function") return window.MandarinDictionary.text(item);
  return String(item && item.e || "Meaning not available");
}

const state = {
  vocab: [],
  filtered: [],
  page: 1,
  shuffleSeed: 0,
  selectedLevels: new Set(Array.from({ length: 10 }, (_, i) => String(i + 1))),
  selectedHsk: new Set(["1", "2", "3", "4", "5", "6", "7", "na"]),
  selectedLengths: new Set(["1", "2", "3", "4+"]),
  cueIndex: 0,
  cueFlipped: false,
  cueStyleOffset: 0,
  exampleSeed: 0,
  sentenceWordMap: new Map(),
  sentenceWordsByFirst: new Map(),
  readings: [],
  hskTest: null,
  aiMessages: [
    {
      role: "assistant",
      content:
        "你好！我们用中文聊天。你写一句中文，我会自然地回答，也会帮你改正语法、用词和语气。\nNǐ hǎo! Wǒmen yòng Zhōngwén liáotiān. Nǐ xiě yí jù Zhōngwén, wǒ huì zìrán de huídá, yě huì bāng nǐ gǎizhèng yǔfǎ, yòngcí hé yǔqì.\nHello! We will chat in Chinese. Write one Chinese sentence, and I will answer naturally and help correct grammar, word choice, and tone.",
    },
  ],
  aiBusy: false,
  aiVoice: {
    recognition: null,
    listening: false,
    supported: false,
    baseText: "",
    finalText: "",
    interimText: "",
    hadError: false,
    stopRequested: false,
    restartTimer: null,
  },
};

const $ = (id) => document.getElementById(id);

const PRACTICE_STATS_KEY = "mandarin-quest-stats-v1";
const DEFAULT_PRACTICE_STATS = {
  xp: 0,
  answered: 0,
  correct: 0,
  streak: 0,
  bestStreak: 0,
  lastDay: "",
  sessions: 0,
  completed: 0,
  seenWords: [],
  missedWords: [],
};

function loadPracticeStats() {
  try {
    const saved = JSON.parse(localStorage.getItem(PRACTICE_STATS_KEY) || "{}");
    const stats = Object.assign({}, DEFAULT_PRACTICE_STATS, saved);
    stats.seenWords = Array.isArray(stats.seenWords) ? stats.seenWords.slice(-1500) : [];
    stats.missedWords = Array.isArray(stats.missedWords) ? stats.missedWords.slice(-300) : [];
    return stats;
  } catch {
    return Object.assign({}, DEFAULT_PRACTICE_STATS);
  }
}

function savePracticeStats() {
  try {
    state.practiceStats.seenWords = state.practiceStats.seenWords.slice(-1500);
    state.practiceStats.missedWords = state.practiceStats.missedWords.slice(-300);
    localStorage.setItem(PRACTICE_STATS_KEY, JSON.stringify(state.practiceStats));
  } catch {
    // Practice still works when browser storage is unavailable.
  }
}

state.practiceStats = loadPracticeStats();
state.practiceDeck = [];
state.practiceSource = [];
state.practiceIndex = 0;
state.practiceQuestion = null;
state.practiceAnswered = false;
state.practiceFinished = false;
state.practiceMode = "mixed";
state.practiceScore = 0;
state.practiceSessionAnswered = 0;
state.practiceXpStart = 0;
state.practiceCombo = 0;
state.practiceLastType = "";

function localDayString(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return y + "-" + m + "-" + d;
}

function shiftLocalDay(day, amount) {
  if (!day) return "";
  const date = new Date(day + "T12:00:00");
  date.setDate(date.getDate() + amount);
  return localDayString(date);
}

function updatePracticeStreak() {
  const stats = state.practiceStats;
  const today = localDayString(new Date());
  if (stats.lastDay === today) return;
  stats.streak = stats.lastDay === shiftLocalDay(today, -1) ? stats.streak + 1 : 1;
  stats.bestStreak = Math.max(stats.bestStreak || 0, stats.streak);
  stats.lastDay = today;
}

function renderPracticeStats() {
  const stats = state.practiceStats;
  const accuracy = stats.answered ? Math.round((stats.correct / stats.answered) * 100) : 0;
  const cards = [
    ["🔥", String(stats.streak || 0), "day streak"],
    ["✨", (stats.xp || 0).toLocaleString(), "total XP"],
    ["📚", (stats.seenWords || []).length.toLocaleString(), "words explored"],
    ["🎯", accuracy + "%", "overall accuracy"],
  ];
  $("practice-stats").innerHTML = cards.map(function (card) {
    return '<div class="quest-stat"><span class="quest-stat-icon">' + card[0] +
      '</span><div><strong>' + escapeHtml(card[1]) + '</strong><small>' +
      escapeHtml(card[2]) + '</small></div></div>';
  }).join("");
}

function shuffleList(items) {
  const result = items.slice();
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    const temp = result[i];
    result[i] = result[j];
    result[j] = temp;
  }
  return result;
}

function getPracticePool(level) {
  const seen = new Set();
  const all = state.vocab.filter(function (item) {
    if (!item || !item.h || !item.e || !String(item.e).trim()) return false;
    if (seen.has(item.h)) return false;
    seen.add(item.h);
    return true;
  });
  let pool = all;
  if (level === "beginner") {
    pool = all.filter(function (item) { return Number(item.v || 5) <= 3; });
  } else if (level === "intermediate") {
    pool = all.filter(function (item) {
      const value = Number(item.v || 5);
      return value >= 3 && value <= 7;
    });
  } else if (level === "advanced") {
    pool = all.filter(function (item) { return Number(item.v || 5) >= 6; });
  }
  return pool.length >= 20 ? pool : all;
}

function buildPracticeOptions(item, type, source) {
  const useMeaning = type === "meaning" || type === "listen";
  const correctLabel = useMeaning ? normalize(dictionaryMeaningText(item)) : item.h;
  const candidates = shuffleList(source.filter(function (candidate) {
    if (candidate.h === item.h) return false;
    const label = useMeaning ? normalize(dictionaryMeaningText(candidate)) : candidate.h;
    return label && label !== correctLabel;
  }));
  const usedLabels = new Set([correctLabel]);
  const options = [item];
  for (const candidate of candidates) {
    const label = useMeaning ? normalize(dictionaryMeaningText(candidate)) : candidate.h;
    if (!label || usedLabels.has(label)) continue;
    usedLabels.add(label);
    options.push(candidate);
    if (options.length === 4) break;
  }
  return shuffleList(options);
}

function choosePracticeType(item) {
  const selected = $("practice-mode").value;
  if (selected !== "mixed" && selected !== "review") {
    if (selected === "cloze" && !(item.xz && String(item.xz).includes(item.h))) return "meaning";
    return selected;
  }
  let types = ["meaning", "hanzi", "typing", "listen", "cloze"];
  if (!(item.xz && String(item.xz).includes(item.h))) types = types.filter(function (type) { return type !== "cloze"; });
  if (types.length > 1) types = types.filter(function (type) { return type !== state.practiceLastType; });
  return types[Math.floor(Math.random() * types.length)] || "meaning";
}

function startPracticeQuest() {
  if (!state.vocab.length) return;
  const level = $("practice-level").value;
  const count = Number($("practice-count").value || 10);
  const all = getPracticePool(level);
  const mode = $("practice-mode").value;
  let focusPool = all;

  if (mode === "review") {
    const missedSet = new Set(state.practiceStats.missedWords);
    const missed = all.filter(function (item) { return missedSet.has(item.h); });
    if (missed.length) focusPool = missed;
  }

  const seenSet = new Set(state.practiceStats.seenWords);
  const newWords = shuffleList(focusPool.filter(function (item) { return !seenSet.has(item.h); }));
  const familiarWords = shuffleList(focusPool.filter(function (item) { return seenSet.has(item.h); }));
  const orderedPool = newWords.concat(familiarWords);
  state.practiceDeck = orderedPool.slice(0, Math.min(count, orderedPool.length));
  if (!state.practiceDeck.length) state.practiceDeck = shuffleList(all).slice(0, count);
  state.practiceSource = all;
  state.practiceIndex = 0;
  state.practiceScore = 0;
  state.practiceSessionAnswered = 0;
  state.practiceXpStart = state.practiceStats.xp || 0;
  state.practiceCombo = 0;
  state.practiceLastType = "";
  state.practiceAnswered = false;
  state.practiceFinished = false;
  state.practiceMode = mode === "review" ? "mixed" : mode;
  state.practiceStats.sessions = (state.practiceStats.sessions || 0) + 1;
  savePracticeStats();
  renderPracticeStats();
  renderPracticeQuestion();
}

function practiceOptionMarkup(item, type) {
  const useMeaning = type === "meaning" || type === "listen";
  const label = useMeaning
    ? '<div class="practice-option-meaning">' + dictionaryMeaningHTML(item, { compact: true }) + '</div>'
    : '<span class="practice-option-hanzi">' + escapeHtml(item.h) + '</span><small>' + escapeHtml(item.p || "") + '</small>';
  return '<button type="button" class="practice-option" data-practice-answer="' +
    escapeHtml(item.h) + '">' + label + '</button>';
}

function renderPracticeQuestion() {
  if (state.practiceIndex >= state.practiceDeck.length) {
    finishPracticeQuest();
    return;
  }

  const item = state.practiceDeck[state.practiceIndex];
  const type = choosePracticeType(item);
  state.practiceLastType = type;
  const question = {
    item: item,
    type: type,
    options: type === "typing" ? [] : buildPracticeOptions(item, type, state.practiceSource),
  };
  state.practiceQuestion = question;
  state.practiceAnswered = false;

  let label = "MEANING MATCH";
  let title = "What does this mean?";
  let prompt = '<div class="practice-prompt-hanzi">' + escapeHtml(item.h) + '</div><div class="practice-prompt-pinyin">' + escapeHtml(item.p || "") + '</div>';
  let audio = "";
  let typing = "";
  if (type === "hanzi") {
    label = "ENGLISH → MANDARIN";
    title = "How would you say this in Chinese?";
    prompt = '<div class="practice-prompt-english">' + dictionaryMeaningHTML(item, { compact: true }) + '</div><div class="practice-prompt-note">Choose the matching characters.</div>';
  } else if (type === "typing") {
    label = "YOUR TURN TO TYPE";
    title = "Write the Mandarin word";
    prompt = '<div class="practice-prompt-english">' + dictionaryMeaningHTML(item, { compact: true }) + '</div><div class="practice-prompt-note">Type Hanzi or pinyin with or without tone marks.</div>';
    typing = '<form id="practice-answer-form" class="practice-answer-form"><input id="practice-typed-answer" class="practice-typed-answer" type="text" autocomplete="off" placeholder="Type 中文 or pinyin…" aria-label="Your Mandarin answer" required><button type="submit" class="btn btn-primary">Check answer</button></form>';
  } else if (type === "listen") {
    label = "LISTEN & CHOOSE";
    title = "What did you hear?";
    prompt = '<div class="practice-audio-prompt"><span aria-hidden="true">🎧</span><span>Listen to the Mandarin, then choose its meaning.</span></div>';
    audio = '<button type="button" id="practice-play-audio" class="btn btn-secondary practice-audio-btn">🔊 Play Mandarin</button><span id="practice-audio-status" class="practice-audio-status"></span>';
  } else if (type === "cloze") {
    label = "USE THE CONTEXT";
    title = "Complete the example sentence";
    const clozePair = getVariedExamplePair(item, state.exampleSeed + state.practiceIndex);
    prompt = '<div class="practice-cloze-sentence">' + escapeHtml(makeSentenceCloze(clozePair[0], item.h)) + '</div><div class="practice-prompt-note">Choose the word that fits the blank.</div>';
  }

  const progress = Math.round((state.practiceIndex / state.practiceDeck.length) * 100);
  const useMeaning = type === "meaning" || type === "listen";
  const options = question.options.map(function (option) {
    return practiceOptionMarkup(option, useMeaning ? "meaning" : type);
  }).join("");
  const modeName = {
    meaning: "Chinese → English",
    hanzi: "English → Chinese",
    typing: "Typing challenge",
    listen: "Listening challenge",
    cloze: "Sentence challenge",
  }[type] || "Practice";

  $("practice-game").innerHTML =
    '<div class="practice-progress-top"><span>QUESTION ' + (state.practiceIndex + 1) + ' OF ' + state.practiceDeck.length +
    '</span><span>🔥 ' + (state.practiceStats.streak || 0) + ' day streak</span></div>' +
    '<div class="practice-progress-track"><span style="width:' + progress + '%"></span></div>' +
    '<div class="practice-question-card">' +
      '<div class="practice-question-meta"><span class="practice-mode-tag">' + label + '</span><span class="practice-mode-name">' + modeName + '</span></div>' +
      '<h3>' + title + '</h3>' +
      '<div class="practice-prompt">' + prompt + '</div>' +
      audio +
      (type === "typing" ? typing : '<div class="practice-options">' + options + '</div>') +
      '<div id="practice-feedback" class="practice-feedback" hidden></div>' +
      '<div class="practice-question-footer"><span>One word at a time. You’re doing fine.</span><button type="button" id="practice-skip" class="practice-skip">Skip for now →</button></div>' +
    '</div>';

  $("practice-game").querySelectorAll("[data-practice-answer]").forEach(function (button) {
    button.addEventListener("click", function () { submitPracticeAnswer(button.dataset.practiceAnswer); });
  });
  const answerForm = $("practice-answer-form");
  if (answerForm) {
    answerForm.addEventListener("submit", function (event) {
      event.preventDefault();
      const input = $("practice-typed-answer");
      if (input && input.value.trim()) submitPracticeAnswer(input.value);
    });
  }
  const playButton = $("practice-play-audio");
  if (playButton) playButton.addEventListener("click", function () {
    const status = $("practice-audio-status");
    if (!("speechSynthesis" in window)) {
      status.textContent = "Audio is not available in this browser.";
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(item.h);
    utterance.lang = "zh-CN";
    utterance.rate = 0.78;
    window.speechSynthesis.speak(utterance);
    status.textContent = "Listen closely to the tones.";
  });
  $("practice-skip").addEventListener("click", function () {
    state.practiceIndex += 1;
    renderPracticeQuestion();
  });
}

function submitPracticeAnswer(answer) {
  if (!state.practiceQuestion || state.practiceAnswered) return;
  const item = state.practiceQuestion.item;
  const typed = normalize(answer);
  const typedPinyin = typed.replace(/\s/g, "");
  const pinyinOptions = [item.p, item.pk].filter(Boolean).flatMap(function (value) {
    return String(value).split(/\s*\/\s*/).map(function (part) {
      return normalize(part).replace(/\s/g, "");
    });
  });
  const correct = normalize(item.h) === typed || pinyinOptions.includes(typedPinyin);
  completePracticeAnswer(correct, answer);
}
function completePracticeAnswer(correct, selectedAnswer) {
  if (state.practiceAnswered || !state.practiceQuestion) return;
  state.practiceAnswered = true;
  const question = state.practiceQuestion;
  const item = question.item;
  const stats = state.practiceStats;
  updatePracticeStreak();
  stats.answered += 1;
  state.practiceSessionAnswered += 1;
  let earned = 2;
  if (correct) {
    state.practiceScore += 1;
    stats.correct += 1;
    state.practiceCombo += 1;
    earned = 10 + Math.min(5, (state.practiceCombo - 1) * 2);
    stats.missedWords = stats.missedWords.filter(function (word) { return word !== item.h; });
  } else {
    state.practiceCombo = 0;
    if (!stats.missedWords.includes(item.h)) stats.missedWords.push(item.h);
  }
  stats.xp = (stats.xp || 0) + earned;
  if (!stats.seenWords.includes(item.h)) stats.seenWords.push(item.h);
  savePracticeStats();
  renderPracticeStats();

  const feedback = $("practice-feedback");
  const practiceExamplePair = getVariedExamplePair(item, state.exampleSeed + state.practiceIndex);
  const example = practiceExamplePair[0]
    ? '<div class="practice-feedback-example"><strong>In context</strong>' + interactiveSentenceMarkup(practiceExamplePair[0]) +
      '<div class="practice-example-en">' + escapeHtml(practiceExamplePair[1] || "") + '</div></div>'
    : "";
  feedback.hidden = false;
  feedback.className = "practice-feedback " + (correct ? "is-correct" : "is-incorrect");
  feedback.innerHTML =
    '<div class="practice-feedback-heading"><strong>' + (correct ? "太棒了！You got it!" : "Good effort — this is how it sticks.") +
    '</strong><span>+' + earned + ' XP</span></div>' +
    '<div class="practice-correct-answer"><span class="practice-answer-hanzi">' + escapeHtml(item.h) +
    '</span><span class="practice-answer-pinyin">' + escapeHtml(item.p || "") +
    '</span><div class="practice-answer-meaning">' + dictionaryMeaningHTML(item) + '</div></div>' +
    (correct ? '<p>Nice work. Keep the momentum going!</p>' : '<p>No stress—seeing the answer now helps you remember it next time.</p>') +
    example +
    '<button type="button" id="practice-next" class="btn btn-primary">' +
    (state.practiceIndex === state.practiceDeck.length - 1 ? "Finish quest ✓" : "Next question →") + '</button>';

  $("practice-game").querySelectorAll("[data-practice-answer]").forEach(function (button) {
    button.disabled = true;
    if (button.dataset.practiceAnswer === item.h) button.classList.add("is-correct");
    if (!correct && button.dataset.practiceAnswer === selectedAnswer) button.classList.add("is-wrong");
  });
  if (question.type === "typing") {
    const input = $("practice-typed-answer");
    if (input) input.disabled = true;
    const form = $("practice-answer-form");
    if (form) form.querySelector("button").disabled = true;
  } else {
  }
  $("practice-next").addEventListener("click", function () {
    state.practiceIndex += 1;
    renderPracticeQuestion();
  });
}

function finishPracticeQuest() {
  if (state.practiceFinished) return;
  state.practiceFinished = true;
  const stats = state.practiceStats;
  stats.completed = (stats.completed || 0) + 1;
  savePracticeStats();
  renderPracticeStats();
  const total = state.practiceDeck.length;
  const accuracy = state.practiceSessionAnswered
    ? Math.round((state.practiceScore / state.practiceSessionAnswered) * 100)
    : 0;
  const xpEarned = (stats.xp || 0) - state.practiceXpStart;
  let message = accuracy >= 80 ? "你做得很好！You’re building real momentum." :
    accuracy >= 50 ? "Good progress. A little review will make it stronger." :
    "Showing up is a win. Try the tricky words again when you’re ready.";
  $("practice-game").innerHTML =
    '<div class="practice-summary-card"><div class="practice-summary-emoji">' + (accuracy >= 80 ? "🏆" : accuracy >= 50 ? "🌟" : "🌱") +
    '</div><div class="practice-mode-tag">QUEST COMPLETE</div><h3>You showed up. That counts.</h3><p>' + message + '</p>' +
    '<div class="practice-summary-stats"><div><strong>' + state.practiceScore + '/' + total + '</strong><small>correct</small></div>' +
    '<div><strong>' + accuracy + '%</strong><small>accuracy</small></div>' +
    '<div><strong>+' + xpEarned + '</strong><small>XP earned</small></div></div>' +
    '<div class="practice-summary-actions"><button type="button" id="practice-again" class="btn btn-primary">Another round ↗</button>' +
    '<button type="button" id="practice-review" class="btn btn-secondary">Review tricky words 🔁</button></div></div>';
  $("practice-again").addEventListener("click", startPracticeQuest);
  $("practice-review").addEventListener("click", function () {
    $("practice-mode").value = "review";
    startPracticeQuest();
  });
}


function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function normalize(text) {
  return String(text ?? "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9\u4e00-\u9fff]+/g, " ")
    .trim();
}

function lengthKey(item) {
  if (item.c >= 4) return "4+";
  return String(item.c || 1);
}

function hskKey(item) {
  return item.l == null ? "na" : String(item.l);
}

function seededValue(text, seed) {
  let h = seed || 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function choice(items, seed) {
  if (!items.length) return null;
  return items[seededValue(String(seed), seed) % items.length];
}


const EXAMPLE_BANK = {
  "啊": [["啊，原来你也在这里！", "Oh, so you're here too!"], ["你明天也来啊？", "You're coming tomorrow too, right?"], ["啊，我终于明白你的意思了。", "Ah, now I finally understand what you mean."]],
  "的": [["这是我昨天买的书。", "This is the book I bought yesterday."], ["门口那个穿蓝色衣服的人是我的朋友。", "The person in blue by the door is my friend."], ["我喜欢你做的这道菜。", "I like this dish that you made."]],
  "了": [["我吃完饭了，我们走吧。", "I've finished eating; let's go."], ["雨停了，我们可以出门了。", "The rain has stopped, so we can go out now."], ["他已经到家了，你不用担心。", "He's already home, so you don't need to worry."]],
  "吗": [["你今天有空吗？", "Are you free today?"], ["这家店可以刷卡吗？", "Can I pay by card at this shop?"], ["你看过这部电影吗？", "Have you seen this movie?"]],
  "呢": [["我很好，你呢？", "I'm doing well. How about you?"], ["我的钥匙呢？刚才还放在桌上。", "Where are my keys? I just left them on the table."], ["你在找什么呢？", "What are you looking for?"]],
  "是": [["她是我的新同事。", "She is my new colleague."], ["今天是星期五，我们去吃点好的吧。", "It's Friday today, so let's go out for something nice."], ["这不是我要找的地址。", "This isn't the address I'm looking for."]],
  "我": [["我每天坐公交车上班。", "I take the bus to work every day."], ["我把会议时间记在手机里了。", "I saved the meeting time on my phone."], ["如果你需要帮忙，我可以过来。", "I can come over if you need help."]],
  "你": [["你想喝点什么？", "What would you like to drink?"], ["你怎么这么早就到了？", "How did you get here so early?"], ["这件事你怎么看？", "What do you think about this?"]],
  "他": [["他周末常去公园跑步。", "He often goes running in the park on weekends."], ["我昨天给他发了消息，但他还没回复。", "I messaged him yesterday, but he hasn't replied yet."], ["他比我更熟悉这座城市。", "He's more familiar with this city than I am."]],
  "她": [["她正在准备明天的考试。", "She's preparing for tomorrow's exam."], ["她下班以后喜欢去游泳。", "She likes to go swimming after work."], ["我觉得她的建议很实用。", "I think her advice is very practical."]],
  "它": [["这只猫很可爱，我想抱抱它。", "This cat is adorable, and I want to cuddle it."], ["这个杯子有点脏，先把它洗一下吧。", "This cup is a little dirty, so let's wash it first."], ["我找不到遥控器，你看到它了吗？", "I can't find the remote. Have you seen it?"]],
  "在": [["他们在家看电影。", "They're watching a movie at home."], ["我在地铁站等你，到了给我打电话。", "I'm waiting for you at the metro station. Call me when you arrive."], ["你的护照在抽屉里。", "Your passport is in the drawer."]],
  "有": [["冰箱里还有一些牛奶。", "There's still some milk in the fridge."], ["附近有一家不错的咖啡店。", "There's a good coffee shop nearby."], ["你今天有时间一起吃午饭吗？", "Do you have time to have lunch together today?"]],
  "不": [["我今天不想出门，想在家休息。", "I don't feel like going out today; I'd rather rest at home."], ["这条路不远，走过去就可以。", "It's not far; we can walk there."], ["别着急，问题没有你想的那么复杂。", "Don't worry; the problem isn't as complicated as you think."]],
  "很": [["这家餐厅的面条很好吃。", "The noodles at this restaurant are really good."], ["今天外面很冷，记得多穿一点。", "It's very cold outside today, so remember to dress warmly."], ["我很高兴你能来参加聚会。", "I'm really glad you could come to the party."]],
  "好": [["你准备好出发了吗？", "Are you ready to leave?"], ["这个主意听起来很好，我们试试吧。", "That sounds like a great idea. Let's try it."], ["好，我把地址发给你。", "Okay, I'll send you the address."]],
  "吃": [["我们晚上一起吃火锅吧。", "Let's have hot pot together tonight."], ["药最好饭后吃。", "It's best to take the medicine after a meal."], ["你吃过这家店的招牌菜吗？", "Have you tried this restaurant's signature dish?"]],
  "喝": [["运动以后记得多喝水。", "Remember to drink plenty of water after exercising."], ["我早上习惯喝一杯咖啡。", "I usually have a cup of coffee in the morning."], ["开车之前不要喝酒。", "Don't drink alcohol before driving."]],
  "去": [["我下班后去超市买水果。", "I'll go to the supermarket to buy fruit after work."], ["周末你想去哪儿玩？", "Where would you like to go this weekend?"], ["太晚了，我们明天再去吧。", "It's too late. Let's go tomorrow instead."]],
  "来": [["你明天能早点来吗？", "Can you come a little earlier tomorrow?"], ["听说这家店新出了甜点，我想来试试。", "I heard this shop has new desserts, so I want to come and try them."], ["他刚来公司，还不太认识大家。", "He just joined the company and doesn't know everyone very well yet."]],
  "看": [["周末我们去看一场电影吧。", "Let's go and see a movie this weekend."], ["请看一下邮件里的附件。", "Please take a look at the attachment in the email."], ["从这里可以看到整座城市。", "You can see the whole city from here."]],
  "说": [["有不明白的地方，请直接说出来。", "If anything is unclear, please say so directly."], ["她说周五之前会把报告发过来。", "She said she'd send the report over by Friday."], ["这件事说起来简单，做起来却不容易。", "It's easy to talk about this, but not so easy to do."]],
  "想": [["我想学做几道中国菜。", "I want to learn how to cook a few Chinese dishes."], ["你想先休息一下，还是继续走？", "Would you like to rest first or keep walking?"], ["想到小时候的旅行，我就忍不住笑了。", "I can't help smiling when I think about that childhood trip."]],
  "要": [["我想要一杯热茶，谢谢。", "I'd like a cup of hot tea, please."], ["出门前别忘了带钥匙。", "Don't forget to bring your keys before you leave."], ["如果你要改时间，请提前告诉我。", "Please let me know in advance if you need to change the time."]],
  "会": [["下个月我会去北京出差。", "I'll be going to Beijing on a business trip next month."], ["多练习几次，你就会越来越熟练。", "With a little more practice, you'll get better and better."], ["你会不会做这道菜？", "Do you know how to make this dish?"]],
  "学": [["学中文的时候，多开口很重要。", "When learning Chinese, it's important to speak up and practise."], ["我想跟你学一道简单的家常菜。", "I'd like to learn a simple home-style dish from you."], ["这次经历让我学到了很多。", "I learned a lot from this experience."]],
  "学习": [["我每天睡前学习半个小时。", "I study for half an hour before bed every day."], ["我们用游戏来学习新的词语。", "We use games to learn new vocabulary."], ["学习一门语言需要时间，也需要耐心。", "Learning a language takes time and patience."]],
  "人": [["今天商场里的人特别多。", "The shopping mall is especially crowded today."], ["她是一个很容易相处的人。", "She's an easy person to get along with."], ["每个人都有自己的生活节奏。", "Everyone has their own pace of life."]],
  "水": [["麻烦给我一杯温水，谢谢。", "Could I have a glass of warm water, please?"], ["天气太热了，记得带水。", "It's so hot; remember to bring some water."], ["这条河的水很清澈。", "The water in this river is very clear."]],
  "家": [["忙完这周，我们一起回家吧。", "Let's head home together once we're done with this week."], ["我家离公司只有十分钟的路程。", "My home is only ten minutes from the office."], ["这家餐厅的服务很周到。", "The service at this restaurant is excellent."]],
  "书": [["这本书很有意思，我两天就看完了。", "This book was so interesting that I finished it in two days."], ["我把书忘在会议室了。", "I left my book in the meeting room."], ["她喜欢在睡觉前读书。", "She likes to read before going to sleep."]],
  "买": [["我打算周末买一双运动鞋。", "I plan to buy a pair of trainers this weekend."], ["买东西之前，最好先比较一下价格。", "It's best to compare prices before buying something."], ["你可以帮我买一张回程车票吗？", "Could you help me buy a return ticket?"]],
  "做": [["今晚轮到我做饭了。", "It's my turn to cook tonight."], ["我们先把最重要的事情做完吧。", "Let's finish the most important task first."], ["她做事很认真，从来不马虎。", "She's very thorough and never does things carelessly."]],
  "请": [["请问，最近的地铁站怎么走？", "Excuse me, how do I get to the nearest metro station?"], ["请坐，我马上给你倒茶。", "Please have a seat. I'll pour you some tea."], ["他请同事们一起吃午饭。", "He treated his colleagues to lunch."]],
  "谢谢": [["谢谢你今天特意来帮我。", "Thank you for taking the time to help me today."], ["谢谢，这个建议真的很有用。", "Thanks, that advice is really useful."], ["我不知道该怎么说，只能一直说谢谢。", "I didn't know what else to say, so I just kept saying thank you."]],
  "今天": [["今天下班后，我想去健身房。", "I want to go to the gym after work today."], ["今天的会议比预期短。", "Today's meeting was shorter than expected."], ["今天要做的事情有点多，我们先列个清单吧。", "We have quite a lot to do today, so let's make a list first."]],
  "明天": [["明天如果不下雨，我们去爬山吧。", "If it doesn't rain tomorrow, let's go hiking."], ["我明天早上有个很早的会议。", "I have an early meeting tomorrow morning."], ["这份文件明天交也来得及。", "There's still time to submit this document tomorrow."]],
  "哪里": [["不好意思，请问洗手间在哪里？", "Excuse me, where is the restroom?"], ["你觉得哪里适合周末短途旅行？", "Where do you think would be good for a short weekend trip?"], ["我把门卡放哪里了？怎么找不到了。", "Where did I put my access card? I can't find it."]],
  "什么": [["你下班以后通常做什么？", "What do you usually do after work?"], ["冰箱里什么都没有，我们叫外卖吧。", "There's nothing in the fridge, so let's order delivery."], ["你觉得送什么礼物比较合适？", "What gift do you think would be appropriate?"]],
  "为什么": [["你为什么突然改变主意？", "Why did you suddenly change your mind?"], ["我终于明白你为什么不想去了。", "I finally understand why you don't want to go."], ["为什么不试试另外一种方法？", "Why not try another method?"]],
  "因为": [["因为路上堵车，我迟到了十分钟。", "I was ten minutes late because of traffic."], ["我选这家餐厅，因为这里的菜很新鲜。", "I chose this restaurant because the food here is fresh."], ["因为太累了，他一到家就睡着了。", "Because he was so tired, he fell asleep as soon as he got home."]],
  "所以": [["外面正在下雨，所以我们改在家吃饭。", "It's raining outside, so we'll eat at home instead."], ["我昨晚睡得很晚，所以今天有点困。", "I went to bed late last night, so I'm a little sleepy today."], ["公交车还没来，所以我们再等五分钟吧。", "The bus hasn't arrived yet, so let's wait another five minutes."]],
  "朋友": [["周末我约了几个朋友一起打球。", "I've arranged to play ball with a few friends this weekend."], ["老朋友见面，总有聊不完的话题。", "Old friends always have endless things to talk about when they meet."], ["她是我在大学认识的朋友。", "She's a friend I met at university."]],
  "工作": [["最近工作有点忙，但我很喜欢这个项目。", "Work has been a little busy lately, but I really like this project."], ["他下班后很少查看工作邮件。", "He rarely checks work emails after he finishes for the day."], ["找到适合自己的工作并不容易。", "It's not easy to find a job that's right for you."]],
  "时间": [["你有时间的话，我们一起喝杯咖啡。", "If you have time, let's have a coffee together."], ["时间过得真快，我们已经认识五年了。", "Time flies—we've known each other for five years already."], ["出发前请确认一下火车时间。", "Please double-check the train time before you leave."]],
  "手机": [["我的手机快没电了，可以借你的充一下吗？", "My phone is almost out of battery. Could I use yours to charge it?"], ["开会的时候，请把手机调成静音。", "Please put your phone on silent during the meeting."], ["我用手机查了一下附近的餐厅。", "I used my phone to look up nearby restaurants."]],
  "喜欢": [["我喜欢边喝咖啡边看书。", "I like reading while drinking coffee."], ["她很喜欢旅行，每年都会去一个新地方。", "She loves travelling and visits somewhere new every year."], ["你喜欢安静的咖啡馆，还是热闹的餐厅？", "Do you prefer quiet cafés or lively restaurants?"]],
  "累": [["今天走了两万步，我现在有点累。", "I've walked twenty thousand steps today, so I'm a little tired."], ["如果你累了，我们可以坐下来休息。", "If you're tired, we can sit down and rest."], ["连续开了三个小时的会，大家都累了。", "After three hours of meetings in a row, everyone was tired."]],
  "忙": [["我这周很忙，周五以后就轻松了。", "I'm busy this week, but things will ease up after Friday."], ["她忙着准备晚饭，没听见电话响。", "She was busy preparing dinner and didn't hear the phone ring."], ["最近你工作忙不忙？", "Have you been busy at work lately?"]],
  "现在": [["我现在不方便接电话，晚点回你。", "I can't take a call right now; I'll get back to you later."], ["我们现在出发，还赶得上最后一班车。", "If we leave now, we'll still catch the last bus."], ["现在网上订票很方便。", "Booking tickets online is very convenient nowadays."]],
  "可以": [["你可以把菜单给我看一下吗？", "Could you show me the menu, please?"], ["周六下午可以吗？", "Would Saturday afternoon work?"], ["这张票可以改签，但不能退款。", "This ticket can be changed, but it can't be refunded."]],
  "觉得": [["我觉得这家店的服务特别好。", "I think the service at this shop is especially good."], ["你觉得我们几点出发比较合适？", "What time do you think would be best for us to leave?"], ["刚开始我觉得很难，练习以后就好多了。", "I found it difficult at first, but it got much easier with practice."]],
  "需要": [["如果你需要帮忙，随时告诉我。", "Let me know any time you need help."], ["办理入住时需要出示护照。", "You need to show your passport when checking in."], ["这个计划还需要一点时间才能完成。", "This plan needs a little more time to be completed."]],
  "当然": [["当然可以！你想什么时候出发？", "Of course! When would you like to leave?"], ["这当然不是你一个人的责任。", "Of course, this isn't your responsibility alone."], ["他当然记得那次特别的旅行。", "Of course he remembers that special trip."]],
  "如果": [["如果你有空，我们今晚一起吃饭吧。", "If you're free, let's have dinner together tonight."], ["如果找不到地址，就打电话给我。", "Call me if you can't find the address."], ["如果明天放晴，我们就去海边走走。", "If it clears up tomorrow, we'll take a walk by the sea."]],
  "对不起": [["对不起，我把你的名字记错了。", "I'm sorry, I got your name wrong."], ["对不起，我来晚了，让你久等了。", "Sorry I'm late and kept you waiting."], ["对不起，这个位置已经有人坐了。", "Sorry, this seat is already taken."]],
  "没关系": [["没关系，下次早点告诉我就好。", "That's okay. Just let me know a little earlier next time."], ["没关系，我可以再解释一遍。", "No problem. I can explain it again."], ["听错了也没关系，继续练习就好。", "It's okay to mishear something; just keep practising."]]
};


const LONG_EXAMPLE_OVERRIDES = {
  "啊": [
    ["啊，原来你也在这里！我还以为你今天不来了呢。", "Oh, so you're here too! I thought you weren't coming today."],
    ["你明天也来啊？那我们可以一起吃午饭，顺便聊聊最近的工作。", "You're coming tomorrow too? We can have lunch together and catch up on work."],
    ["啊，我终于明白你的意思了，谢谢你刚才耐心地解释了这么多。", "Ah, I finally understand what you mean. Thanks for taking the time to explain it."]
  ],
  "吗": [
    ["你今天下班以后有空吗？我们可以找一家安静的咖啡店聊一聊。", "Are you free after work today? We could find a quiet café and have a chat."],
    ["这家店可以刷卡吗？如果不行，我就去附近的取款机取一些现金。", "Can I pay by card at this shop? If not, I'll get some cash from a nearby ATM."],
    ["你看过这部电影吗？我听朋友说结尾很出乎意料，所以一直很想看。", "Have you seen this movie? A friend said the ending is surprising, so I've really wanted to watch it."]
  ],
  "呢": [
    ["我最近还不错，每天都在练习中文，你呢？最近工作忙不忙？", "I've been doing well and practising Chinese every day. How about you? Have you been busy at work?"],
    ["我的钥匙呢？我明明刚才放在桌上了，现在怎么找不到了？", "Where are my keys? I clearly left them on the table just now, so why can't I find them?"],
    ["你在找什么呢？要不要我帮你一起看看，可能就在旁边。", "What are you looking for? Would you like me to help? It might be nearby."]
  ],
  "我": [
    ["我每天坐公交车去上班，路上会听一会儿中文播客练习听力。", "I take the bus to work every day and listen to a Chinese podcast to practise listening on the way."],
    ["我把会议时间和需要准备的资料都记在手机里了，免得明天忘记。", "I saved the meeting time and the materials I need on my phone so I won't forget tomorrow."],
    ["如果你需要帮忙，我下班以后可以过来，我们一起把事情处理好。", "If you need help, I can come over after work and we can sort things out together."]
  ],
  "你": [
    ["你明天如果有时间，可以陪我去一趟书店吗？我想买一本中文练习册。", "If you have time tomorrow, could you come with me to the bookstore? I want to buy a Chinese workbook."],
    ["你怎么这么早就到了？我以为我们约的是九点，还准备再等一会儿。", "How did you get here so early? I thought we were meeting at nine and was going to wait a little longer."],
    ["这件事你怎么看？我们可以先听听每个人的意见，再决定怎么做。", "What do you think about this? We can hear everyone's opinion first and then decide what to do."]
  ],
  "是": [
    ["她是我的新同事，今天刚加入我们团队，主要负责客户项目和沟通。", "She's my new colleague. She joined our team today and mainly handles client projects and communication."],
    ["今天是星期五，我们下班以后去吃点好的吧，顺便庆祝项目顺利完成。", "It's Friday today. Let's get something nice to eat after work and celebrate finishing the project."],
    ["这不是我要找的地址，我们先打电话确认一下，免得白跑一趟。", "This isn't the address I'm looking for. Let's call to confirm it so we don't make a wasted trip."]
  ],
  "有": [
    ["冰箱里还有一些牛奶和水果，早上来不及做早餐的话可以先吃这些。", "There's still some milk and fruit in the fridge. You can have those if there's no time to make breakfast."],
    ["附近有一家不错的咖啡店，环境很安静，适合坐下来工作或看书。", "There's a good café nearby. It's quiet and a nice place to work or read."],
    ["你今天有时间一起吃午饭吗？我正好想跟你讨论一下下周的安排。", "Do you have time to have lunch together today? I'd like to discuss next week's plans with you."]
  ],
  "好": [
    ["你准备好出发了吗？如果东西都带齐了，我们现在就可以下楼。", "Are you ready to leave? If you've got everything, we can go downstairs now."],
    ["这个主意听起来很好，我们先试着做一次，再看看有没有需要调整的地方。", "That sounds like a great idea. Let's try it once and see whether anything needs adjusting."],
    ["好，我把地址和集合时间发给你，到了附近以后我们再联系。", "Okay, I'll send you the address and meeting time. We'll get in touch when we're nearby."]
  ],
  "去": [
    ["我下班后打算去超市买水果和牛奶，回家以后再准备明天的早餐。", "I'm planning to go to the supermarket for fruit and milk after work, then prepare tomorrow's breakfast at home."],
    ["周末你想去哪儿玩？如果天气不错，我们可以去海边散步看日落。", "Where would you like to go this weekend? If the weather is nice, we could walk by the sea and watch the sunset."],
    ["时间已经不早了，我们明天再去吧，这样就不用一路赶时间了。", "It's already getting late. Let's go tomorrow so we won't have to rush the whole way."]
  ],
  "来": [
    ["你明天能早点来吗？我们想在会议开始以前先确认一下资料和设备。", "Can you come a little earlier tomorrow? We'd like to check the documents and equipment before the meeting starts."],
    ["听说这家店新出了几种甜点，我想来试试，看看有没有适合大家的口味。", "I heard this shop has several new desserts. I'd like to try them and see whether there's something everyone would enjoy."],
    ["他刚来公司，对流程还不太熟悉，如果你有空可以带他了解一下。", "He has just joined the company and isn't familiar with the process yet. You could show him around if you have time."]
  ],
  "看": [
    ["周末我们去看一场电影吧，结束以后再找一家餐厅吃晚饭。", "Let's go and see a movie this weekend, then find a restaurant for dinner afterwards."],
    ["请看一下邮件里的附件，如果有内容不清楚的地方，可以直接问我。", "Please take a look at the email attachment. You can ask me directly if anything is unclear."],
    ["从这里可以看到整座城市，尤其是晚上，灯光亮起来以后特别漂亮。", "You can see the whole city from here. It's especially beautiful at night when all the lights come on."]
  ],
  "说": [
    ["有不明白的地方，请直接说出来，我们可以一起讨论，不用担心问错问题。", "If anything is unclear, please say so. We can discuss it together, so don't worry about asking the wrong question."],
    ["她说周五之前会把报告发过来，因此我们还有时间检查数据和格式。", "She said she'd send the report by Friday, so we still have time to check the data and formatting."],
    ["这件事说起来简单，做起来却不容易，所以最好提前安排好每个步骤。", "It's easy to talk about this but harder to do, so it's best to plan each step in advance."]
  ],
  "学习": [
    ["我每天睡前学习半个小时，先复习旧词，再练习几个新的例句。", "I study for half an hour before bed every day, reviewing old words before practising a few new example sentences."],
    ["我们用游戏来学习新的词语，这样不仅比较有趣，也更容易记住用法。", "We use games to learn new vocabulary. It's more fun this way and easier to remember how the words are used."],
    ["学习一门语言需要时间，也需要耐心；每天练习一点，比偶尔学习很久更有效。", "Learning a language takes time and patience. A little daily practice is more effective than studying for a long time once in a while."]
  ],
  "朋友": [
    ["周末我约了几个朋友一起打球，结束以后打算找个地方吃晚饭聊天。", "I've arranged to play ball with a few friends this weekend, then find somewhere to have dinner and chat."],
    ["老朋友见面，总有聊不完的话题，即使很久没见也不会觉得陌生。", "Old friends always have endless things to talk about, and it never feels strange even after a long time apart."],
    ["她是我在大学认识的朋友，毕业以后我们一直保持联系，偶尔还会一起旅行。", "She's a friend I met at university. We've stayed in touch since graduating and sometimes travel together."]
  ],
  "工作": [
    ["最近工作有点忙，但我很喜欢这个项目，因为每天都能学到新的东西。", "Work has been a little busy lately, but I like this project because I learn something new every day."],
    ["他下班后很少查看工作邮件，希望把晚上的时间留给家人和自己的兴趣。", "He rarely checks work emails after work because he wants to save his evenings for family and personal interests."],
    ["找到适合自己的工作并不容易，所以我想先了解公司的文化和发展机会。", "It's not easy to find a job that's right for you, so I'd like to learn about the company culture and growth opportunities first."]
  ],
  "时间": [
    ["你有时间的话，我们一起喝杯咖啡吧，我也正好有件事情想请教你。", "If you have time, let's have a coffee. There's also something I'd like to ask you about."],
    ["时间过得真快，我们已经认识五年了，没想到大家现在都在不同的城市工作。", "Time flies—we've known each other for five years, and now we're all working in different cities."],
    ["出发前请确认一下火车时间，最好再提前一点到车站，以免错过班次。", "Please double-check the train time before leaving and arrive at the station a little early to avoid missing it."]
  ],
  "现在": [
    ["我现在不方便接电话，晚一点开完会以后再回你，可以吗？", "I can't take a call right now. Is it okay if I call you back after my meeting later?"],
    ["我们现在出发，还赶得上最后一班车，所以最好别再耽误时间了。", "If we leave now, we can still catch the last bus, so we'd better not delay any longer."],
    ["现在网上订票很方便，你只要选好日期和座位，就可以直接在线付款。", "Booking tickets online is convenient nowadays. Just choose the date and seat, and you can pay online."]
  ],
  "对不起": [
    ["对不起，我把你的名字记错了，刚才才发现，所以想马上跟你道歉。", "I'm sorry I got your name wrong. I only just noticed, so I wanted to apologize straight away."],
    ["对不起，我来晚了，让你等了这么久，下次我会提前安排好出门时间。", "Sorry I'm late and kept you waiting. Next time I'll plan my departure time earlier."],
    ["对不起，这个位置已经有人坐了，你可以看看靠窗的那张桌子是否空着。", "Sorry, this seat is taken. You could check whether the table by the window is free."]
  ]
};

const REAL_LIFE_EXAMPLE_OVERRIDES = {
  "计划": [["我把下个月的旅行计划写在日历里，也先订好了第一晚的酒店。","I put next month's travel plans in my calendar and booked the hotel for the first night."],["原来的计划临时有了变化，所以我们决定先开个短会重新安排。","The original plan changed at short notice, so we decided to have a quick meeting and reorganise things."]],
  "安排": [["经理已经安排好明天的会议，记得提前十分钟到会议室。","The manager has arranged tomorrow's meeting. Remember to arrive ten minutes early."],["周末我没有特别安排，天气好的话就去附近的公园走走。","I don't have specific plans this weekend. If the weather is nice, I'll walk in the nearby park."]],
  "参加": [["我报名参加了公司的中文课程，希望能提高开会时的表达能力。","I signed up for the company's Chinese course because I hope to express myself better in meetings."],["如果你也想参加周六的活动，最好今天就把名字填进名单里。","If you would like to join Saturday's event, it's best to put your name on the list today."]],
  "经验": [["她有丰富的项目管理经验，遇到突发情况时总能冷静处理。","She has extensive project management experience and stays calm when unexpected situations arise."],["这次旅行让我积累了不少经验，下次规划行程会更有把握。","This trip gave me plenty of experience, so I'll feel more confident planning the next one."]],
  "机会": [["这次培训是一个很好的机会，可以认识其他部门的同事并交流想法。","This training is a great opportunity to meet colleagues from other departments and exchange ideas."],["机会来了就要好好把握，不过也应该先考虑自己是否真的准备好了。","When an opportunity comes along, make the most of it, but first consider whether you are truly ready."]],
  "应该": [["第一次去别人家做客，应该先问问主人有没有需要帮忙的地方。","When visiting someone's home for the first time, you should ask the host whether they need help."],["如果发现资料有错误，应该尽快通知负责的人，而不是等到最后一天。","If you find an error in the information, notify the person in charge promptly rather than waiting until the last day."]],
  "必须": [["进入实验室以前，所有人必须按照规定穿好防护服和安全鞋。","Before entering the laboratory, everyone must put on protective clothing and safety shoes as required."],["这份申请必须在星期五以前提交，过了期限系统就不会再接受。","This application must be submitted before Friday; the system will not accept it after the deadline."]],
  "发现": [["我检查邮件时发现附件没有上传成功，于是重新发送了一次。","While checking the email, I noticed the attachment had not uploaded successfully, so I sent it again."],["搬到新城市以后，她发现骑自行车比开车更方便。","After moving to the new city, she found that cycling was more convenient than driving."]],
  "认为": [["我认为这项建议值得试一试，不过最好先做一个小规模的测试。","I think this suggestion is worth trying, although it would be best to run a small test first."],["很多人认为学习语言只要背单词就够了，其实听力和表达也同样重要。","Many people think memorising vocabulary is enough to learn a language, but listening and speaking are just as important."]],
  "习惯": [["我已经习惯早上先喝一杯水，再开始处理当天的工作。","I've got used to drinking a glass of water before starting the day's work."],["刚开始住在这里时，我不习惯这么早天黑，现在已经慢慢适应了。","When I first moved here, I wasn't used to it getting dark so early, but I've gradually adjusted."]],
  "决定": [["比较了几家酒店的价格和位置以后，我们决定住在火车站附近。","After comparing the prices and locations of several hotels, we decided to stay near the railway station."],["她还没有决定要不要换工作，想先了解新公司的发展机会。","She hasn't decided whether to change jobs yet and wants to learn about the new company's opportunities first."]],
  "解决": [["我们先把问题的原因找出来，再讨论怎样解决，效率会更高。","Let's identify the cause of the problem first and then discuss how to solve it; that will be more efficient."],["客服很快就帮我解决了付款失败的问题，整个过程不到十分钟。","Customer service quickly helped me resolve the failed payment, and the whole process took less than ten minutes."]],
  "问题": [["如果使用过程中遇到问题，可以先查看说明，也可以联系工作人员。","If you encounter a problem while using it, check the instructions first or contact the staff."],["会议结束前，大家还有时间提出问题，确保每个人都明白下一步要做什么。","Before the meeting ended, everyone had time to ask questions and make sure they understood the next steps."]],
  "结果": [["我们花了两周整理数据，最后的结果比预期更加清楚。","We spent two weeks organising the data, and the final result was clearer than expected."],["考试结果下周才会公布，所以这几天先好好休息吧。","The exam results will not be announced until next week, so take some time to rest."]],
  "影响": [["连续几天睡眠不足会影响注意力，工作时也更容易出错。","Not getting enough sleep for several days can affect concentration and make mistakes at work more likely."],["这次道路施工影响了附近的交通，司机最好提前选择另一条路线。","The roadworks have affected traffic nearby, so drivers should choose another route in advance."]],
  "联系": [["如果飞机延误了，请及时联系酒店，确认是否还能保留房间。","If your flight is delayed, contact the hotel promptly to confirm whether it can still hold your room."],["我们已经很久没联系了，改天找个时间一起吃饭吧。","We haven't been in touch for a long time. Let's find a day to have a meal together."]],
  "负责": [["她负责整理会议记录，并在会后把重点内容发给所有参加者。","She is responsible for preparing the meeting notes and sending the key points to everyone afterwards."],["这个部门负责处理客户的问题，情况复杂时会转给技术团队。","This department handles customer issues and passes complicated cases to the technical team."]],
  "沟通": [["项目开始以前，两个团队先沟通了各自的要求，避免之后重复工作。","Before the project began, the two teams discussed their requirements to avoid repeating work later."],["意见不同时，先听对方说明理由，通常比急着反驳更容易沟通。","When opinions differ, listening to the other person's reasons first usually makes communication easier than rushing to argue."]],
  "解释": [["他用一个生活中的例子解释这个概念，让刚加入的同事也听懂了。","He used an everyday example to explain the concept, so even the new colleagues understood it."],["如果客户不清楚收费方式，我们应该耐心解释每一项费用。","If a customer does not understand the charges, we should patiently explain every fee."]],
  "确认": [["出门以前再确认一次航班时间，免得到了机场才发现班次改变。","Check the flight time once more before leaving so you don't discover a schedule change only after reaching the airport."],["我已经收到你的文件，想确认一下你发的是不是最终版本。","I've received your file and would like to confirm whether it is the final version."]],
  "提高": [["每天听十分钟中文新闻，长期坚持可以提高听力和词汇量。","Listening to ten minutes of Chinese news every day can improve your listening and vocabulary over time."],["为了提高工作效率，我们把重复填写的资料改成了统一的电子表格。","To improve work efficiency, we changed the repeatedly entered information into a standardised spreadsheet."]],
  "减少": [["自带水瓶和购物袋，可以减少一次性塑料用品的使用。","Bringing your own water bottle and shopping bag can reduce the use of disposable plastic products."],["把重要任务提前安排好，能减少临时加班的情况。","Planning important tasks in advance can reduce the need for last-minute overtime."]],
  "保护": [["去海边玩的时候，请把垃圾带走，一起保护海洋环境。","When visiting the beach, take your rubbish with you and help protect the marine environment."],["设置不同的密码并开启双重验证，可以更好地保护个人账号。","Using different passwords and enabling two-factor authentication can better protect personal accounts."]],
  "环境": [["这家图书馆的环境很安静，适合准备考试或阅读。","The environment in this library is quiet and suitable for exam preparation or reading."],["改善城市环境不只需要增加绿地，也要让公共交通更加方便。","Improving the urban environment requires not only more green spaces but also more convenient public transport."]],
  "健康": [["想保持健康，除了规律运动，也要注意饮食和睡眠。","To stay healthy, pay attention to your diet and sleep as well as exercising regularly."],["公司最近举办健康讲座，邀请营养师分享如何安排日常饮食。","The company recently held a health talk and invited a dietitian to share advice on planning everyday meals."]],
  "旅行": [["这次旅行我们没有安排太多景点，想留一点时间慢慢认识当地生活。","We haven't planned too many attractions for this trip because we want time to experience local life at a relaxed pace."],["独自旅行以前，最好把住宿地址和紧急联系方法告诉家人。","Before travelling alone, it's best to give your family your accommodation address and emergency contact details."]],
  "地铁": [["早高峰的时候地铁非常拥挤，我通常会提前一站下车再走过去。","The metro is very crowded during the morning rush hour, so I usually get off one stop early and walk."],["第一次来这座城市，可以买一张交通卡，坐地铁和公交车都能使用。","When visiting this city for the first time, you can buy a transport card that works on both the metro and buses."]],
  "酒店": [["这家酒店离地铁站很近，走路五分钟就能到，出行很方便。","This hotel is close to the metro station. It takes only five minutes to walk there, making it convenient for getting around."],["办理入住时，我发现订的是两张单人床，于是请前台帮忙确认房型。","When checking in, I noticed that I had booked two single beds, so I asked the front desk to confirm the room type."]],
  "餐厅": [["朋友推荐了一家开了很多年的餐厅，说他们家的面条是招牌菜。","A friend recommended a long-established restaurant and said its noodles were the signature dish."],["这家餐厅周末通常需要排队，最好先打电话订位。","This restaurant is usually busy at weekends, so it's best to call and reserve a table first."]],
  "价格": [["同一款耳机在不同网站上的价格差别很大，购买前最好比较一下。","The price of the same headphones varies greatly across websites, so compare before buying."],["这家咖啡店的价格稍微高一点，不过环境安静，适合工作。","The prices at this café are a little higher, but its quiet atmosphere makes it a good place to work."]],
  "会议": [["会议开始前，我把需要讨论的三件事情写在白板上。","Before the meeting began, I wrote the three topics we needed to discuss on the whiteboard."],["今天的会议提前结束了，大家终于有时间处理积压的邮件。","Today's meeting finished early, so everyone finally had time to deal with outstanding emails."]],
  "报告": [["报告里的数字需要再核对一次，确认没有遗漏以后才能发给客户。","The figures in the report need to be checked once more before it can be sent to the customer."],["我负责准备月度报告，会把本月的变化和需要跟进的事项整理出来。","I'm responsible for preparing the monthly report and summarising this month's changes and follow-up items."]],
  "客户": [["客户希望下周收到更新后的报价，所以我们今天要先确认成本。","The customer hopes to receive the updated quotation next week, so we need to confirm the costs today."],["面对不同需求的客户，我们应该先了解对方的重点，再提出合适的方案。","When dealing with customers with different needs, understand their priorities before suggesting a suitable solution."]],
  "同事": [["新同事今天第一天上班，我带他熟悉办公室和常用的工作流程。","Today is the new colleague's first day, so I showed him around the office and introduced the usual work procedures."],["我和同事轮流负责接电话，这样每个人都能留出时间完成手头的任务。","My colleague and I take turns answering calls so everyone has time to finish their current tasks."]],
  "网站": [["我在官方网站查到了最新的开放时间，周一休息，其他日子都可以参观。","I found the latest opening hours on the official website. It is closed on Mondays and open on other days."],["这个网站提供免费的中文听力练习，还能按照程度选择内容。","This website offers free Chinese listening exercises and lets you choose content by level."]],
  "密码": [["为了安全起见，我给不同的网站设置了不同的密码。","For security, I use different passwords for different websites."],["如果忘记密码，可以通过注册邮箱重设，不要把验证码告诉别人。","If you forget your password, you can reset it through your registered email. Do not share the verification code."]],
  "照片": [["这趟旅行拍了很多照片，不过我最喜欢的还是大家一起吃饭的那张。","I took many photos on this trip, but my favourite is still the one of everyone eating together."],["发布照片以前，最好先问问照片里的人是否愿意公开。","Before posting a photo, it's best to ask the people in it whether they are comfortable with it being shared."]],
  "音乐": [["坐长途火车的时候，我喜欢听音乐，也会看看窗外的风景。","When travelling by train for a long time, I like listening to music and looking at the scenery outside."],["这首音乐让我想起大学时期的朋友，所以每次听到都会有点怀念。","This piece of music reminds me of my university friends, so I feel nostalgic whenever I hear it."]],
  "电影": [["这部电影前半段节奏比较慢，但最后的转折让我完全没想到。","The first half of the film moves slowly, but the final twist was completely unexpected."],["我们先看了电影预告片，觉得故事有意思，就买了晚上的票。","We watched the film trailer and thought the story looked interesting, so we bought tickets for the evening."]],
  "城市": [["这座城市有很多老建筑和新商场，走在街上能看到不同年代的生活方式。","This city has many old buildings and new shopping centres, and its streets reveal different ways of life from different eras."],["搬到一座新城市以后，先熟悉附近的超市、诊所和车站会比较安心。","After moving to a new city, it is reassuring to get familiar with nearby supermarkets, clinics and stations first."]],
  "文化": [["旅行时了解当地文化，不只是参观景点，也包括尊重日常生活中的习惯。","Learning about local culture while travelling means more than visiting attractions; it also involves respecting everyday customs."],["不同地区的饮食文化各有特色，同一道菜也可能有完全不同的做法。","Food culture differs from region to region, and even the same dish may be prepared in completely different ways."]],
  "节日": [["每到节日，家人就会一起准备食物，聊聊这一年发生的事情。","Whenever a festival arrives, the family prepares food together and talks about what has happened during the year."],["这个节日的日期每年都不一样，所以我通常会提前查看日历。","The date of this festival changes every year, so I usually check the calendar in advance."]],
  "老师": [["老师没有直接告诉我们答案，而是用几个问题引导我们自己思考。","The teacher did not give us the answer directly but used several questions to guide us to think for ourselves."],["下课以后，我留下来请老师解释不太明白的语法。","After class, I stayed behind and asked the teacher to explain the grammar I did not quite understand."]],
  "考试": [["考试前一晚不要熬夜复习，保持清醒比多背几个小时更重要。","Do not stay up late studying the night before an exam. Staying alert is more important than memorising for a few extra hours."],["这次考试除了选择题，还有一部分需要用中文写出自己的看法。","Besides multiple-choice questions, this exam also has a section where we need to express our views in Chinese."]],
  "练习": [["光看课本不够，最好把新词放进自己的句子里多练习几次。","Reading the textbook alone is not enough. Put new words into your own sentences and practise several times."],["她每天练习听力二十分钟，慢慢就能听懂以前觉得很快的对话。","She practises listening for twenty minutes every day and is gradually able to understand conversations that once sounded too fast."]],
  "忘记": [["我早上太赶了，忘记带午餐，只好在公司附近买点东西吃。","I was in such a hurry this morning that I forgot to bring lunch, so I had to buy something near the office."],["不要忘记保存文件，电脑突然关机时才不会丢失刚做好的内容。","Do not forget to save your file, so you will not lose your recent work if the computer suddenly shuts down."]],
  "担心": [["不用太担心第一次上台发言，提前练习几遍就会越来越自然。","Do not worry too much about speaking in front of people for the first time. It will feel more natural after practising."],["妈妈有点担心天气会变差，所以提醒我们带上雨衣。","Mum is a little worried that the weather will get worse, so she reminded us to bring raincoats."]],
  "方便": [["如果你觉得方便，我们可以把会议改到下午，上午我还有其他安排。","If it is convenient for you, we can move the meeting to the afternoon; I have other things planned in the morning."],["现在很多车站都有电子支付，出门不用带太多现金方便多了。","Many stations now accept electronic payments, making it much easier to go out without carrying much cash."]],
  "认真": [["她做事很认真，每次交报告以前都会检查数字和格式。","She is very thorough and checks the figures and formatting before submitting every report."],["老师认真听完每个人的意见以后，才决定怎样调整课程。","The teacher listened carefully to everyone's opinions before deciding how to adjust the course."]],
  "可能": [["天气预报说明天可能下雨，我们最好把户外活动改到室内。","The forecast says it may rain tomorrow, so we had better move the outdoor activity indoors."],["他还没有回复，可能正在开会，我们晚一点再联系吧。","He has not replied yet and may be in a meeting, so let's contact him a little later."]],
  "虽然": [["虽然今天下着大雨，我们还是按原来的时间出发了。","Although it was raining heavily today, we still left at the original time."],["虽然这本书有点难，但是例子很清楚，读完以后很有收获。","Although this book is a little difficult, its examples are clear and I learned a lot from reading it."]],
  "但是": [["我很想参加周末的活动，但是那天已经答应家人一起吃饭了。","I really want to join the weekend activity, but I have already promised to have dinner with my family that day."],["这家店的位置不错，但是晚上停车可能不太方便。","This shop is in a good location, but parking may be inconvenient in the evening."]],
  "而且": [["这家旅馆离车站很近，而且附近有几家营业到很晚的餐厅。","This hotel is close to the station, and there are also several restaurants nearby that stay open late."],["她会说中文，而且能用英语和客户讨论技术问题。","She speaks Chinese and can also discuss technical issues with customers in English."]],
  "因此": [["最近订单增加了，因此我们需要重新安排生产和人员。","Orders have increased recently; therefore, we need to reorganise production and staffing."],["路面结冰，车辆很难安全行驶，因此学校决定暂停今天的户外活动。","The road surface is icy and vehicles cannot travel safely, so the school decided to suspend today's outdoor activities."]]
};

// Curated, context-rich examples for words whose source examples were too short,
// ungrammatical, or used the wrong sense of the word.
const CRITICAL_EXAMPLE_OVERRIDES = {
  "保护": [
    ["为了保护海边的自然环境，游客离开以前应该把垃圾带走，也不要随意触摸珊瑚或其他海洋生物。", "To protect the coastal environment, visitors should take their rubbish with them and avoid touching coral or other marine life."],
    ["公司会定期检查设备和操作流程，以保护员工的安全，并降低生产过程中可能发生的风险。", "The company regularly checks equipment and procedures to protect employees' safety and reduce risks during production."],
    ["除了保护个人资料，我们也应该留意哪些应用程序能够读取自己的位置和其他信息。", "Besides protecting personal data, we should also pay attention to which apps can access our location and other information."]
  ],
  "保证": [
    ["为了保证产品质量，工厂会在生产过程中的不同阶段检查原料、设备和成品，并记录每次检查的结果。", "To ensure product quality, the factory checks raw materials, equipment and finished goods at different stages of production and records each result."],
    ["我不能保证这个方法一定有效，不过我们可以先做一轮小规模测试，再根据结果决定是否采用。", "I cannot guarantee that this method will work, but we can run a small-scale test first and decide whether to use it based on the results."],
    ["出发以前最好再确认一次航班和酒店资料，这样才能保证整个行程安排得比较顺利。", "It is best to reconfirm the flight and hotel details before leaving to help ensure that the trip goes smoothly."]
  ],
  "本科": [
    ["她在大学读本科时主修食品科学，毕业以后先进入一家食品公司工作，后来才决定继续深造。", "She majored in food science as an undergraduate, worked for a food company after graduation, and later decided to continue her studies."],
    ["申请这个职位时，除了本科专业和成绩以外，公司也会考虑应聘者的实习经验和沟通能力。", "When applying for this position, the company considers not only an applicant's undergraduate major and grades but also internship experience and communication skills."]
  ],
  "笔": [
    ["签合同以前，请先用这支笔把需要修改的地方标出来，确认内容没有问题以后再签上自己的名字。", "Before signing the contract, use this pen to mark the sections that need changing, then sign your name after checking the details."],
    ["我习惯在开会时带一本笔记本和两支笔，因为有些重要信息记下来以后比较容易复习。", "I usually bring a notebook and two pens to meetings because important information is easier to review when I write it down."]
  ],
  "毕业": [
    ["他去年从大学毕业以后，先到一家食品公司工作，希望通过实际经验了解这个行业的运作方式。", "After graduating from university last year, he joined a food company to learn how the industry works through practical experience."],
    ["毕业并不代表学习已经结束，进入职场以后，很多人仍然需要不断学习新的知识和技能。", "Graduation does not mean that learning is over; many people still need to develop new knowledge and skills after entering the workplace."]
  ],
  "便于": [
    ["为了便于大家比较不同方案，我们把每个选项的优点、成本和预计完成时间整理在同一张表格里。", "To make it easier for everyone to compare the options, we put each option's advantages, costs and expected completion time in one table."],
    ["请把文件按照日期和项目名称分类保存，这样便于以后查找，也能减少重复整理资料的时间。", "Please save the files by date and project name so they are easier to find later and take less time to organise again."]
  ],
  "表": [
    ["请把检查结果填在这张表里，并在最后一栏写上检查日期和负责人的姓名，方便之后追踪。", "Please enter the inspection results in this table and add the inspection date and the responsible person's name in the final column for follow-up."],
    ["我先看了一下会议时间表，发现下午有两个项目安排在同一时间，需要再确认一次。", "I checked the meeting schedule and noticed that two items are planned for the same time this afternoon, so we need to confirm it."]
  ],
  "表现": [
    ["这次项目中，她不仅主动整理数据，还及时向团队说明问题，因此整体表现得到了经理的肯定。", "During this project, she organised the data proactively and explained issues to the team promptly, so her overall performance was recognised by the manager."],
    ["他平时不太喜欢在大家面前讲话，不过在这次报告中表现得很自然，回答问题也十分清楚。", "He usually does not like speaking in front of others, but he presented naturally this time and answered questions clearly."]
  ],
  "并": [
    ["这两项工作并不冲突，我们可以先完成资料检查，同时安排下一阶段的准备工作。", "These two tasks do not conflict; we can complete the document checks while preparing for the next stage."],
    ["报告并没有说明问题已经完全解决，只是表示目前的结果比上一次检查时稳定。", "The report does not say that the issue has been completely resolved; it only states that the current result is more stable than in the previous inspection."]
  ],
  "博士": [
    ["他完成硕士学业以后继续攻读博士，希望把研究成果应用到实际生产中，而不只是发表论文。", "After completing his master's degree, he continued to pursue a PhD, hoping to apply his research to real production rather than only publish papers."],
    ["她拥有食品科学博士学位，研究方向是利用不同的加工技术改善食品的品质和稳定性。", "She holds a PhD in food science and researches how different processing technologies can improve food quality and stability."]
  ],
  "不够": [
    ["目前收集到的数据还不够完整，我们需要再做几次测试，才能判断这个方案是否真的可靠。", "The data collected so far are not complete enough; we need a few more tests before judging whether this approach is reliable."],
    ["只检查一次样品可能不够，因为不同批次之间仍然会有差异，所以最好按照计划持续取样。", "Checking a sample only once may not be enough because differences can occur between batches, so it is better to keep sampling as planned."]
  ],
  "不过": [
    ["我原本打算坐早班飞机去上海，不过天气预报说可能会有大雨，所以我先确认航班有没有调整。", "I originally planned to take an early flight to Shanghai, but the forecast warned of heavy rain, so I checked whether the flight had been changed."],
    ["这个方案的成本比较低，执行起来也不复杂，不过正式采用以前还是需要先确认风险。", "This option is relatively inexpensive and simple to carry out, but its risks still need to be checked before it is officially adopted."]
  ],
  "不管": [
    ["不管最后选择哪一种方案，我们都应该先确认成本、交期和质量要求，再决定是否执行。", "Regardless of which option we choose, we should first confirm the cost, delivery time and quality requirements before deciding whether to proceed."],
    ["不管工作有多忙，我都会留一点时间复习中文，因为持续练习比临时突击更有效。", "No matter how busy work gets, I set aside some time to review Chinese because consistent practice is more effective than last-minute studying."]
  ],
  "不仅": [
    ["这次培训不仅介绍了新的操作流程，还安排了实际练习，让大家能够把学到的内容应用在工作中。", "The training not only introduced the new operating procedure but also included practical exercises so that everyone could apply what they learned at work."],
    ["学习一门语言不仅要记住单词和语法，还要多听真实对话，并尝试在不同场合使用这些表达。", "Learning a language requires more than memorising words and grammar; you also need to listen to real conversations and use the expressions in different situations."]
  ],
  "步": [
    ["开始新的学习计划时，不必急着一次完成所有内容；先把每天要做的事分成几个小步骤，反而更容易坚持。", "When starting a new study plan, there is no need to finish everything at once. Breaking each day into small steps makes it easier to keep going."],
    ["在决定下一步怎么做以前，我们应该先了解问题的原因，并确认目前掌握的信息是否完整。", "Before deciding what to do next, we should understand the cause of the problem and confirm that the information we have is complete."]
  ],
  "我": [
    ["我原本以为这项工作很简单，真正开始以后才发现需要考虑的细节比想象中多得多。", "I originally thought this task would be simple, but once I started, I realised there were far more details to consider than I had expected."],
    ["如果你不确定应该怎样填写这份资料，可以先发给我，我检查以后再告诉你需要修改的地方。", "If you are unsure how to complete this document, send it to me first and I will check it before telling you what needs to be changed."]
  ],
  "爱": [
    ["虽然我们平时不常把这些话说出口，但我一直很爱我的家人，也很珍惜和他们相处的时间。", "Although we do not often say these things aloud, I have always loved my family and treasured the time I spend with them."],
    ["她很爱听现场音乐，只要有喜欢的歌手来附近演出，就会提前安排时间买票。", "She loves listening to live music and plans ahead to buy tickets whenever one of her favourite singers performs nearby."]
  ],
  "每天": [
    ["我每天都会花一点时间复习以前学过的词语，因为只有反复使用，才能慢慢把新知识变成自己的表达。", "I spend a little time every day reviewing words I have learned because repeated use helps turn new knowledge into my own expressions."],
    ["他每天早上先查看当天的工作安排，再决定哪些事情需要优先处理，避免到了下午才发现时间不够。", "Every morning, he checks the day's schedule and decides which tasks need priority so that he does not discover too late that there is not enough time."]
  ],
  "也": [
    ["我本来以为只有我对这部纪录片感兴趣，没想到同事也看过，而且还推荐了几本相关的书。", "I thought I was the only one interested in this documentary, but a colleague had seen it too and even recommended several related books."],
    ["如果你觉得这个方法适合自己，也可以先试用一段时间，再决定要不要继续。", "If you think this method suits you, you can also try it for a while before deciding whether to continue."]
  ],
  "都": [
    ["我们组里的同事都提前看过这份资料，所以讨论时很快就找到了需要解决的问题。", "Everyone on our team had read the material beforehand, so we quickly identified the issues that needed to be addressed."],
    ["出发以前，我已经把车票、酒店地址和重要的联系方式都整理在手机里了。", "Before leaving, I had already saved the tickets, hotel address and important contact details on my phone."]
  ],
  "还": [
    ["会议已经结束了，不过我还有两个细节没有确认，想再跟负责的同事沟通一下。", "The meeting has finished, but there are still two details I have not confirmed, so I want to discuss them with the colleague responsible."],
    ["这家书店除了卖中文教材，还提供安静的阅读空间，周末也会举办语言交流活动。", "Besides selling Chinese textbooks, this bookshop also provides a quiet reading space and holds language-exchange events at weekends."]
  ],
  "能": [
    ["如果你今天能提前完成手上的工作，我们就可以一起检查数据，然后再整理最终报告。", "If you can finish your current work early today, we can check the data together and then prepare the final report."],
    ["我不确定明天能不能准时到达，因为早上的交通情况可能会影响整个行程。", "I am not sure whether I can arrive on time tomorrow because the morning traffic may affect the whole journey."]
  ],
  "那": [
    ["如果你已经确认了出发时间，那我们就先订车票，住宿的事情可以到了以后再安排。", "If you have confirmed the departure time, then we can book the tickets first and arrange accommodation after we arrive."],
    ["你觉得这个时间不方便吗？那我们可以改到星期六下午，大家都比较容易参加。", "Is this time inconvenient for you? In that case, we can move it to Saturday afternoon when it will be easier for everyone to attend."]
  ],
  "过": [
    ["我以前去过几次上海，每次都会安排时间参观博物馆，也喜欢在附近的小巷里散步。", "I have been to Shanghai several times. I always make time to visit museums and enjoy walking through the nearby lanes."],
    ["这本书我已经读过一遍了，不过里面有些表达很实用，我打算再读一次并做笔记。", "I have already read this book once, but some of its expressions are useful, so I plan to read it again and take notes."]
  ],
  "要": [
    ["我原本只要检查几份文件，没想到又发现了新的问题，因此需要和团队重新确认完成时间。", "I originally only needed to check a few documents, but I found new issues and therefore need to reconfirm the completion date with the team."],
    ["如果明天要向客户介绍这个方案，今天就应该先准备好数据和可能被问到的问题。", "If we need to present this proposal to the client tomorrow, we should prepare the data and possible questions today."]
  ],
  "说": [
    ["她没有直接说自己的想法，而是先听完每个人的意见，再解释为什么建议调整原来的计划。", "She did not state her opinion immediately; instead, she listened to everyone before explaining why she recommended changing the original plan."],
    ["听别人说中文时，不要只注意单个词的意思，也要留意语气、停顿和上下文。", "When listening to someone speak Chinese, pay attention not only to individual words but also to tone, pauses and context."]
  ],
  "看": [
    ["我晚上通常会看一会儿新闻，了解当天发生的事情，然后再读几页中文书练习阅读。", "I usually watch or read the news for a while in the evening, then read a few pages of a Chinese book for practice."],
    ["选购电子产品以前，我会先看不同品牌的评价，再比较功能、价格和售后服务。", "Before buying electronic products, I look at reviews of different brands and compare their features, prices and after-sales service."]
  ],
  "教": [
    ["大学老师不仅教我们理论知识，还会安排实验和小组讨论，让我们了解怎样把知识应用到实际问题中。", "University lecturers teach us theory and also organise experiments and group discussions so that we learn how to apply our knowledge to real problems."],
    ["她教孩子学中文时，不会要求他们一次记住很多词，而是通过故事和游戏帮助他们理解。", "When teaching children Chinese, she does not ask them to memorise many words at once; instead, she uses stories and games to help them understand."]
  ],
  "爱心": [
    ["他很有爱心，经常主动帮助有需要的人。", "He is compassionate and often helps people in need."],
    ["她对流浪动物很有爱心，常常参加志愿活动。", "She is very caring toward stray animals and often takes part in volunteer activities."],
    ["学校举办爱心义卖，为有需要的家庭筹款。", "The school held a charity bazaar to raise money for families in need."]
  ],
};

// Additional longer examples for very common function words and short headwords.
// These avoid forcing particles, classifiers and prepositions into noun/verb templates.
const HIGH_FREQUENCY_EXAMPLE_OVERRIDES = {
  "这": [
    ["我今天收到一份新的检查报告，里面有几个地方需要确认，尤其是这几个数字和上次记录的不一致。", "I received a new inspection report today. A few points need checking, especially because these figures do not match the previous record."],
    ["这家咖啡店离地铁站很近，环境也比较安静，所以我常常在周末带一本书来这里。", "This café is close to the metro station and fairly quiet, so I often bring a book here at weekends."]
  ],
  "就": [
    ["如果你已经看完这份资料，就把需要修改的地方标出来，我们下午可以一起讨论。", "If you have finished reading the material, mark the sections that need changing and we can discuss them together this afternoon."],
    ["他刚收到客户的消息，就马上联系负责的同事，确认新的交货日期会不会影响生产安排。", "As soon as he received the client's message, he contacted the colleague in charge to check whether the new delivery date would affect production."]
  ],
  "个": [
    ["我们部门这周安排了三个培训，每个培训结束以后都会留出时间，让员工提出工作中遇到的问题。", "Our department has arranged three training sessions this week. Each session will include time for employees to raise work-related questions."],
    ["我还有一个问题想确认，就是这份报告里的数据是否已经经过第二个人检查。", "There is one more point I would like to confirm: has someone else checked the data in this report?"]
  ],
  "和": [
    ["我会先把需要完成的事项和预计日期整理出来，再和同事确认分工，避免遗漏重要任务。", "I will organise the tasks and expected dates first, then confirm responsibilities with my colleagues to avoid missing anything important."],
    ["这次旅行我想去看看当地的博物馆和传统市场，也想尝试几种以前没有吃过的食物。", "On this trip, I want to visit local museums and traditional markets, and try some food I have never eaten before."]
  ],
  "我们": [
    ["我们原本计划星期五完成所有检查，不过有几份资料还没有收到，所以决定把最后确认安排在下星期。", "We originally planned to finish all inspections on Friday, but some documents have not arrived, so we moved the final confirmation to next week."],
    ["如果我们先把问题的原因弄清楚，再讨论解决方法，整个团队就比较容易达成共识。", "If we understand the cause of the problem before discussing solutions, it will be easier for the whole team to reach an agreement."]
  ],
  "一": [
    ["这次会议只有一个重点，就是确认新流程能不能在不影响生产的情况下顺利执行。", "This meeting has just one main purpose: to confirm whether the new process can be implemented smoothly without affecting production."],
    ["我通常会先完成一件最重要的事情，再处理其他比较紧急但影响较小的工作。", "I usually finish one important task first before moving on to other urgent tasks with a smaller impact."]
  ],
  "对": [
    ["如果你对这个方案还有疑问，可以先把问题列出来，我们再一起比较不同做法的优缺点。", "If you still have questions about this proposal, list them first and we can compare the advantages and disadvantages of the options."],
    ["这次培训对新员工很有帮助，因为他们可以通过实际练习了解日常工作中需要注意的细节。", "This training is useful for new employees because practical exercises help them understand details that matter in daily work."]
  ],
  "上": [
    ["会议结束后，我把重点内容写在白板上，并拍照发给没有参加会议的同事参考。", "After the meeting, I wrote the key points on the whiteboard and sent a photo to colleagues who could not attend."],
    ["请把最新版本上传到共享文件夹，旧文件先不要删除，以免之后需要核对修改记录。", "Please upload the latest version to the shared folder. Do not delete the old file yet in case we need to check the revision history."]
  ],
  "着": [
    ["他一边听着音乐，一边整理今天的会议记录，不知不觉就把所有需要处理的事情都完成了。", "He listened to music while organising the meeting notes and finished everything that needed attention before he realised it."],
    ["门口站着一位客人，手里拿着文件，看起来像是来参加下午的面试。", "A visitor is standing by the entrance holding some documents and seems to have come for this afternoon's interview."]
  ],
  "给": [
    ["我已经把修改后的文件发给负责审核的同事，请他确认内容无误以后再转交给客户。", "I have sent the revised file to the colleague responsible for reviewing it and asked him to forward it to the client after confirming the details."],
    ["如果你不确定应该联系哪一个部门，可以先告诉我，我会把正确的联系方式给你。", "If you are unsure which department to contact, tell me first and I will give you the correct contact details."]
  ],
  "没有": [
    ["我今天早上没有收到新的邮件，所以先按照昨天确认的版本继续准备会议资料。", "I did not receive any new emails this morning, so I continued preparing the meeting materials using the version confirmed yesterday."],
    ["虽然这个方案看起来不错，不过目前还没有足够的数据证明它在不同条件下都能保持稳定。", "Although this proposal looks promising, there is not yet enough data to prove that it remains stable under different conditions."]
  ],
  "他们": [
    ["他们原本打算周末去海边，不过天气预报说可能下雨，所以决定先把行程改到下星期。", "They originally planned to go to the beach at the weekend, but the forecast suggested rain, so they moved the trip to next week."],
    ["如果他们能提前确认参加人数，我们就可以准备合适的会议室和培训材料。", "If they can confirm the number of participants early, we can prepare a suitable meeting room and training materials."]
  ],
  "把": [
    ["请把检查结果填在表格里，并在最后一栏写上检查日期和负责人的姓名，方便之后追踪。", "Please enter the inspection results in the table and add the inspection date and the responsible person's name in the final column for follow-up."],
    ["出门以前，我会先把护照、车票和酒店地址放进同一个文件夹，避免到了现场才发现找不到。", "Before leaving, I put my passport, tickets and hotel address in the same folder so I do not discover at the destination that something is missing."]
  ],
  "被": [
    ["这份报告昨天被客户退回来了，因为其中几个数字和原始记录对不上，我们需要重新核对。", "The client returned this report yesterday because several figures did not match the original records, so we need to check them again."],
    ["如果产品在运输过程中被雨水淋湿，外包装可能会受损，因此装货前必须确认货物已经妥善保护。", "If the products get wet during transport, the outer packaging may be damaged, so we must ensure the goods are properly protected before loading."]
  ],
  "但": [
    ["我理解你的想法，但目前掌握的资料还不够完整，我们最好先确认事实，再决定下一步怎么做。", "I understand your point, but the information available is still incomplete. We should confirm the facts before deciding what to do next."],
    ["这个方法操作起来比较简单，但如果没有统一的检查标准，不同人员得出的结果可能会不一样。", "This method is relatively simple to use, but without a consistent inspection standard, different people may reach different results."]
  ],
  "自己": [
    ["如果你想提高中文表达能力，可以先自己写一段短文，再请老师帮你检查语法和用词。", "If you want to improve your Chinese expression, write a short passage yourself and then ask a teacher to check the grammar and wording."],
    ["学习语言不能只依靠别人解释，最好也要自己造句、开口练习，并观察真实对话中的表达方式。", "Language learning cannot rely only on other people explaining things. It is also important to make your own sentences, speak and notice expressions used in real conversations."]
  ],
  "为": [
    ["为了减少重复工作，我们把常用资料整理成统一的模板，让每个部门都能按照相同的格式填写。", "To reduce duplicated work, we organised frequently used documents into a standard template so every department can use the same format."],
    ["这次调整是为了解决之前出现的问题，并不是为了增加额外的工作步骤。", "This change is intended to solve the problems that occurred earlier, not to add extra steps."]
  ],
  "吧": [
    ["今天先把最重要的事情做完吧，剩下的内容明天再继续讨论，这样大家也能早点休息。", "Let's finish the most important tasks today and continue the remaining discussion tomorrow so everyone can rest earlier."],
    ["如果你还没有决定去哪一家餐厅，我们先看看附近的评价，再选一个交通比较方便的地方吧。", "If you have not decided which restaurant to visit, let's check nearby reviews first and choose somewhere with convenient transport."]
  ],
  "得": [
    ["他解释得很清楚，我终于明白为什么大家都建议先检查数据，再决定下一步怎么做。", "He explained it so clearly that I finally understood why everyone recommends checking the data before deciding what to do next."],
    ["这次项目进行得比预期顺利，因为每个人都提前确认了自己的工作内容和完成时间。", "The project went more smoothly than expected because everyone confirmed their responsibilities and deadlines in advance."]
  ],
  "点": [
    ["你可以先把需要确认的点列出来，开会时再逐一讨论，这样就不会漏掉重要的问题。", "List the points that need confirmation first, and we can discuss them one by one at the meeting so that nothing important is missed."],
    ["如果你觉得这道菜有点辣，可以先加一点水，再尝尝味道是不是比较合适。", "If this dish tastes a little spicy, add a little water first and see whether the flavour becomes more suitable."]
  ],
  "没": [
    ["我今天早上没来得及吃早餐，所以先买了一点面包，准备等忙完以后再好好吃午饭。", "I did not have time for breakfast this morning, so I bought some bread and plan to have a proper lunch after finishing my work."],
    ["他昨天没看到我的消息，今天早上才回复说已经把需要的文件准备好了。", "He did not see my message yesterday and only replied this morning to say that the required files were ready."]
  ],
  "大": [
    ["这次订单的数量比上次大很多，我们需要提前确认原料库存和生产线的安排，避免影响交货日期。", "This order is much larger than the previous one, so we need to confirm raw-material stock and production-line arrangements early to avoid affecting delivery."],
    ["这个房间虽然不大，但是采光很好，而且离车站很近，住几天应该会很方便。", "Although this room is not large, it gets plenty of natural light and is close to the station, so staying here for a few days should be convenient."]
  ],
  "下": [
    ["你可以先检查一下这份文件里的日期和数量，如果发现不一致的地方，再通知负责的同事修改。", "You can check the dates and quantities in this document first, then ask the colleague responsible to correct anything inconsistent."],
    ["我们计划下星期再开一次会议，到时候会把目前还没有解决的问题一起讨论清楚。", "We plan to hold another meeting next week, when we will discuss the issues that have not yet been resolved."]
  ],
  "从": [
    ["从车站走到办公室大约需要十分钟，如果下雨，我通常会改坐公交车，避免文件被淋湿。", "It takes about ten minutes to walk from the station to the office. When it rains, I usually take the bus to keep my documents dry."],
    ["这次测试从准备样品开始，到整理最终报告结束，每个阶段都需要记录实际操作条件。", "This test runs from sample preparation through to the final report, and the actual operating conditions need to be recorded at every stage."]
  ],
  "中": [
    ["在这次项目讨论中，大家不仅提出了问题，还一起整理出几个可以马上执行的改进方案。", "During this project discussion, everyone raised issues and worked together to identify several improvements that can be implemented immediately."],
    ["在日常工作中，及时沟通很重要，因为一个小小的信息遗漏也可能影响后续安排。", "In daily work, timely communication matters because even a small piece of missing information can affect later arrangements."]
  ],
  "而": [
    ["他没有急着接受第一个方案，而是先比较不同选择的成本、风险和实际执行难度。", "He did not rush to accept the first proposal but instead compared the cost, risks and practical difficulty of the alternatives."],
    ["有些人喜欢先阅读完整的说明，而有些人则习惯直接尝试，再根据结果调整方法。", "Some people prefer to read the full instructions first, while others prefer to try things directly and adjust based on the result."]
  ],
  "里": [
    ["我把护照和车票放在背包的内层口袋里，这样到了车站以后就比较容易找到。", "I put my passport and tickets in the inner pocket of my backpack so they would be easier to find at the station."],
    ["这份报告里有几项数据需要进一步确认，尤其是和上个月相比变化比较大的部分。", "There are several figures in this report that need further confirmation, especially those that changed significantly compared with last month."]
  ],
  "真": [
    ["这家餐厅的服务真的不错，虽然晚餐时间客人很多，工作人员还是很快帮我们安排好了座位。", "The service at this restaurant is really good. Even though it was busy at dinner time, the staff found us a table quickly."],
    ["听到这个消息以后，我真的很替她高兴，因为她为了准备这次考试已经努力了好几个月。", "I was genuinely happy for her when I heard the news because she had worked hard for several months to prepare for the exam."]
  ],
  "年": [
    ["去年我开始认真学习中文，刚开始只能看懂简单的句子，现在已经可以读一些比较长的文章了。", "I started studying Chinese seriously last year. At first I could only understand simple sentences, but now I can read longer passages."],
    ["每年年底，我们都会回顾这一年的工作成果，并根据实际情况安排下一年的重点任务。", "At the end of each year, we review the year's work and plan the priorities for the following year based on the actual situation."]
  ],
  "用": [
    ["我会用手机记录每天遇到的新词，晚上再把它们整理到笔记里，并试着用每个词造句。", "I use my phone to record new words I encounter each day, organise them in my notes at night and try to make a sentence with each one."],
    ["如果直接用旧版本的数据进行比较，可能会得出错误的结论，所以我们应该先确认资料是否一致。", "Comparing the data directly with an old version may lead to the wrong conclusion, so we should first confirm that the information is consistent."]
  ],
  "多": [
    ["如果你还有更多时间，可以再读一遍这篇文章，留意那些在不同句子里意思会改变的词语。", "If you have more time, read the passage again and pay attention to words whose meanings change in different sentences."],
    ["这家书店的中文读物种类很多，从初级故事到比较专业的文章都能找到。", "This bookshop has a wide range of Chinese reading materials, from beginner stories to more specialised articles."]
  ],
  "两": [
    ["我花了两个小时整理这些资料，最后把内容分成背景、问题、原因和改善措施四个部分。", "I spent two hours organising the materials and divided them into four sections: background, issues, causes and improvement measures."],
    ["我们还需要两个人协助检查样品，这样才能在下午开会以前完成所有记录。", "We still need two people to help inspect the samples so that all records can be completed before the afternoon meeting."]
  ],
  "天": [
    ["这几天天气变化很快，早上出门时还很晴朗，下午却突然下起大雨，出行前最好先看预报。", "The weather has changed quickly over the past few days. It was sunny in the morning but suddenly rained heavily in the afternoon, so check the forecast before travelling."],
    ["我通常会在休息的那几天安排阅读和运动，不让自己一直忙着工作而没有时间放松。", "I usually schedule reading and exercise on my days off so that I do not spend all my time working without a chance to relax."]
  ],
  "等": [
    ["我们可以等客户确认最终的包装要求以后，再安排印刷和材料采购，这样比较不容易返工。", "We can wait until the client confirms the final packaging requirements before arranging printing and material purchases, which should reduce rework."],
    ["我在车站等了二十分钟，后来才知道列车因为天气原因延迟了。", "I waited at the station for twenty minutes before finding out that the train had been delayed because of the weather."]
  ],
  "出": [
    ["这次检查发现，包装外观虽然正常，但有几个样品的重量超出了规定范围，需要进一步调查原因。", "This inspection found that although the packaging looked normal, several samples were outside the specified weight range and needed further investigation."],
    ["如果设备在运行过程中出现异常声音，操作人员应该马上停止检查，并通知负责人处理。", "If unusual sounds occur while the equipment is running, operators should stop and notify the person in charge immediately."]
  ],
  "已经": [
    ["我已经把所有检查记录整理在同一个文件里，方便团队查看，也能更快找到需要跟进的问题。", "I have already organised all inspection records in one file so the team can review them and find issues that need follow-up more quickly."],
    ["我们已经和供应商确认了新的交货日期，接下来只需要更新内部计划并通知相关部门。", "We have already confirmed the new delivery date with the supplier. The remaining steps are to update the internal plan and notify the relevant departments."]
  ],
  "这样": [
    ["请先把每个步骤的负责人写清楚，这样大家就能知道自己应该在什么时候完成任务。", "Please identify who is responsible for each step so that everyone knows when their task should be completed."],
    ["我习惯把新单词放进自己的例句里，这样复习的时候就能同时记住意思和实际用法。", "I put new words into my own example sentences so that when I review them, I can remember both their meanings and practical usage."]
  ],
  "太": [
    ["这份报告的内容太多了，如果直接发给客户，他们可能不容易找到最重要的结论。", "This report contains too much information, so if we send it to the client as it is, they may struggle to find the key conclusions."],
    ["今天的会议结束得太晚了，我只好把原来安排好的运动时间改到明天。", "Today's meeting ended too late, so I had to move my planned exercise session to tomorrow."]
  ],
  "最": [
    ["对我来说，学习中文最困难的部分不是记住单词，而是听懂别人说话时自然的语速。", "For me, the hardest part of learning Chinese is not memorising words but understanding people speaking at a natural speed."],
    ["在安排这次旅行时，最重要的是先确认交通和住宿，再考虑每天要参观哪些地方。", "When planning this trip, the most important thing is to confirm transport and accommodation before deciding which places to visit each day."]
  ],
  "再": [
    ["请先检查一遍产品标签，确认文字和日期都正确以后，再把样品交给审核人员。", "Please check the product label first and hand the sample to the reviewer only after confirming that the wording and dates are correct."],
    ["如果第一次没有听清楚，不用觉得不好意思，可以请对方再说一遍，慢慢练习就会进步。", "If you do not hear something clearly the first time, do not feel embarrassed. Ask the other person to repeat it; you will improve with practice."]
  ],
  "又": [
    ["今天早上系统又出现了同样的问题，我们已经记录发生的时间，并通知技术人员协助调查。", "The same system problem occurred again this morning. We recorded when it happened and informed the technical team to investigate."],
    ["我本来以为这次可以早点下班，没想到临时又有一项工作需要处理。", "I thought I could finish work early today, but another task unexpectedly came up."]
  ],
  "只": [
    ["这次会议只讨论三个重点，其他需要深入分析的问题会安排在下一次会议中处理。", "This meeting will cover only three key points. Other issues that need deeper analysis will be handled at the next meeting."],
    ["我今天只带了一个背包，所以出发以前必须确认所有需要的东西都已经放进去了。", "I brought only one backpack today, so I need to make sure everything I need is packed before leaving."]
  ],
  "次": [
    ["这是我第一次独立负责整个项目，所以每个阶段结束以后，我都会检查进度并整理遇到的问题。", "This is my first time managing an entire project independently, so I review progress and record issues at the end of each stage."],
    ["上一次会议没有讨论完的问题，我们可以留到这一次继续处理，避免重复解释背景。", "We can continue discussing the issues left unfinished from the previous meeting so we do not need to explain the background again."]
  ],
  "知道": [
    ["我原本不知道这家店需要提前预约，到了现场才发现当天已经没有空位，只好改天再来。", "I did not know this shop required advance reservations. When I arrived, I found there were no spaces left that day, so I had to return another time."],
    ["如果你知道问题发生的具体时间，请先告诉我，这样我们比较容易找到相关的记录。", "If you know exactly when the problem occurred, tell me first so we can find the related records more easily."]
  ],
  "时候": [
    ["有空的时候，我通常会复习当天学过的内容，把容易忘记的表达再读几遍。", "When I have some free time, I usually review what I learned that day and read easily forgotten expressions a few more times."],
    ["小时候我常常跟家人一起旅行，那些经历让我现在还是很喜欢了解不同地方的文化。", "When I was young, I often travelled with my family, and those experiences are one reason I still enjoy learning about different cultures."]
  ],
  "走": [
    ["从地铁站走到办公室大约需要十分钟，沿路有几家便利店，买早餐也很方便。", "It takes about ten minutes to walk from the metro station to the office. There are several convenience stores along the way, which makes buying breakfast easy."],
    ["我们走错了出口，所以多花了十五分钟才找到酒店，出发前最好先确认地图上的位置。", "We took the wrong exit and spent another fifteen minutes finding the hotel, so it is best to check the map before leaving."]
  ],
  "事": [
    ["这件事看起来不复杂，不过在正式开始以前，我们还是应该先确认每个人负责的部分。", "This task does not look complicated, but we should still confirm everyone's responsibilities before getting started."],
    ["工作中遇到事情不要急着下结论，先了解完整情况，再决定应该怎样处理。", "When something happens at work, do not rush to a conclusion. Understand the full situation first, then decide how to handle it."]
  ],
  "就是": [
    ["我一直想找的就是这种可以边听边练习的中文材料，因为它更接近日常生活中的表达。", "This is exactly the kind of Chinese material I have been looking for because it lets me practise while listening and uses more everyday expressions."],
    ["问题的关键就是先确认资料有没有遗漏，其他调整都可以等这个步骤完成以后再安排。", "The key is to confirm whether any information is missing first; the other adjustments can wait until that step is complete."]
  ],
  "后": [
    ["会议结束后，我先把讨论结果整理成邮件，再发给所有需要跟进的人确认。", "After the meeting, I organised the discussion results into an email and sent it to everyone who needed to follow up."],
    ["毕业以后，她先在一家食品公司工作了两年，后来才决定申请海外的研究生课程。", "After graduating, she worked at a food company for two years before deciding to apply for a postgraduate programme overseas."]
  ],
  "时": [
    ["遇到紧急情况时，先确认现场安全，再按照规定通知相关负责人处理。", "When an emergency occurs, confirm that the area is safe first, then notify the person responsible according to the procedure."],
    ["检查产品标签时，除了注意文字和日期，也要确认储存条件有没有写清楚。", "When checking product labels, pay attention not only to the wording and dates but also to whether the storage conditions are clearly stated."]
  ],
  "该": [
    ["根据目前的检查结果，我们该先处理影响最大的项目，再安排其他可以稍后完成的工作。", "Based on the current inspection results, we should handle the issues with the greatest impact first and then schedule the tasks that can wait."],
    ["如果你已经完成今天的工作，就该把记录整理好，方便明天接着处理。", "Once you have finished today's work, you should organise the records so that you can continue tomorrow."]
  ],
  "前": [
    ["出发前请再检查一次护照、车票和酒店资料，避免到了机场才发现少带重要文件。", "Before leaving, check your passport, tickets and hotel details again so you do not discover at the airport that an important document is missing."],
    ["正式开始生产前，操作人员需要确认设备状态正常，并按照要求完成清洁和检查。", "Before production officially starts, operators need to confirm that the equipment is working properly and complete the required cleaning and checks."]
  ],
  "更": [
    ["如果想让这个流程更有效率，我们可以先减少重复记录，再把需要确认的信息集中起来。", "If we want to make this process more efficient, we can reduce duplicate records first and bring the information that needs checking together."],
    ["每天听十分钟中文新闻，虽然时间不长，但长期坚持以后会更容易听懂自然的语速。", "Listening to ten minutes of Chinese news every day does not take long, but consistent practice makes natural speech easier to understand."]
  ],
  "你们": [
    ["你们可以先讨论哪一个方案比较适合目前的情况，最后再把决定告诉我，我会协助安排后续工作。", "You can discuss which option best suits the current situation and tell me your decision afterwards; I will help arrange the next steps."],
    ["如果你们周末有空，我们可以一起去看展览，结束以后再找一家附近的餐厅吃饭。", "If you are free this weekend, we can visit an exhibition together and find a nearby restaurant afterwards."]
  ],
  "怎么": [
    ["我还不太清楚这个功能应该怎么使用，你可以先示范一次，然后让我自己试试看吗？", "I am not quite sure how to use this feature. Could you demonstrate it first and then let me try it myself?"],
    ["遇到不确定的情况时，与其马上猜测原因，不如先确认事实，再决定应该怎么处理。", "When something is uncertain, it is better to confirm the facts before guessing the cause and deciding how to handle it."]
  ],
  "将": [
    ["公司将于下个月开始新的培训计划，所有员工都需要提前确认参加时间，并阅读相关说明。", "The company will start a new training programme next month. All employees need to confirm their attendance and read the relevant instructions in advance."],
    ["完成最后一次检查以后，我们将把结果整理成报告，并发送给相关部门确认。", "After the final inspection, we will organise the results into a report and send it to the relevant departments for confirmation."]
  ],
  "可": [
    ["这个方法可行，不过正式实施以前，我们还需要确认设备条件和相关人员是否已经准备好。", "This method is feasible, but before implementing it we still need to confirm the equipment conditions and whether the relevant people are ready."],
    ["请把可以公开的资料放在共享文件夹里，涉及个人信息的文件则应该另外保存。", "Please put information that can be shared in the common folder, while files containing personal information should be stored separately."]
  ],
  "小": [
    ["虽然这家餐厅的空间比较小，但是菜色选择很多，而且服务人员会主动介绍当天的特色料理。", "Although this restaurant is quite small, it has a wide menu and the staff proactively introduce the day's special dishes."],
    ["我们先从一个小问题开始测试，确认流程没有明显风险以后，再逐步扩大测试范围。", "We will start by testing one small issue and gradually expand the scope after confirming that the process has no obvious risks."]
  ]
};



function isWeakExample(item, pair) {
  const zh = String(pair[0] || "").trim();
  const en = String(pair[1] || "").trim();
  if (!zh || !en || !String(item.h || "") || !zh.includes(String(item.h))) return true;
  const hanziLength = Array.from(zh).filter(function (ch) { return /[\u3400-\u9fff]/.test(ch); }).length;
  if (hanziLength < 7 || en.length < 16) return true;
  if (/^我在学习[“"'‘].+[”"'’][。.!?]?$/u.test(zh)) return true;
  if (/今天的讨论里|重点练习了|老师提醒我们|关键表达|核心位置|口语练习中|我们先理解/u.test(zh)) return true;
  if (/^(?:i['’]?m|i am) learning\s+['"“‘].+['"”’][.!?]?$/i.test(en)) return true;
  if (/this expression|the expression in context|focused on practicing|practicing this expression|key expression|key point|placed this expression|understand this expression/i.test(en)) return true;
  if (/\b(?:surname|old variant|used in)\b/i.test(en) || /^(?:i|he|she|they)\s+(?:to\s+|comes? surname|is to\s+)/i.test(en)) return true;
  if (String(item.h).length === 1 && /learning\s+['"“‘][^'"“”‘’]+['"”’]/i.test(en)) return true;
  return false;
}

function buildFallbackExamplePair(item, seed) {
  const hanzi = String(item.h || "").trim();
  const dictionaryText = String(item.e || "this word").trim();
  const firstReading = dictionaryText.split(/\s*\|\s*/)[0].trim();
  const fullMeaning = firstReading.replace(/^[^:]+:\s*/, "").trim() || dictionaryText;
  const meaning = fullMeaning.split(/[;；]/)[0].replace(/^\([^)]*\)\s*/, "").replace(/[.;,]+$/, "").trim() || "this word";
  const meaningLower = fullMeaning.toLowerCase();
  const idx = seededValue(hanzi, Number(seed || 0) + 31) % 5;
  const pick = function (examples) { return examples[idx % examples.length]; };

  if (/surname/i.test(meaningLower) && !/;/.test(meaningLower)) {
    return pick([
      ["我在大学时认识了一位姓“" + hanzi + "”的同学，后来我们虽然去了不同的城市，还是经常保持联系。", "I met a classmate with the surname " + hanzi + " at university. Although we later moved to different cities, we stayed in touch."],
      ["这封邮件是姓“" + hanzi + "”的经理发来的，我想先确认一下他负责的是哪一个部门。", "This email came from a manager surnamed " + hanzi + ". I would like to confirm which department he is responsible for."]
    ]);
  }

  if (/particle|interjection|pronoun|preposition|conjunction|auxiliary|classifier|measure word|suffix|prefix|exclamation|modal word|grammatical marker/i.test(meaningLower)) {
    return pick([
      ["我在听别人讲话时，特别留意“" + hanzi + "”的用法，因为它会影响整句话的意思和语气。", "When listening to others speak, I pay special attention to how “" + meaning + "” is used because it can affect the meaning and tone of the whole sentence."],
      ["如果不确定“" + hanzi + "”应该放在哪里，可以先看几个真实例句，再试着自己造句。", "If you are unsure where “" + meaning + "” should go, look at a few authentic examples first and then try making your own sentence."],
      ["老师让我们把“" + hanzi + "”放进不同的句子里，比较它在上下文中的意思有什么变化。", "The teacher asked us to put “" + meaning + "” into different sentences and compare how its meaning changes with the context."],
      ["我以前常常把“" + hanzi + "”和另一个相似的表达弄混，现在会先看完整句子再判断。", "I used to confuse “" + meaning + "” with a similar expression, but now I look at the whole sentence before deciding."]
    ]);
  }

  if (/^to\s+/i.test(meaning) || /\bverb\b|\(v[ti]?\)/i.test(meaningLower)) {
    const action = meaning.replace(/^to\s+/i, "");
    return pick([
      ["他没有马上" + hanzi + "，而是先了解事情的来龙去脉，再决定下一步应该怎么做。", "He did not " + action + " immediately. He first learned what had happened before deciding what to do next."],
      ["为了避免以后出现问题，我们应该先" + hanzi + "，并把重要的过程和结果记录下来。", "To avoid future problems, we should " + action + " first and record the important steps and results."],
      ["如果你准备" + hanzi + "，最好先确认时间、地点和需要准备的资料，以免临时手忙脚乱。", "If you plan to " + action + ", confirm the time, place and required materials in advance so you are not rushing at the last minute."],
      ["每次开始" + hanzi + "以前，她都会先整理好需要的东西，这样整个过程会比较顺利。", "Before she starts to " + action + ", she organises everything she needs so the whole process goes more smoothly."]
    ]);
  }

  if (/adjective|\(adj\.?\)|\bhappy\b|\bsad\b|\btired\b|\bbusy\b|\bexpensive\b|\bcheap\b|\bbeautiful\b|\bimportant\b|\bdifficult\b|\beasy\b|\bcomfortable\b|\bconvenient\b|\binteresting\b|\bquiet\b|\bnoisy\b|\bhot\b|\bcold\b|\bwarm\b|\bcool\b/i.test(meaningLower)) {
    const isFeeling = /happy|sad|tired|busy|worried|angry|excited|nervous|surprised|sleepy/i.test(meaningLower);
    const isWeather = /hot|cold|warm|cool|sunny|rainy|windy|pleasant|nice|bad weather/i.test(meaningLower);
    if (isFeeling) return pick([
      ["听完医生的解释以后，她看起来没有刚才那么" + hanzi + "了，也终于愿意和家人讨论自己的情况。", "After hearing the doctor's explanation, she seemed less " + meaning + " and was finally willing to discuss her situation with her family."],
      ["虽然今天的事情很多，但他还是保持得很" + hanzi + "，一项一项地完成了原来的计划。", "Although he had a lot to do today, he stayed " + meaning + " and completed the original plan one task at a time."],
      ["如果你觉得" + hanzi + "，就先休息一下，不用勉强自己把所有事情都做完。", "If you feel " + meaning + ", take a break first. You do not have to force yourself to finish everything."],
      ["和老朋友聊了一晚上以后，我的心情变得轻松又" + hanzi + "，连回家的路都觉得特别短。", "After chatting with an old friend all evening, I felt relaxed and " + meaning + "; even the walk home seemed short."]
    ]);
    if (isWeather) return pick([
      ["天气预报说下午会变得更" + hanzi + "，出门前记得看看情况，并带上合适的衣服。", "The forecast says it will become more " + meaning + " this afternoon, so check before going out and wear suitable clothes."],
      ["早上的天气还不错，没想到中午以后突然变得这么" + hanzi + "，我们只好把户外活动改到室内。", "The weather was pleasant in the morning, but it unexpectedly became so " + meaning + " after noon that we had to move the outdoor activity indoors."],
      ["这里一年四季都比较" + hanzi + "，所以吸引了不少游客，也适合安排户外活动。", "It is relatively " + meaning + " here throughout the year, attracting many visitors and making it suitable for outdoor activities."],
      ["如果明天还是这么" + hanzi + "，我们就把原来的行程往后调整，避免大家在路上遇到麻烦。", "If it is still this " + meaning + " tomorrow, we will postpone the original plan to avoid trouble during the journey."]
    ]);
    return pick([
      ["比较了几个方案以后，我们觉得这个安排更" + hanzi + "，也比较符合目前的实际情况。", "After comparing several options, we felt this arrangement was more " + meaning + " and better suited to the current situation."],
      ["对第一次来这里的人来说，清楚的指示特别" + hanzi + "，可以减少找路时浪费的时间。", "Clear directions are especially " + meaning + " for first-time visitors because they reduce the time spent finding the way."],
      ["我原本没有太大期待，实际体验却比想象中" + hanzi + "，所以很愿意再来一次。", "I did not have high expectations, but the actual experience was more " + meaning + " than I imagined, so I would gladly return."],
      ["如果想让结果更" + hanzi + "，我们还需要检查几个细节，不能只看最后的数据。", "If we want a more " + meaning + " result, we still need to check several details rather than looking only at the final data."]
    ]);
  }

  const tangible = /water|food|book|car|vehicle|machine|tool|phone|computer|bag|pen|paper|door|house|home|key|ticket|clothes|fruit|animal|cat|dog|road|table|chair|product|document|money|flower|tree/i.test(meaningLower);
  if (tangible) {
    return pick([
      ["出门以前，我先确认有没有带上" + hanzi + "，以免到了目的地以后才发现忘记了。", "Before leaving, I check that I have brought " + meaning + " so I do not discover I have forgotten it after arriving."],
      ["我把" + hanzi + "放在一个容易找到的地方，等一下需要使用时就不用重新整理东西。", "I put the " + meaning + " somewhere easy to find so I will not have to search through everything when I need it."],
      ["昨天整理房间时，我发现原来还有一个" + hanzi + "可以继续使用，不需要马上买新的。", "While tidying the room yesterday, I found that there was still a " + meaning + " I could use, so there was no need to buy a new one."]
    ]);
  }

  return pick([
    ["在讨论这个项目时，我们需要特别考虑" + hanzi + "，因为它可能会影响成本、时间和最后的结果。", "When discussing this project, we need to consider " + meaning + " because it may affect the cost, timing and final result."],
    ["这份资料提到了" + hanzi + "，我想先了解它的具体含义，再判断它和目前的问题有没有关系。", "This document mentions " + meaning + ". I want to understand exactly what it means before deciding whether it is related to the current issue."],
    ["我最近在学习" + hanzi + "相关的内容，发现它在不同场合会有不同的特点和用法。", "I have recently been studying topics related to " + meaning + " and found that it can have different features and uses in different situations."],
    ["他在报告中详细介绍了" + hanzi + "，也解释了为什么这件事值得团队继续关注。", "He explained " + meaning + " in detail in the report and also described why the team should continue paying attention to it."]
  ]);
}

function getVariedExamplePair(item, seed) {
  const hanzi = String(item.h || "").trim();
  const pair = [String(item.xz || "").trim(), String(item.xe || "").trim()];
  const hanziCount = Array.from(pair[0]).filter(function (ch) { return /[\u3400-\u9fff]/.test(ch); }).length;
  const longBank = LONG_EXAMPLE_OVERRIDES[hanzi];
  const bank = CRITICAL_EXAMPLE_OVERRIDES[hanzi] || HIGH_FREQUENCY_EXAMPLE_OVERRIDES[hanzi] || REAL_LIFE_EXAMPLE_OVERRIDES[hanzi] || longBank || EXAMPLE_BANK[hanzi];
  const weak = isWeakExample(item, pair);
  if (Array.isArray(bank) && bank.length && (weak || hanziCount < 18 || state.exampleSeed > 0)) {
    const idx = seededValue(hanzi + ":" + String(seed || 0), state.exampleSeed + 1) % bank.length;
    return bank[idx];
  }
  if (weak) return buildFallbackExamplePair(item, seed);
  return pair;
}

function makeSentenceCloze(sentence, target) {
  const text = String(sentence || "");
  const word = String(target || "");
  const index = word ? text.indexOf(word) : -1;
  if (index < 0) return text;
  return text.slice(0, index) + "＿＿＿" + text.slice(index + word.length);
}


function prepareSentenceWordIndex() {
  const index = new Map();
  const words = new Map();
  (state.vocab || []).forEach(function (item) {
    const hanzi = String(item && item.h || "").trim();
    if (!hanzi || !/[\u3400-\u9fff]/.test(hanzi) || !String(item.e || "").trim()) return;
    if (!words.has(hanzi)) words.set(hanzi, item);
  });
  words.forEach(function (item, hanzi) {
    const first = Array.from(hanzi)[0];
    if (!index.has(first)) index.set(first, []);
    index.get(first).push(item);
  });
  index.forEach(function (items) {
    items.sort(function (a, b) {
      return Array.from(String(b.h)).length - Array.from(String(a.h)).length ||
        Number(a.f || 999999) - Number(b.f || 999999);
    });
  });
  state.sentenceWordMap = words;
  state.sentenceWordsByFirst = index;
}

function interactiveSentenceMarkup(sentence) {
  const chars = Array.from(String(sentence || ""));
  const pieces = [];
  let i = 0;
  while (i < chars.length) {
    const ch = chars[i];
    if (/[\u3400-\u9fff]/.test(ch)) {
      const candidates = state.sentenceWordsByFirst.get(ch) || [];
      let match = null;
      for (const candidate of candidates) {
        const target = Array.from(String(candidate.h));
        if (target.length <= chars.length - i && target.every(function (letter, offset) {
          return chars[i + offset] === letter;
        })) {
          match = candidate;
          break;
        }
      }
      if (match) {
        const token = escapeHtml(match.h);
        pieces.push('<button type="button" class="sentence-token" data-sentence-word="' + token +
          '" title="Select to see pinyin and meaning" aria-label="Explain ' + token + '">' + token + '</button>');
        i += Array.from(String(match.h)).length;
      } else {
        pieces.push('<span class="sentence-plain">' + escapeHtml(ch) + '</span>');
        i += 1;
      }
    } else {
      pieces.push('<span class="sentence-plain">' + escapeHtml(ch) + '</span>');
      i += 1;
    }
  }
  return '<div class="interactive-sentence"><div class="interactive-sentence-line">' + pieces.join("") + '</div></div>';
}

let sentencePopoverAnchor = null;
let sentencePopoverPinned = false;
let sentencePopoverHideTimer = null;

function ensureSentenceWordPopover() {
  let popover = document.getElementById("sentence-word-popover");
  if (popover) return popover;
  popover = document.createElement("div");
  popover.id = "sentence-word-popover";
  popover.className = "sentence-word-popover";
  popover.setAttribute("role", "dialog");
  popover.setAttribute("aria-label", "Chinese word meaning");
  popover.setAttribute("aria-live", "polite");
  popover.hidden = true;
  popover.addEventListener("pointerenter", cancelSentenceWordPopoverHide);
  popover.addEventListener("pointerleave", scheduleSentenceWordPopoverHide);
  document.body.appendChild(popover);
  return popover;
}

function cancelSentenceWordPopoverHide() {
  if (sentencePopoverHideTimer) {
    clearTimeout(sentencePopoverHideTimer);
    sentencePopoverHideTimer = null;
  }
}

function scheduleSentenceWordPopoverHide() {
  cancelSentenceWordPopoverHide();
  if (sentencePopoverPinned) return;
  sentencePopoverHideTimer = setTimeout(function () {
    hideSentenceWordPopover();
  }, 180);
}

function positionSentenceWordPopover() {
  const popover = document.getElementById("sentence-word-popover");
  const anchor = sentencePopoverAnchor;
  if (!popover || popover.hidden || !anchor || !anchor.isConnected) return;
  const rect = anchor.getBoundingClientRect();
  const margin = 12;
  const width = popover.offsetWidth || 300;
  const height = popover.offsetHeight || 130;
  let left = rect.left + rect.width / 2 - width / 2;
  left = Math.max(margin, Math.min(left, window.innerWidth - width - margin));
  const canFitAbove = rect.top - height - 13 >= margin;
  let top = canFitAbove ? rect.top - height - 13 : rect.bottom + 13;
  let below = !canFitAbove;
  if (top + height > window.innerHeight - margin) {
    top = Math.max(margin, window.innerHeight - height - margin);
  }
  popover.classList.toggle("is-below", below);
  const arrowLeft = Math.max(18, Math.min(rect.left + rect.width / 2 - left, width - 18));
  popover.style.setProperty("--popover-arrow-left", arrowLeft + "px");
  popover.style.left = Math.round(left) + "px";
  popover.style.top = Math.round(top) + "px";
}

function hideSentenceWordPopover() {
  cancelSentenceWordPopoverHide();
  const popover = document.getElementById("sentence-word-popover");
  if (popover) popover.hidden = true;
  if (sentencePopoverAnchor) sentencePopoverAnchor.classList.remove("active");
  sentencePopoverAnchor = null;
  sentencePopoverPinned = false;
}

function showSentenceWord(token, pin) {
  const hanzi = token && token.dataset ? token.dataset.sentenceWord : "";
  const item = state.sentenceWordMap.get(hanzi);
  if (!item || !token) return;
  if (!pin && sentencePopoverPinned) return;
  cancelSentenceWordPopoverHide();

  if (pin && sentencePopoverPinned && sentencePopoverAnchor === token) {
    hideSentenceWordPopover();
    return;
  }
  if (sentencePopoverAnchor) sentencePopoverAnchor.classList.remove("active");
  sentencePopoverAnchor = token;
  sentencePopoverPinned = Boolean(pin);
  token.classList.add("active");

  const popover = ensureSentenceWordPopover();
  popover.innerHTML =
    '<div class="sentence-popover-header"><span class="sentence-popover-avatar" aria-hidden="true">汉</span>' +
      '<span class="sentence-popover-heading"><strong>Word helper</strong><small>Hanzi · Pinyin · Meaning</small></span>' +
      '<button type="button" class="sentence-popover-close" aria-label="Close word popup">×</button>' +
    '</div>' +
    '<div class="sentence-popover-main"><span class="sentence-popover-hanzi">' + escapeHtml(item.h) + '</span>' +
      '<span class="sentence-popover-pinyin">' + escapeHtml(item.p || "Pinyin unavailable") + '</span>' +
    '</div>' +
    '<div class="sentence-popover-meaning">' + dictionaryMeaningHTML(item, { compact: false }) + '</div>' +
    '<div class="sentence-popover-footer"><span>' + (sentencePopoverPinned ? "Click the word again or × to close" : "Move away to dismiss · Click to keep open") + '</span>' +
      '<button type="button" class="sentence-popover-listen" aria-label="Listen to pronunciation">🔊 Listen</button></div>';
  popover.hidden = false;
  positionSentenceWordPopover();
}



function initChips(containerId, values, selectedSet, renderLabel) {
  const container = $(containerId);
  container.innerHTML = "";
  values.forEach((value) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip ${selectedSet.has(String(value)) ? "active" : ""}`;
    btn.textContent = renderLabel(value);
    btn.addEventListener("click", () => {
      const key = String(value);
      if (selectedSet.has(key)) selectedSet.delete(key);
      else selectedSet.add(key);
      if (selectedSet.size === 0) selectedSet.add(key);
      btn.classList.toggle("active", selectedSet.has(key));
      applyFilters();
    });
    container.appendChild(btn);
  });
}

function applyFilters() {
  const keyword = normalize($("filter-keyword").value);
  const family = normalize($("filter-family").value);
  const sortMode = $("filter-sort").value;

  let rows = state.vocab.filter((item) => {
    if (!state.selectedLevels.has(String(item.v))) return false;
    if (!state.selectedHsk.has(hskKey(item))) return false;
    if (!state.selectedLengths.has(lengthKey(item))) return false;

    if (keyword) {
      const haystack = normalize(`${item.h} ${item.p} ${item.pk} ${item.e}`);
      if (!haystack.includes(keyword)) return false;
    }

    if (family) {
      const hanziHit = String(item.h).includes(family);
      const pinyinHit = normalize(`${item.p} ${item.pk}`).includes(family);
      if (!hanziHit && !pinyinHit) return false;
    }

    return true;
  });

  rows.sort((a, b) => {
    if (sortMode === "hanzi") return String(a.h).localeCompare(String(b.h), "zh-Hans-CN");
    if (sortMode === "frequency") return Number(a.f || 999999) - Number(b.f || 999999);
    if (sortMode === "proficiency") return Number(a.v || 0) - Number(b.v || 0) || Number(a.f || 999999) - Number(b.f || 999999);
    return String(a.pk || a.p).localeCompare(String(b.pk || b.p));
  });

  if (state.shuffleSeed) {
    rows = [...rows].sort((a, b) => seededValue(a.h, state.shuffleSeed) - seededValue(b.h, state.shuffleSeed));
  }

  state.filtered = rows;
  state.page = 1;
  renderAll();
}

function displayRows() {
  const showAll = $("filter-showall").checked;
  const maxRows = Math.max(20, Number($("filter-maxrows").value || 200));
  return showAll ? state.filtered : state.filtered.slice(0, maxRows);
}

function renderMetrics() {
  const rows = state.filtered;
  const metrics = [
    ["Filtered Words", rows.length.toLocaleString()],
    ["1-char", rows.filter((x) => x.c === 1).length.toLocaleString()],
    ["2-char", rows.filter((x) => x.c === 2).length.toLocaleString()],
    ["3+ char", rows.filter((x) => x.c >= 3).length.toLocaleString()],
  ];
  $("vocab-metrics").innerHTML = metrics
    .map(([label, value]) => `<div class="metric-card"><div class="metric-value">${value}</div><div class="metric-label">${label}</div></div>`)
    .join("");
}

function renderTable() {
  const rows = displayRows();
  const totalPages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  state.page = Math.min(state.page, totalPages);
  const start = (state.page - 1) * PAGE_SIZE;
  const pageRows = rows.slice(start, start + PAGE_SIZE);

  $("vocab-tbody").innerHTML = pageRows
    .map((item, index) => {
      const examplePair = getVariedExamplePair(item, state.exampleSeed + start + index);
      return "<tr>" +
        '<td class="col-hanzi">' + escapeHtml(item.h) + '</td>' +
        '<td class="col-pinyin">' + escapeHtml(item.p) + '</td>' +
        '<td class="dict-meaning-cell">' + dictionaryMeaningHTML(item) + '</td>' +
        '<td>' + escapeHtml(item.c) + '</td>' +
        '<td>' + escapeHtml(item.v) + '</td>' +
        '<td>' + (item.l == null ? "N/A" : escapeHtml(item.l)) + '</td>' +
        '<td>' + interactiveSentenceMarkup(examplePair[0]) + '</td>' +
        '<td>' + escapeHtml(examplePair[1]) + '</td>' +
      '</tr>';
    })
    .join("");

  const pages = [];
  const windowStart = Math.max(1, state.page - 3);
  const windowEnd = Math.min(totalPages, state.page + 3);
  for (let i = windowStart; i <= windowEnd; i += 1) pages.push(i);

  $("vocab-pagination").innerHTML = [
    `<button class="page-btn" data-page="${Math.max(1, state.page - 1)}">Prev</button>`,
    ...pages.map((p) => `<button class="page-btn ${p === state.page ? "active" : ""}" data-page="${p}">${p}</button>`),
    `<button class="page-btn" data-page="${Math.min(totalPages, state.page + 1)}">Next</button>`,
  ].join("");

  document.querySelectorAll(".page-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.page = Number(btn.dataset.page);
      renderTable();
    });
  });
}

function renderStroke() {
  const picker = $("stroke-picker");
  const singles = state.filtered.filter((item) => item.c === 1).slice(0, 700);
  const current = picker.value || singles[0]?.h || "你";
  picker.innerHTML = singles
    .map((item) => `<option value="${escapeHtml(item.h)}"${item.h === current ? " selected" : ""}>${escapeHtml(item.h)} - ${escapeHtml(item.p)} - ${escapeHtml(dictionaryMeaningText(item)).slice(0, 80)}</option>`)
    .join("");
  renderStrokeChar(extractFirstHanzi($("stroke-custom").value) || picker.value || "你");
}

function extractFirstHanzi(text) {
  const match = String(text || "").match(/[\u4e00-\u9fff]/);
  return match ? match[0] : "";
}

function renderStrokeChar(char) {
  const info = state.vocab.find((item) => item.h === char) || {};
  $("stroke-info").innerHTML = `<strong>${escapeHtml(char)}</strong> ${escapeHtml(info.p || "")} ${info.e ? `- ${escapeHtml(info.e)}` : ""}`;
  $("stroke-widget").innerHTML = `<div class="stroke-board-area">
    <div id="stroke-board-el"></div>
    <div class="stroke-btn-row">
      <button class="btn btn-secondary" id="stroke-animate">Animate</button>
      <button class="btn btn-secondary" id="stroke-quiz">Quiz</button>
      <button class="btn btn-secondary" id="stroke-reset">Reset</button>
    </div>
    <div class="stroke-status-text" id="stroke-status">Use the buttons to study stroke order.</div>
  </div>`;

  if (!window.HanziWriter) {
    $("stroke-status").textContent = "Stroke writer library did not load.";
    return;
  }

  const writer = HanziWriter.create("stroke-board-el", char, {
    width: 240,
    height: 240,
    padding: 10,
    showOutline: true,
    strokeAnimationSpeed: 1,
    delayBetweenStrokes: 180,
  });

  $("stroke-animate").addEventListener("click", () => writer.animateCharacter());
  $("stroke-quiz").addEventListener("click", () => {
    $("stroke-status").textContent = "Draw the character in the correct stroke order.";
    writer.quiz({
      onMistake: () => ($("stroke-status").textContent = "Close. Try that stroke again."),
      onCorrectStroke: () => ($("stroke-status").textContent = "Good stroke."),
      onComplete: () => ($("stroke-status").textContent = "Complete."),
    });
  });
  $("stroke-reset").addEventListener("click", () => {
    writer.showCharacter();
    $("stroke-status").textContent = "Reset.";
  });

  const related = state.vocab.filter((item) => String(item.h).includes(char)).slice(0, 18);
  $("stroke-related").innerHTML = `<h3>Related Words</h3><div class="dd-bank">${related
    .map((item) => `<span class="dd-token">${escapeHtml(item.h)} ${escapeHtml(item.p)}</span>`)
    .join("")}</div>`;
}


function readingCategoryList() {
  const categories = new Map();
  state.readings.forEach(function (item) {
    if (!categories.has(item.categoryId)) {
      categories.set(item.categoryId, {
        id: item.categoryId, name: item.category, icon: item.icon,
        description: item.categoryDescription || ""
      });
    }
  });
  return Array.from(categories.values());
}

function renderReadingHome() {
  const categories = readingCategoryList();
  $("convo-ref").innerHTML =
    '<div class="reading-home-hero"><div><span class="reading-kicker">MANDARIN KNOWLEDGE LIBRARY</span>' +
      '<h3>Learn something new in 中文</h3>' +
      '<p>Explore longer readings about the internet, computers, travel, history and more. Tap underlined words for definitions.</p>' +
    '</div><div class="reading-home-symbol" aria-hidden="true">知</div></div>' +
    '<div class="reading-section-heading"><h3>Explore categories</h3><span>' + categories.length + ' collections</span></div>' +
    '<div class="reading-category-grid">' + categories.map(function (category) {
      const count = state.readings.filter(function (item) { return item.categoryId === category.id; }).length;
      return '<button type="button" class="topic-card reading-category-card" data-reading-category="' + escapeHtml(category.id) + '">' +
        '<span class="topic-card-top"><span class="topic-icon" aria-hidden="true">' + escapeHtml(category.icon) + '</span>' +
        '<span class="topic-level topic-level-intermediate">' + count + ' readings</span></span>' +
        '<span class="topic-name">' + escapeHtml(category.name) + '</span>' +
        '<span class="topic-count">' + escapeHtml(category.description) + '</span>' +
        '<span class="reading-card-link">Explore readings →</span></button>';
    }).join("") + '</div>';
  $("convo-ref").querySelectorAll("[data-reading-category]").forEach(function (button) {
    button.addEventListener("click", function () { renderReadingCategory(button.dataset.readingCategory); });
  });
}

function renderReadingCategory(categoryId) {
  const category = readingCategoryList().find(function (item) { return item.id === categoryId; });
  const articles = state.readings.filter(function (item) { return item.categoryId === categoryId; });
  if (!category || !articles.length) return renderReadingHome();
  $("convo-ref").innerHTML =
    '<div class="reading-back-row"><button type="button" class="learn-back" id="reading-back-home" aria-label="Back to categories">‹</button><span>Knowledge library</span></div>' +
    '<div class="reading-category-hero"><span class="topic-icon" aria-hidden="true">' + escapeHtml(category.icon) + '</span>' +
      '<div><h3>' + escapeHtml(category.name) + '</h3><p>' + escapeHtml(category.description) + '</p></div></div>' +
    '<div class="reading-section-heading"><h3>Choose a reading</h3><span>' + articles.length + ' articles</span></div>' +
    '<div class="reading-article-grid">' + articles.map(function (item) {
      return '<button type="button" class="topic-card reading-article-card" data-reading-id="' + escapeHtml(item.id) + '">' +
        '<span class="reading-article-meta">' + escapeHtml(item.level) + ' · ' + item.paragraphs.length + ' paragraphs</span>' +
        '<span class="topic-name">' + escapeHtml(item.title) + '</span>' +
        '<span class="topic-count">' + escapeHtml(item.summary) + '</span>' +
        '<span class="reading-card-link">Start reading →</span></button>';
    }).join("") + '</div>';
  $("reading-back-home").addEventListener("click", renderReadingHome);
  $("convo-ref").querySelectorAll("[data-reading-id]").forEach(function (button) {
    button.addEventListener("click", function () { renderReadingArticle(button.dataset.readingId); });
  });
}

function renderReadingArticle(articleId) {
  const article = state.readings.find(function (item) { return item.id === articleId; });
  if (!article) return renderReadingHome();
  const chinese = article.paragraphs.map(function (paragraph) {
    return '<div class="reading-paragraph">' + interactiveSentenceMarkup(paragraph) + '</div>';
  }).join("");
  const english = article.translation.map(function (paragraph) {
    return '<p>' + escapeHtml(paragraph) + '</p>';
  }).join("");
  const spokenText = article.paragraphs.join(" ");
  $("convo-ref").innerHTML =
    '<div class="reading-back-row"><button type="button" class="learn-back" id="reading-back-category" aria-label="Back to readings">‹</button><span>' + escapeHtml(article.category) + '</span></div>' +
    '<article class="reading-detail-card"><div class="reading-article-meta"><span>' + escapeHtml(article.level) + ' reading</span><span>' + article.paragraphs.length + ' sections</span></div>' +
      '<h3 class="reading-detail-title">' + escapeHtml(article.title) + '</h3><p class="reading-detail-summary">' + escapeHtml(article.summary) + '</p>' +
      '<div class="reading-action-row"><button type="button" class="btn btn-secondary" id="reading-listen">🔊 Listen to passage</button>' +
        '<button type="button" class="btn btn-secondary" id="reading-toggle-translation">Hide English</button></div>' +
      '<div class="reading-chinese" lang="zh-CN">' + chinese + '</div>' +
      '<div id="reading-translation" class="reading-translation"><h4>English translation</h4>' + english + '</div>' +
      '<p class="reading-hint">Tap any dotted-underlined word to see its Hanzi, pinyin and English meaning. Use the speaker button to hear the full passage.</p></article>';
  $("reading-back-category").addEventListener("click", function () { renderReadingCategory(article.categoryId); });
  $("reading-listen").addEventListener("click", function () { speakMandarinText(spokenText, 0.82, "zh-CN"); });
  $("reading-toggle-translation").addEventListener("click", function () {
    const translation = $("reading-translation");
    const hidden = !translation.classList.contains("translation-hidden");
    translation.classList.toggle("translation-hidden", hidden);
    $("reading-toggle-translation").textContent = hidden ? "Show English" : "Hide English";
  });
}

async function loadReadingLibrary() {
  $("convo-ref").innerHTML = '<div class="reading-loading">Loading reading library…</div>';
  try {
    const response = await fetch("data/readings.json");
    if (!response.ok) throw new Error("Could not load the reading library.");
    state.readings = await response.json();
    renderReadingHome();
  } catch (error) {
    $("convo-ref").innerHTML = '<p class="panel-desc">' + escapeHtml(error.message) + '</p>';
  }
}


function renderDragPractice() {
  const practiceSets = [
    [
      ["你现在 ___ 吗？", "有空", "Are you free now?"],
      ["我想 ___ 一下这个计划。", "问", "I want to ask about this plan."],
      ["明天 ___ 去吗？", "一起", "Do you want to go together tomorrow?"],
      ["我们八点在 ___ 见。", "地铁站", "Let's meet at the subway station at eight."]
    ],
    [
      ["你好，我想 ___ 一杯咖啡。", "要", "Hello, I'd like to order a coffee."],
      ["这个菜有一点儿 ___。", "辣", "This dish is a little spicy."],
      ["请给我一杯 ___。", "水", "Please give me a glass of water."],
      ["味道很好，谢谢你的 ___。", "推荐", "It tastes great. Thanks for the recommendation."]
    ],
    [
      ["这件衣服多少钱？可以 ___ 一点儿吗？", "便宜", "How much is this? Could it be a little cheaper?"],
      ["我可以 ___ 一下吗？", "试", "Can I try it on?"],
      ["你有大一点儿的 ___ 吗？", "尺寸", "Do you have a larger size?"],
      ["我只是看看，___。", "谢谢", "I'm just looking, thank you."]
    ],
    [
      ["请问，地铁站怎么 ___？", "走", "Excuse me, how do I get to the subway station?"],
      ["一直往前走，然后 ___。", "左转", "Go straight, then turn left."],
      ["请问，这里可以 ___ 吗？", "打车", "Excuse me, can I get a taxi here?"],
      ["到机场要多长 ___？", "时间", "How long does it take to get to the airport?"]
    ],
    [
      ["你周末有什么 ___？", "安排", "What are your plans for the weekend?"],
      ["我打算跟朋友去 ___。", "爬山", "I plan to go hiking with friends."],
      ["听起来很 ___！", "不错", "That sounds pretty good!"],
      ["我们下次 ___ 一起吃饭吧。", "可以", "We can have a meal together next time."]
    ],
    [
      ["我今天有点儿 ___，想早点休息。", "累", "I'm a little tired today and want to rest early."],
      ["你平时喜欢做 ___？", "什么", "What do you like to do in your free time?"],
      ["我正在 ___ 中文。", "学习", "I'm studying Chinese."],
      ["你说得很 ___，继续加油！", "好", "You're speaking well. Keep it up!"]
    ]
  ];
  const rows = practiceSets[Math.floor(Math.random() * practiceSets.length)];
  const bank = shuffleList(rows.map(function (row) { return row[1]; }));
  $("convo-drag").innerHTML = makeDragDrop("daily-drag", "Fresh mini challenge", rows, bank);
  wireDragDrop("daily-drag");
}

function makeDragDrop(id, title, rows, bank) {
  return `<div class="dd-wrap" id="${id}">
    <div class="dd-toolbar"><strong>${escapeHtml(title)}</strong><button class="btn btn-secondary dd-check">Check</button><span class="dd-tip">Drag a word, or tap it and then tap a blank.</span></div>
    <div class="dd-sentences">${rows
      .map(([text, answer, hint], idx) => `<div class="dd-row">
        <div class="dd-hint-english">${escapeHtml(hint)}</div>
        <div class="dd-line"><span class="dd-line-no">${idx + 1}.</span>${escapeHtml(text).replace("___", `<span class="dd-slot" data-answer="${escapeHtml(answer)}" tabindex="0" role="button" aria-label="Blank for answer ${idx + 1}"></span>`)}</div>
      </div>`)
      .join("")}</div>
    <div class="dd-bank-label">Word Bank</div>
    <div class="dd-bank">${bank.map((word) => `<span class="dd-token" draggable="true" tabindex="0" role="button" aria-pressed="false" title="Tap to select">${escapeHtml(word)}</span>`).join("")}</div>
    <div class="dd-result"></div>
  </div>`;
}


function wireDragDrop(id) {
  const root = $(id);
  const bank = root.querySelector(".dd-bank");
  let dragged = null;
  let selectedToken = null;

  function clearSelected() {
    if (selectedToken) {
      selectedToken.classList.remove("selected");
      selectedToken.setAttribute("aria-pressed", "false");
    }
    selectedToken = null;
  }

  function placeToken(slot, token) {
    if (!token) return;
    const existing = slot.querySelector(".dd-token");
    if (existing && existing !== token) bank.appendChild(existing);
    slot.classList.remove("correct", "wrong", "over");
    slot.replaceChildren(token);
    clearSelected();
  }

  root.querySelectorAll(".dd-token").forEach(function (token) {
    token.addEventListener("dragstart", function () { dragged = token; });
    token.addEventListener("dragend", function () { dragged = null; });
    token.addEventListener("click", function (event) {
      event.stopPropagation();
      const oldParent = token.parentElement;
      if (oldParent && oldParent.classList.contains("dd-slot")) {
        bank.appendChild(token);
        oldParent.classList.remove("correct", "wrong");
        clearSelected();
        return;
      }
      clearSelected();
      selectedToken = token;
      token.classList.add("selected");
      token.setAttribute("aria-pressed", "true");
    });
    token.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        token.click();
      }
    });
  });

  root.querySelectorAll(".dd-slot").forEach(function (slot) {
    slot.addEventListener("dragover", function (event) {
      event.preventDefault();
      slot.classList.add("over");
    });
    slot.addEventListener("dragleave", function () { slot.classList.remove("over"); });
    slot.addEventListener("drop", function (event) {
      event.preventDefault();
      if (dragged) placeToken(slot, dragged);
    });
    slot.addEventListener("click", function () {
      if (selectedToken) placeToken(slot, selectedToken);
    });
    slot.addEventListener("keydown", function (event) {
      if ((event.key === "Enter" || event.key === " ") && selectedToken) {
        event.preventDefault();
        placeToken(slot, selectedToken);
      }
    });
  });

  root.querySelector(".dd-check").addEventListener("click", function () {
    let correct = 0;
    const slots = Array.from(root.querySelectorAll(".dd-slot"));
    slots.forEach(function (slot) {
      const token = slot.querySelector(".dd-token");
      const text = token ? token.textContent.trim() : "";
      const ok = text === slot.dataset.answer;
      slot.classList.toggle("correct", ok);
      slot.classList.toggle("wrong", !ok);
      if (ok) correct += 1;
    });
    root.querySelector(".dd-result").textContent = correct + "/" + slots.length + " correct";
  });
}


const HSK_CONNECTORS = [
  { value: "因为……所以……", parts: ["因为", "所以"], prompt: "Explain why you want to learn Mandarin and what you hope to achieve." },
  { value: "虽然……但是……", parts: ["虽然", "但是"], prompt: "Describe something that is difficult but still worth doing." },
  { value: "如果……就……", parts: ["如果", "就"], prompt: "Describe what you would do if you had a free weekend." },
  { value: "不但……而且……", parts: ["不但", "而且"], prompt: "Describe two benefits of learning another language." },
  { value: "一边……一边……", parts: ["一边", "一边"], prompt: "Describe two things you sometimes do at the same time." }
];

function renderHskIntro() {
  $("hsk-test-area").innerHTML =
    '<div class="hsk-ready-card"><span class="hsk-ready-icon">测</span><div>' +
      '<h3>Choose your level and test yourself</h3>' +
      '<p>Each question hides one part of the vocabulary table. Fill in the missing Hanzi, pinyin or English meaning. Finish with a sentence-writing challenge using a Chinese connector.</p>' +
    '</div></div>';
}

function startHskTest() {
  const level = $("hsk-level").value;
  const focus = $("hsk-focus").value;
  const count = Number($("hsk-count").value || 15);
  const levelNumber = level === "7-9" ? 7 : Number(level);
  const unique = new Map();
  state.vocab.forEach(function (item) {
    if (Number(item.l) !== levelNumber || !item.h || !item.p || !item.e) return;
    if (!unique.has(item.h)) unique.set(item.h, item);
  });
  const pool = Array.from(unique.values());
  if (!pool.length) {
    $("hsk-test-area").innerHTML = '<p class="panel-desc">No vocabulary is available for this HSK level.</p>';
    return;
  }
  const selected = shuffleList(pool).slice(0, Math.min(count, pool.length)).map(function (item) {
    const target = focus === "mixed" ? shuffleList(["hanzi", "pinyin", "meaning"])[0] : focus;
    return { item: item, target: target, answer: "", correct: false };
  });
  state.hskTest = {
    level: level, focus: focus, items: selected, vocabCorrect: 0, checked: false,
    sentenceScore: null, sentenceEvaluation: null,
    connectorIndex: Math.floor(Math.random() * HSK_CONNECTORS.length)
  };
  renderHskQuestions();
}

function hskTableValue(item, field) {
  if (field === "hanzi") return item.h;
  if (field === "pinyin") return item.p;
  return dictionaryMeaningText(item);
}

function hskAnswerMatches(field, answer, item) {
  const actual = normalize(answer);
  if (!actual) return false;
  const expected = normalize(hskTableValue(item, field));
  if (field === "hanzi") return actual === expected;
  if (field === "pinyin") {
    const typedPinyin = actual.replace(/\s/g, "");
    const options = [item.p, item.pk].filter(Boolean).flatMap(function (value) {
      return String(value).split(/\s*\/\s*/).map(function (part) {
        return normalize(part).replace(/\s/g, "");
      });
    });
    return options.includes(typedPinyin);
  }
  const alternatives = window.MandarinDictionary
    ? window.MandarinDictionary.senseTexts(item).map(function (part) { return normalize(part); })
    : String(item.e).split(/\s*\|\s*/).flatMap(function (group) {
      const glosses = group.replace(/^[^:]+:\s*/, "");
      return glosses.split(/[;；]/).map(function (part) { return normalize(part); }).filter(Boolean);
    });
  return actual === expected || alternatives.includes(actual) || (actual.length >= 4 && expected.includes(actual));
}
function renderHskQuestions() {
  const test = state.hskTest;
  if (!test) return renderHskIntro();
  const levelLabel = test.level === "7-9" ? "HSK 7–9" : "HSK " + test.level;
  const focusLabel = { hanzi: "Hanzi", pinyin: "Pinyin", meaning: "English meaning", mixed: "Mixed fields" }[test.focus];
  const rows = test.items.map(function (entry, index) {
    const columns = ["hanzi", "pinyin", "meaning"].map(function (field) {
      if (field === entry.target) {
        return '<td class="hsk-blank-cell"><input class="hsk-answer-input" type="text" autocomplete="off" spellcheck="false" data-hsk-index="' + index + '" data-hsk-field="' + field + '" placeholder="Fill in ' + (field === "meaning" ? "meaning" : field) + '" aria-label="Question ' + (index + 1) + ', missing ' + field + '"' + (test.checked ? " disabled" : "") + '></td>';
      }
      return '<td>' + escapeHtml(hskTableValue(entry.item, field)) + '</td>';
    });
    return '<tr data-hsk-row="' + index + '">' +
      '<td class="hsk-row-number">' + (index + 1) + '</td>' + columns.join("") +
      (test.checked ? '<td class="hsk-row-status">' + (entry.correct ? "✓ Correct" : "✕ Review") + '</td>' : '') +
    '</tr>';
  }).join("");
  $("hsk-test-area").innerHTML =
    '<div class="hsk-session-header"><div><span class="reading-kicker">' + levelLabel + ' VOCABULARY TEST</span>' +
      '<h3>' + test.items.length + ' fill-in-the-blank questions</h3><p>Test focus: ' + focusLabel + '</p></div>' +
      '<button type="button" class="btn btn-secondary" id="hsk-exit">Change settings</button></div>' +
    '<div class="table-wrap hsk-table-wrap"><table class="data-table hsk-test-table"><thead><tr><th>#</th><th>Hanzi</th><th>Pinyin</th><th>English meaning</th>' +
      (test.checked ? '<th>Result</th>' : '') +
    '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
    (test.checked ?
      '<div class="hsk-vocab-score"><strong>' + test.vocabCorrect + ' / ' + test.items.length + ' correct</strong><span>' + Math.round(test.vocabCorrect / test.items.length * 100) + '% vocabulary score</span></div>' +
      '<button type="button" class="btn btn-primary" id="hsk-to-sentence">Continue to sentence challenge →</button>' :
      '<div class="hsk-test-footer"><span>Enter an answer in every blank. You can type pinyin with or without tone marks.</span><button type="button" class="btn btn-primary" id="hsk-check-vocab">Check answers</button></div>');
  $("hsk-exit").addEventListener("click", renderHskIntro);
  if (!test.checked) $("hsk-check-vocab").addEventListener("click", checkHskVocabulary);
  else $("hsk-to-sentence").addEventListener("click", renderHskSentenceChallenge);
}

function checkHskVocabulary() {
  const test = state.hskTest;
  if (!test || test.checked) return;
  const inputs = Array.from(document.querySelectorAll(".hsk-answer-input"));
  test.vocabCorrect = 0;
  test.items.forEach(function (entry, index) {
    const input = inputs.find(function (item) { return Number(item.dataset.hskIndex) === index; });
    entry.answer = input ? input.value.trim() : "";
    entry.correct = Boolean(input && hskAnswerMatches(entry.target, entry.answer, entry.item));
    if (entry.correct) test.vocabCorrect += 1;
  });
  test.checked = true;
  renderHskQuestions();
  test.items.forEach(function (entry, index) {
    const row = document.querySelector('[data-hsk-row="' + index + '"]');
    if (!row) return;
    row.classList.add(entry.correct ? "hsk-row-correct" : "hsk-row-incorrect");
    const blank = row.querySelector(".hsk-blank-cell");
    if (blank) {
      blank.innerHTML = '<div class="hsk-answer-review"><span class="' + (entry.correct ? "good" : "bad") + '">' +
        escapeHtml(entry.answer || "No answer") + '</span>' +
        (entry.correct ? "" : '<small>Expected: ' + escapeHtml(hskTableValue(entry.item, entry.target)) + '</small>') +
      '</div>';
    }
  });
}

function renderHskSentenceChallenge() {
  const test = state.hskTest;
  const connector = HSK_CONNECTORS[test.connectorIndex];
  $("hsk-test-area").innerHTML =
    '<div class="hsk-sentence-card">' +
      '<div class="reading-article-meta"><span>FINAL CHALLENGE</span><span>Sentence writing · 20% of final score</span></div>' +
      '<h3>Build your own Mandarin sentence</h3>' +
      '<p>Write one complete, natural sentence that answers the prompt and correctly uses the connecting expression below.</p>' +
      '<div class="connector-feature"><span class="connector-label">Use this connector</span><strong lang="zh-CN">' + escapeHtml(connector.value) + '</strong><small>' + escapeHtml(connector.prompt) + '</small></div>' +
      '<label class="hsk-writing-label" for="hsk-sentence-input">Your Mandarin sentence</label>' +
      '<textarea id="hsk-sentence-input" class="hsk-sentence-input" rows="4" placeholder="用中文写一个完整的句子……"></textarea>' +
      '<p class="reading-hint">Try to use both parts of the connector. Your sentence will be checked for grammar, meaning, word order and naturalness.</p>' +
      '<div class="hsk-sentence-actions"><button type="button" class="btn btn-secondary" id="hsk-new-connector">Change connector</button>' +
        '<button type="button" class="btn btn-primary" id="hsk-evaluate-sentence">Check my sentence</button></div>' +
      '<div id="hsk-sentence-feedback" aria-live="polite"></div>' +
    '</div>';
  $("hsk-new-connector").addEventListener("click", function () {
    test.connectorIndex = (test.connectorIndex + 1) % HSK_CONNECTORS.length;
    renderHskSentenceChallenge();
  });
  $("hsk-evaluate-sentence").addEventListener("click", evaluateHskSentence);
}

function parseEvaluationReply(reply) {
  const text = String(reply || "");
  const first = text.indexOf("{");
  const last = text.lastIndexOf("}");
  if (first < 0 || last <= first) throw new Error("The sentence checker returned an unreadable result.");
  return JSON.parse(text.slice(first, last + 1));
}

async function evaluateHskSentence() {
  const test = state.hskTest;
  const sentence = $("hsk-sentence-input").value.trim();
  const feedback = $("hsk-sentence-feedback");
  const button = $("hsk-evaluate-sentence");
  if (!sentence) {
    feedback.innerHTML = '<p class="hsk-error">Write a Mandarin sentence before submitting.</p>';
    return;
  }
  button.disabled = true;
  button.textContent = "Checking sentence…";
  feedback.innerHTML = '<p class="hsk-checking">Checking grammar, connector use and naturalness…</p>';
  const connector = HSK_CONNECTORS[test.connectorIndex];
  const level = test.level === "7-9" || Number(test.level) >= 6 ? "advanced" : Number(test.level) >= 4 ? "intermediate" : "beginner";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "sentence-check", level: level, sentence: sentence, connector: connector.value, prompt: connector.prompt })
    });
    const data = await response.json().catch(function () { return {}; });
    if (!response.ok) throw new Error(data.error || "The sentence checker could not respond.");
    const result = parseEvaluationReply(data.reply);
    const score = Math.max(0, Math.min(10, Number(result.score)));
    if (!Number.isFinite(score)) throw new Error("The sentence checker did not provide a valid score.");
    test.sentenceScore = score;
    test.sentenceEvaluation = {
      correct: Boolean(result.correct),
      feedback: String(result.feedback || ""),
      correction: String(result.correction || ""),
      pinyin: String(result.pinyin || ""),
      translation: String(result.translation || "")
    };
    renderHskFinalResult();
  } catch (error) {
    button.disabled = false;
    button.textContent = "Try sentence check again";
    feedback.innerHTML =
      '<div class="hsk-error-panel"><strong>Sentence check unavailable</strong><p>' + escapeHtml(error.message) +
      '</p><small>Your vocabulary result is saved. The overall score will appear once the sentence can be checked.</small></div>';
  }
}

function renderHskFinalResult() {
  const test = state.hskTest;
  const vocabularyPercent = test.vocabCorrect / test.items.length * 100;
  const overall = Math.round(vocabularyPercent * 0.8 + test.sentenceScore * 2);
  const evaluation = test.sentenceEvaluation || {};
  $("hsk-test-area").innerHTML =
    '<div class="hsk-result-card"><span class="hsk-result-kicker">TEST COMPLETED</span>' +
      '<div class="hsk-overall-score">' + overall + '<small>/100</small></div><h3>Overall Mandarin score</h3>' +
      '<div class="hsk-score-breakdown"><div><span>Vocabulary</span><strong>' + test.vocabCorrect + '/' + test.items.length + '</strong><small>80% weighting</small></div>' +
        '<div><span>Sentence writing</span><strong>' + test.sentenceScore + '/10</strong><small>20% weighting</small></div></div>' +
      '<div class="hsk-evaluation-note ' + (evaluation.correct ? "is-correct" : "needs-work") + '">' +
        '<strong>' + (evaluation.correct ? "Your sentence is correct and natural." : "Your sentence needs a little more work.") + '</strong>' +
        '<p>' + escapeHtml(evaluation.feedback) + '</p></div>' +
      (evaluation.correction ? '<div class="hsk-correction"><span>Suggested correction</span><strong lang="zh-CN">' + escapeHtml(evaluation.correction) + '</strong>' +
        (evaluation.pinyin ? '<small>' + escapeHtml(evaluation.pinyin) + '</small>' : '') +
        (evaluation.translation ? '<small>' + escapeHtml(evaluation.translation) + '</small>' : '') + '</div>' : '') +
      '<div class="learn-actions"><button type="button" class="btn btn-secondary" id="hsk-new-test">Start another test</button>' +
        '<button type="button" class="btn btn-primary" id="hsk-review-words">Review this level</button></div></div>';
  $("hsk-new-test").addEventListener("click", renderHskIntro);
  $("hsk-review-words").addEventListener("click", function () {
    const level = test.level === "7-9" ? "7" : test.level;
    $("filter-keyword").value = "";
    state.selectedHsk.clear();
    state.selectedHsk.add(level);
    document.querySelector('[data-tab="vocab"]').click();
    applyFilters();
  });
}

function isSidebarOpen() {
  const sidebar = $("sidebar");
  if (sidebar.classList.contains("open")) return true;
  if (sidebar.classList.contains("closed")) return false;
  return window.matchMedia("(min-width: 861px)").matches;
}

function setSidebarOpen(open) {
  const sidebar = $("sidebar");
  sidebar.classList.toggle("open", open);
  sidebar.classList.toggle("closed", !open);
  $("sidebar-toggle").setAttribute("aria-expanded", String(open));
  $("sidebar-toggle").setAttribute("aria-label", open ? "Close filters" : "Open filters");
}

function setAiStatus(message, isError = false) {
  $("ai-status").textContent = message;
  $("ai-status").classList.toggle("error", isError);
}

function formatAiMessageContent(message) {
  if (message.role !== "assistant") return escapeHtml(message.content);

  const lines = String(message.content ?? "").split(/\r?\n/);
  let learningRow = 0;
  return lines
    .map((line) => {
      if (!line.trim() && learningRow < 3) return "";

      const rowClass =
        learningRow === 0
          ? "ai-row-zh"
          : learningRow === 1
            ? "ai-row-pinyin"
            : learningRow === 2
              ? "ai-row-en"
              : "ai-row-extra";
      if (line.trim() && learningRow < 3) learningRow += 1;
      return `<span class="ai-reply-row ${rowClass}">${escapeHtml(line) || "&nbsp;"}</span>`;
    })
    .join("");
}

function renderAiChat() {
  $("ai-chat-log").innerHTML = state.aiMessages
    .map((message) => {
      const roleLabel = message.role === "user" ? "You" : "AI";
      return `<div class="ai-message ${escapeHtml(message.role)}"><span class="ai-role">${roleLabel}</span>${formatAiMessageContent(message)}</div>`;
    })
    .join("");
  $("ai-chat-log").scrollTop = $("ai-chat-log").scrollHeight;
}


function speakMandarinText(text, rate, lang) {
  if (!text || !("speechSynthesis" in window)) return;
  const voiceLang = lang || "zh-CN";
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = voiceLang;
  utterance.rate = rate || 0.84;
  const voice = pickMandarinVoice(voiceLang);
  if (voice) utterance.voice = voice;
  window.speechSynthesis.speak(utterance);
}

function pickMandarinVoice(lang) {
  if (!("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  return voices.find((voice) => voice.lang === lang) || voices.find((voice) => voice.lang.startsWith("zh")) || null;
}

function speakAiReply(text) {
  if (!$("ai-speak-replies").checked || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const mandarinRow = String(text)
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find(Boolean);
  const utterance = new SpeechSynthesisUtterance(mandarinRow || text);
  utterance.lang = $("ai-voice-lang").value;
  utterance.rate = 0.92;
  const voice = pickMandarinVoice(utterance.lang);
  if (voice) utterance.voice = voice;
  window.speechSynthesis.speak(utterance);
}

function updateVoiceButton() {
  const btn = $("ai-voice");
  btn.classList.toggle("listening", state.aiVoice.listening);
  btn.textContent = state.aiVoice.listening ? "Stop" : "Speak";
  btn.setAttribute("aria-pressed", String(state.aiVoice.listening));
}

function clearVoiceRestart() {
  if (!state.aiVoice.restartTimer) return false;
  clearTimeout(state.aiVoice.restartTimer);
  state.aiVoice.restartTimer = null;
  return true;
}

function currentVoiceText() {
  return [state.aiVoice.baseText, state.aiVoice.finalText, state.aiVoice.interimText].filter(Boolean).join(" ").trim();
}

function finishVoiceInput() {
  const spokenText = currentVoiceText();
  state.aiVoice.listening = false;
  state.aiVoice.stopRequested = false;
  state.aiVoice.interimText = "";
  updateVoiceButton();
  if (state.aiVoice.hadError) return;
  if (spokenText) sendAiMessage(null, spokenText);
  else if (!$("ai-status").classList.contains("error")) setAiStatus("No speech detected.", true);
}

function resetAiTutor() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (state.aiVoice.listening && state.aiVoice.recognition) {
    const wasRestarting = clearVoiceRestart();
    state.aiVoice.stopRequested = true;
    state.aiVoice.hadError = true;
    if (wasRestarting) {
      state.aiVoice.listening = false;
      updateVoiceButton();
    } else {
      try {
        state.aiVoice.recognition.stop();
      } catch {
        state.aiVoice.listening = false;
        updateVoiceButton();
      }
    }
  }
  state.aiMessages = [
    {
      role: "assistant",
      content:
        "你好！我们重新开始。请用中文告诉我：你今天想练习什么话题？\nNǐ hǎo! Wǒmen chóngxīn kāishǐ. Qǐng yòng Zhōngwén gàosu wǒ: nǐ jīntiān xiǎng liànxí shénme huàtí?\nHello! Let us start again. Please tell me in Chinese: what topic do you want to practice today?",
    },
  ];
  setAiStatus("");
  renderAiChat();
}

function setAiBusy(isBusy) {
  state.aiBusy = isBusy;
  $("ai-send").disabled = isBusy;
  $("ai-chat-input").disabled = isBusy;
  $("ai-reset").disabled = isBusy;
  $("ai-voice").disabled = isBusy || !state.aiVoice.supported;
  if (isBusy) setAiStatus("Thinking...");
}

async function sendAiMessage(event, textOverride = "") {
  if (event) event.preventDefault();
  if (state.aiBusy) return;

  const input = $("ai-chat-input");
  const inputMode = textOverride ? "speech" : "typed";
  const text = (textOverride || input.value).trim();
  if (!text) {
    setAiStatus("Write a Mandarin sentence first.", true);
    return;
  }

  input.value = "";
  state.aiMessages.push({ role: "user", content: text });
  renderAiChat();
  setAiBusy(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        level: $("ai-level").value,
        topic: $("ai-topic").value,
        inputMode,
        messages: state.aiMessages.slice(-12),
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "The AI tutor could not respond.");
    state.aiMessages.push({ role: "assistant", content: data.reply });
    renderAiChat();
    setAiStatus("");
    speakAiReply(data.reply);
  } catch (error) {
    setAiStatus(error.message, true);
  } finally {
    setAiBusy(false);
  }
}

function setupVoiceTutor() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  state.aiVoice.supported = Boolean(SpeechRecognition);
  if (!state.aiVoice.supported) {
    $("ai-voice").disabled = true;
    setAiStatus("Speech input is not supported in this browser.", true);
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;
  state.aiVoice.recognition = recognition;

  recognition.onstart = () => {
    clearVoiceRestart();
    state.aiVoice.listening = true;
    updateVoiceButton();
    setAiStatus("Listening... press Stop when done.");
  };

  recognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const transcript = event.results[i][0].transcript.trim();
      if (event.results[i].isFinal) state.aiVoice.finalText = `${state.aiVoice.finalText} ${transcript}`.trim();
      else interim = `${interim} ${transcript}`.trim();
    }
    state.aiVoice.interimText = interim;
    $("ai-chat-input").value = currentVoiceText();
  };

  recognition.onerror = (event) => {
    if (event.error === "no-speech" && !state.aiVoice.stopRequested) {
      setAiStatus("Still listening... press Stop when done.");
      return;
    }
    if (event.error === "aborted" && state.aiVoice.stopRequested) return;

    state.aiVoice.hadError = true;
    const message =
      event.error === "not-allowed"
        ? "Microphone permission was blocked."
        : event.error === "audio-capture"
          ? "No microphone was found."
          : "Voice input stopped. Please try again.";
    setAiStatus(message, true);
  };

  recognition.onend = () => {
    if (!state.aiVoice.stopRequested && !state.aiVoice.hadError) {
      state.aiVoice.listening = true;
      updateVoiceButton();
      setAiStatus("Still listening... press Stop when done.");
      clearVoiceRestart();
      state.aiVoice.restartTimer = setTimeout(() => {
        try {
          recognition.start();
        } catch {
          state.aiVoice.listening = false;
          updateVoiceButton();
          setAiStatus("Voice input paused. Press Speak to continue.", true);
        }
      }, 350);
      return;
    }

    clearVoiceRestart();
    finishVoiceInput();
  };

  $("ai-voice-lang").addEventListener("change", () => {
    recognition.lang = $("ai-voice-lang").value;
  });
  recognition.lang = $("ai-voice-lang").value;
  updateVoiceButton();
}

function toggleVoiceInput() {
  if (!state.aiVoice.supported || !state.aiVoice.recognition || state.aiBusy) return;
  if (state.aiVoice.listening) {
    const wasRestarting = clearVoiceRestart();
    state.aiVoice.stopRequested = true;
    if (wasRestarting) {
      finishVoiceInput();
      return;
    }
    try {
      state.aiVoice.recognition.stop();
    } catch {
      finishVoiceInput();
    }
    return;
  }
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  clearVoiceRestart();
  state.aiVoice.baseText = $("ai-chat-input").value.trim();
  state.aiVoice.finalText = "";
  state.aiVoice.interimText = "";
  state.aiVoice.hadError = false;
  state.aiVoice.stopRequested = false;
  state.aiVoice.recognition.lang = $("ai-voice-lang").value;
  try {
    state.aiVoice.recognition.start();
  } catch {
    setAiStatus("Voice input is already starting.", true);
  }
}

function renderCueCards() {
  const deck = displayRows().length ? displayRows() : state.vocab;
  if (!deck.length) return;
  state.cueIndex = Math.max(0, Math.min(state.cueIndex, deck.length - 1));
  const item = deck[state.cueIndex];
  const pair = getVariedExamplePair(item, state.cueIndex + state.exampleSeed * 17);
  const modeNames = ["Meaning recall", "English → Chinese", "Sentence cloze"];
  const mode = (state.cueIndex + state.cueStyleOffset) % 3;
  const exampleZh = pair[0] || item.h;
  const exampleEn = pair[1] || dictionaryMeaningText(item);
  let front = "";
  let back = "";

  if (mode === 0) {
    front = '<div class="cue-mode-label">MEANING RECALL</div>' +
      '<div class="cue-face-front-hanzi">' + escapeHtml(item.h) + '</div>' +
      '<div class="cue-face-front-pinyin">' + escapeHtml(item.p || "") + '</div>' +
      '<div class="cue-prompt-hint">Try to recall the meaning before flipping.</div>';
    back = '<div class="cue-back-label">Meaning</div><div class="cue-face-front-meaning">' + dictionaryMeaningHTML(item) + '</div>' +
      '<div class="cue-back-label cue-section-label">Example in context</div>' + interactiveSentenceMarkup(exampleZh) +
      '<div class="cue-back-en">' + escapeHtml(exampleEn) + '</div>';
  } else if (mode === 1) {
    front = '<div class="cue-mode-label">ENGLISH → MANDARIN</div>' +
      '<div class="cue-front-english">' + dictionaryMeaningHTML(item, { compact: true }) + '</div>' +
      '<div class="cue-prompt-hint">Recall the Chinese word and its pronunciation.</div>';
    back = '<div class="cue-back-label">Mandarin answer</div><div class="cue-face-front-hanzi">' + escapeHtml(item.h) + '</div>' +
      '<div class="cue-face-front-pinyin">' + escapeHtml(item.p || "") + '</div>' +
      '<div class="cue-back-label cue-section-label">Example in context</div>' + interactiveSentenceMarkup(exampleZh) +
      '<div class="cue-back-en">' + escapeHtml(exampleEn) + '</div>';
  } else {
    front = '<div class="cue-mode-label">FILL IN THE BLANK</div>' +
      '<div class="cue-back-zh cue-cloze-sentence">' + escapeHtml(makeSentenceCloze(exampleZh, item.h)) + '</div>' +
      '<div class="cue-prompt-hint">Which word completes this sentence?</div>';
    back = '<div class="cue-back-label">Missing word</div><div class="cue-face-front-hanzi">' + escapeHtml(item.h) + '</div>' +
      '<div class="cue-face-front-pinyin">' + escapeHtml(item.p || "") + '</div>' +
      '<div class="cue-face-front-meaning">' + dictionaryMeaningHTML(item) + '</div>' +
      '<div class="cue-back-label cue-section-label">Full sentence</div>' + interactiveSentenceMarkup(exampleZh) +
      '<div class="cue-back-en">' + escapeHtml(exampleEn) + '</div>';
  }

  $("cue-widget").innerHTML = '<div class="cue-wrap">' +
    '<div class="cue-toolbar">' +
      '<button type="button" class="btn btn-secondary" id="cue-style">Change challenge</button>' +
      '<button type="button" class="btn btn-secondary" id="cue-random">Random card</button>' +
      '<button type="button" class="btn btn-secondary" id="cue-speak">🔊 Listen</button>' +
    '</div>' +
    '<div class="cue-help">Card styles rotate automatically. Try answering before you flip the card.</div>' +
    '<div class="cue-index">Card ' + (state.cueIndex + 1) + ' / ' + deck.length + ' · ' + modeNames[mode] + '</div>' +
    '<div class="cue-card" id="cue-card" role="button" tabindex="0" aria-label="Flip cue card">' +
      '<button class="cue-arrow cue-arrow-left" id="cue-prev" aria-label="Previous card">‹</button>' +
      '<div class="cue-card-content">' + (state.cueFlipped ? back : front) + '</div>' +
      '<button class="cue-arrow cue-arrow-right" id="cue-next" aria-label="Next card">›</button>' +
    '</div>' +
    '<div class="cue-card-tip">Tip: say your answer aloud, then flip to check.</div>' +
  '</div>';

  $("cue-card").addEventListener("click", function (event) {
    if (event.target.closest(".cue-arrow, .sentence-token, .sentence-word-detail, .sentence-word-popover")) return;
    state.cueFlipped = !state.cueFlipped;
    renderCueCards();
  });
  $("cue-card").addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      if (event.target.closest(".cue-arrow")) return;
      event.preventDefault();
      state.cueFlipped = !state.cueFlipped;
      renderCueCards();
    }
  });
  $("cue-prev").addEventListener("click", function (event) {
    event.stopPropagation();
    state.cueIndex = (state.cueIndex - 1 + deck.length) % deck.length;
    state.cueFlipped = false;
    renderCueCards();
  });
  $("cue-next").addEventListener("click", function (event) {
    event.stopPropagation();
    state.cueIndex = (state.cueIndex + 1) % deck.length;
    state.cueFlipped = false;
    renderCueCards();
  });
  $("cue-style").addEventListener("click", function () {
    state.cueStyleOffset = (state.cueStyleOffset + 1) % 3;
    state.cueFlipped = false;
    renderCueCards();
  });
  $("cue-random").addEventListener("click", function () {
    state.cueIndex = Math.floor(Math.random() * deck.length);
    state.cueFlipped = false;
    renderCueCards();
  });
  $("cue-speak").addEventListener("click", function () {
    speakMandarinText(state.cueFlipped ? exampleZh : item.h, 0.78, "zh-CN");
  });
}
function renderAll() {
  renderMetrics();
  renderTable();
  renderStroke();
  renderCueCards();
}


function downloadFilteredPdf() {
  const rows = state.filtered.slice().sort(function (a, b) {
    const keyA = stripPinyinForSort(a.p || a.pk || a.h);
    const keyB = stripPinyinForSort(b.p || b.pk || b.h);
    return keyA.localeCompare(keyB) || String(a.h).localeCompare(String(b.h), "zh-Hans-CN");
  });
  if (!rows.length) {
    alert("There are no vocabulary entries in the current filter.");
    return;
  }

  const printWindow = window.open("", "_blank");
  if (!printWindow) {
    alert("Please allow pop-ups for this site to export the PDF.");
    return;
  }

  const esc = escapeHtml;
  const bodyRows = [];
  let currentLetter = "";
  rows.forEach(function (item) {
    const pinyin = String(item.p || "").replace(/\s+/g, "");
    const normalizedPinyin = stripPinyinForSort(pinyin);
    const firstLetter = (normalizedPinyin.match(/[a-z]/i) || ["#"])[0].toUpperCase();

    if (firstLetter !== currentLetter) {
      currentLetter = firstLetter;
      bodyRows.push('<tr class="letter-row"><td colspan="4">' + esc(currentLetter) + '</td></tr>');
    }

    const lessonValue = item.lesson ?? item.lessonNumber ?? item.lesson_number ?? "";
    const lesson = lessonValue === "" || lessonValue === null ? "—" : String(lessonValue);
    bodyRows.push(
      '<tr class="vocab-row">' +
        '<td class="word">' + esc(item.h) + '</td>' +
        '<td class="pinyin">' + esc(pinyin || "—") + '</td>' +
        '<td class="meaning">' + dictionaryMeaningHTML(item, { all: true }) + '</td>' +
        '<td class="lesson">' + esc(lesson) + '</td>' +
      '</tr>'
    );
  });

  const filterKeyword = $("filter-keyword").value.trim();
  const filterFamily = $("filter-family").value.trim();
  const filterSummary = [
    filterKeyword ? "Search: " + filterKeyword : "",
    filterFamily ? "Character family: " + filterFamily : "",
    "Entries: " + rows.length.toLocaleString()
  ].filter(Boolean).join(" · ");

  const html = '<!doctype html><html lang="en"><head><meta charset="utf-8">' +
    '<meta name="viewport" content="width=device-width, initial-scale=1">' +
    '<title>Mandarin Vocabulary List</title>' +
    '<style>' +
      '@page{size:A4 landscape;margin:9mm 9mm 11mm}' +
      '*{box-sizing:border-box}' +
      'html,body{width:100%;margin:0;padding:0;background:#fff;color:#202124;font-family:"Noto Sans SC","Microsoft YaHei","PingFang SC",Arial,sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}' +
      'body{font-size:9.5pt;line-height:1.35}' +
      '.pdf-page{width:100%;max-width:none;margin:0;padding:0;background:#fff}' +
      '.pdf-meta{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;margin:0 0 10px;padding:0 0 8px;border-bottom:1px solid #c9cdd2;color:#59616a;font-size:8pt;break-inside:avoid;page-break-inside:avoid}' +
      '.pdf-title{font-size:15pt;line-height:1.15;font-weight:700;color:#202124;margin:0 0 3px}' +
      '.pdf-filter{font-size:8pt;color:#59616a}' +
      '.pdf-date{white-space:nowrap;text-align:right}' +
      'table{width:100%;border-collapse:collapse;table-layout:fixed;margin:0}' +
      'col.word-col{width:15%}col.pinyin-col{width:18%}col.meaning-col{width:57%}col.lesson-col{width:10%}' +
      'thead{display:table-header-group}' +
      'thead tr{break-inside:avoid;page-break-inside:avoid}' +
      'thead th{background:#343434!important;color:#fff!important;text-align:left;font-size:9.5pt;font-weight:600;padding:7px 8px;border:0;vertical-align:middle}' +
      'tbody td{padding:5px 8px;border-bottom:.6pt solid #cbd0d5;vertical-align:middle;overflow-wrap:break-word;word-wrap:break-word}' +
      'tbody tr.vocab-row{break-inside:avoid;page-break-inside:avoid}' +
      'tbody tr.letter-row{break-inside:avoid;page-break-inside:avoid;break-after:avoid;page-break-after:avoid}' +
      '.letter-row td{background:#e8e9eb!important;color:#202124;text-align:center;font-size:10pt;font-weight:700;letter-spacing:.08em;padding:5px 8px;border-top:1px solid #b7bdc4;border-bottom:1px solid #b7bdc4}' +
      '.word{font-family:"Noto Sans SC","Microsoft YaHei","PingFang SC",sans-serif;font-size:12pt;font-weight:500;white-space:nowrap}' +
      '.pinyin{font-size:9.5pt;white-space:nowrap}' +
      '.meaning{font-size:9pt;line-height:1.38}' +
      '.dict-meaning{display:block;font-size:8.8pt;line-height:1.35}.dict-reading{margin:0 0 2px}.dict-reading-title{font-size:7.5pt;font-weight:700;color:#59616a;margin:2px 0}.dict-sense{display:block;margin:0 0 1px}.dict-tag{display:inline-block;margin-left:4px;font-size:7pt;color:#59616a}.dict-traditional{font-size:7pt;color:#59616a}.dict-classifiers{margin-top:3px;font-size:7.5pt;color:#59616a}.dict-more{display:none}' +
      '.lesson{text-align:center;font-size:10pt;white-space:nowrap}' +
      '.pdf-footer{margin-top:8px;padding-top:5px;border-top:.6pt solid #cbd0d5;color:#66707a;font-size:7pt;line-height:1.35;break-inside:avoid;page-break-inside:avoid}' +
      '@media screen{' +
        'body{padding:20px;background:#edf0f4}' +
        '.pdf-page{max-width:1180px;margin:0 auto;padding:22px 24px;background:#fff;box-shadow:0 4px 20px rgba(20,30,45,.10)}' +
      '}' +
      '@media print{' +
        'html,body{width:auto;margin:0!important;padding:0!important;background:#fff!important}' +
        '.pdf-page{width:100%;max-width:none;margin:0;padding:0;box-shadow:none}' +
        '.pdf-meta{margin-bottom:7px}' +
        'thead th,.letter-row td{-webkit-print-color-adjust:exact;print-color-adjust:exact}' +
        'a{color:inherit;text-decoration:none}' +
      '}' +
    '</style></head><body><main class="pdf-page">' +
    '<header class="pdf-meta"><div><h1 class="pdf-title">Mandarin Vocabulary List</h1><div class="pdf-filter">' + esc(filterSummary) + '</div></div><div class="pdf-date">Exported ' + esc(new Date().toLocaleDateString()) + '</div></header>' +
    '<table><colgroup><col class="word-col"><col class="pinyin-col"><col class="meaning-col"><col class="lesson-col"></colgroup>' +
    '<thead><tr><th>Word 词语</th><th>Pinyin 拼音</th><th>English Meaning</th><th>Lesson</th></tr></thead>' +
    '<tbody>' + bodyRows.join("") + '</tbody></table>' +
    '<footer class="pdf-footer">Dictionary definitions are based on CC-CEDICT (MDBG), snapshot dated 25 December 2026, licensed under CC BY-SA 4.0. Lesson values are shown only when they are present in the vocabulary data.</footer>' +
    '</main></body></html>';

  printWindow.document.open();
  printWindow.document.write(html);
  printWindow.document.close();
  printWindow.focus();

  const waitForLayout = function () {
    const fontsReady = printWindow.document.fonts && printWindow.document.fonts.ready;
    return Promise.resolve(fontsReady).catch(function () {}).then(function () {
      return new Promise(function (resolve) {
        const raf = printWindow.requestAnimationFrame || function (callback) { return setTimeout(callback, 50); };
        raf.call(printWindow, function () {
          raf.call(printWindow, resolve);
        });
      });
    });
  };

  waitForLayout().then(function () {
    if (!printWindow.closed) {
      printWindow.focus();
      printWindow.print();
    }
  }).catch(function () {
    if (!printWindow.closed) printWindow.print();
  });
}

function stripPinyinForSort(value) {
  return String(value || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/ü/g, "v")
    .toLowerCase();
}

function downloadCsv() {
  const header = ["hanzi", "pinyin", "english", "chars", "level", "hsk", "example_zh", "example_en"];
  const rows = state.filtered.map((item, index) => {
    const pair = getVariedExamplePair(item, state.exampleSeed + index);
    return [item.h, item.p, dictionaryMeaningText(item), item.c, item.v, item.l ?? "", pair[0], pair[1]];
  });
  const csv = [header, ...rows]
    .map((row) => row.map((cell) => `"${String(cell ?? "").replaceAll('"', '""')}"`).join(","))
    .join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "mandarin_filtered_vocab.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function wireEvents() {
  document.addEventListener("pointerover", function (event) {
    const token = event.target.closest && event.target.closest(".sentence-token");
    if (token && !token.contains(event.relatedTarget)) showSentenceWord(token, false);
  });
  document.addEventListener("pointerout", function (event) {
    const token = event.target.closest && event.target.closest(".sentence-token");
    if (!token || token.contains(event.relatedTarget)) return;
    if (event.relatedTarget && event.relatedTarget.closest && event.relatedTarget.closest("#sentence-word-popover")) return;
    scheduleSentenceWordPopoverHide();
  });
  document.addEventListener("focusin", function (event) {
    const token = event.target.closest && event.target.closest(".sentence-token");
    if (token) showSentenceWord(token, false);
  });
  document.addEventListener("focusout", function (event) {
    if (event.target.closest && event.target.closest(".sentence-token")) scheduleSentenceWordPopoverHide();
  });
  document.addEventListener("click", function (event) {
    const token = event.target.closest && event.target.closest(".sentence-token");
    const popover = event.target.closest && event.target.closest("#sentence-word-popover");
    if (token) {
      showSentenceWord(token, true);
      return;
    }
    if (popover) {
      if (event.target.closest(".sentence-popover-close")) hideSentenceWordPopover();
      else if (event.target.closest(".sentence-popover-listen") && sentencePopoverAnchor) {
        const selected = state.sentenceWordMap.get(sentencePopoverAnchor.dataset.sentenceWord);
        if (selected) speakMandarinText(selected.h, 0.78, "zh-CN");
      }
      return;
    }
    if (sentencePopoverPinned) hideSentenceWordPopover();
    else scheduleSentenceWordPopoverHide();
  });
  window.addEventListener("resize", positionSentenceWordPopover);
  window.addEventListener("scroll", positionSentenceWordPopover, true);
  initChips("filter-proficiency", Array.from({ length: 10 }, (_, i) => i + 1), state.selectedLevels, (v) => `L${v}`);
  initChips("filter-hsk", ["1", "2", "3", "4", "5", "6", "7", "na"], state.selectedHsk, (v) => (v === "na" ? "N/A" : (v === "7" ? "HSK 7–9" : `HSK ${v}`)));
  initChips("filter-length", ["1", "2", "3", "4+"], state.selectedLengths, (v) => (v === "4+" ? "4+ chars" : `${v} char${v === "1" ? "" : "s"}`));

  ["filter-keyword", "filter-family", "filter-sort", "filter-maxrows", "filter-showall"].forEach((id) => {
    $(id).addEventListener("input", applyFilters);
    $(id).addEventListener("change", applyFilters);
  });

  $("btn-shuffle-examples").addEventListener("click", () => {
    state.shuffleSeed = Date.now();
    state.exampleSeed += 1;
    applyFilters();
  });
  $("btn-download-csv").addEventListener("click", downloadCsv);
  $("btn-download-pdf").addEventListener("click", downloadFilteredPdf);
  $("stroke-picker").addEventListener("change", () => renderStrokeChar($("stroke-picker").value));
  $("stroke-custom").addEventListener("input", () => {
    const char = extractFirstHanzi($("stroke-custom").value);
    if (char) renderStrokeChar(char);
  });

  $("sidebar-toggle").setAttribute("aria-expanded", String(isSidebarOpen()));
  $("sidebar-toggle").addEventListener("click", () => setSidebarOpen(!isSidebarOpen()));
  $("sidebar-close").addEventListener("click", () => setSidebarOpen(false));
  window.addEventListener("resize", () => {
    $("sidebar-toggle").setAttribute("aria-expanded", String(isSidebarOpen()));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      $(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".convo-subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".convo-subtab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".convo-panel").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      $(`convo-${btn.dataset.convoTab}`).classList.add("active");
    });
  });

  $("practice-start").addEventListener("click", startPracticeQuest);
  $("practice-start-inline").addEventListener("click", startPracticeQuest);
  $("hsk-start").addEventListener("click", startHskTest);
  $("ai-chat-form").addEventListener("submit", sendAiMessage);
  $("ai-reset").addEventListener("click", resetAiTutor);
  $("ai-voice").addEventListener("click", toggleVoiceInput);
  setupVoiceTutor();
  renderAiChat();
}

async function init() {
  try {
    wireEvents();
    const response = await fetch(DATA_URL);
    if (!response.ok) throw new Error(`Could not load ${DATA_URL}`);
    state.vocab = await response.json();
    prepareSentenceWordIndex();
    state.filtered = state.vocab;
    applyFilters();
    renderPracticeStats();
    renderHskIntro();
    await loadReadingLibrary();
    $("app-loader").classList.add("hidden");
    $("app").classList.remove("hidden");
  } catch (error) {
    $("app-loader").innerHTML = `<div class="loader-content"><div class="loader-icon">汉</div><div class="loader-text">${escapeHtml(error.message)}</div></div>`;
  }
}

document.addEventListener("DOMContentLoaded", init);
