(function () {
  "use strict";

  var ROOT_ID = "writing-test-root";
  var SESSION = null;
  var PINYIN_INDEX = null;
  var ACTIVE_PINYIN_RANGE = null;
  var BANKS = {
    1: [
      { value: "和", pinyin: "hé", meaning: "and (joining people or things)", prompt: "Write one simple sentence about two people or things you like. Use 和 to join them." },
      { value: "也", pinyin: "yě", meaning: "also; too", prompt: "Write one simple sentence about something you also do, have or enjoy." }
    ],
    2: [
      { value: "但是", pinyin: "dànshì", meaning: "but; however", prompt: "Write about a plan or preference, then use 但是 to introduce a contrast." },
      { value: "然后", pinyin: "ránhòu", meaning: "then; afterwards", prompt: "Describe two simple activities in the order you do them. Use 然后 to connect them." },
      { value: "还是", pinyin: "háishi", meaning: "or (in a question)", prompt: "Ask a natural question that offers two choices. Use 还是 between the choices." }
    ],
    3: [
      { value: "因为……所以……", pinyin: "yīnwèi……suǒyǐ……", meaning: "because……so……", prompt: "Explain a reason and its result in one complete sentence. Use both 因为 and 所以." },
      { value: "如果……就……", pinyin: "rúguǒ……jiù……", meaning: "if……then……", prompt: "Describe what you would do in a realistic situation. Use both 如果 and 就." },
      { value: "虽然……但是……", pinyin: "suīrán……dànshì……", meaning: "although……but……", prompt: "Describe a difficulty and a contrasting result. Use both 虽然 and 但是." }
    ],
    4: [
      { value: "不但……而且……", pinyin: "bùdàn……érqiě……", meaning: "not only……but also……", prompt: "Describe two positive qualities or benefits of a person, activity or place. Use both 不但 and 而且." },
      { value: "除了……以外，还……", pinyin: "chúle……yǐwài, hái……", meaning: "besides……also……", prompt: "Describe something you do, and add another activity or detail. Use 除了……以外，还……." },
      { value: "一边……一边……", pinyin: "yìbiān……yìbiān……", meaning: "while doing……, also……", prompt: "Describe two actions happening at the same time. Use 一边 before both actions." }
    ],
    5: [
      { value: "即使……也……", pinyin: "jíshǐ……yě……", meaning: "even if……still……", prompt: "Describe something you will do despite a difficulty. Use both 即使 and 也." },
      { value: "无论……都……", pinyin: "wúlùn……dōu……", meaning: "no matter……, always……", prompt: "Describe a consistent action or attitude under different circumstances. Use both 无论 and 都." },
      { value: "既然……就……", pinyin: "jìrán……jiù……", meaning: "since……then……", prompt: "State an accepted fact and the reasonable action that follows from it. Use 既然 and 就." }
    ],
    6: [
      { value: "与其……不如……", pinyin: "yǔqí……bùrú……", meaning: "rather than……, it is better to……", prompt: "Compare two possible choices and explain which one is preferable. Use both 与其 and 不如." },
      { value: "一方面……另一方面……", pinyin: "yì fāngmiàn……lìng yì fāngmiàn……", meaning: "on one hand……on the other hand……", prompt: "Discuss two different sides of an issue. Use 一方面 and 另一方面." },
      { value: "不仅……而且……", pinyin: "bùjǐn……érqiě……", meaning: "not only……but also……", prompt: "Make a developed point about a subject and add a second, stronger point. Use 不仅 and 而且." }
    ],
    7: [
      { value: "尽管……仍然……", pinyin: "jǐnguǎn……réngrán……", meaning: "although……, nevertheless……", prompt: "Describe an obstacle and explain why an action or result continues despite it. Use 尽管 and 仍然." },
      { value: "非但……反而……", pinyin: "fēidàn……fǎn'ér……", meaning: "not only did not……, but instead……", prompt: "Describe an unexpected result that is the opposite of what might be expected. Use 非但 and 反而." },
      { value: "既……又……", pinyin: "jì……yòu……", meaning: "both……and……", prompt: "Describe a person, place or situation with two qualities. Use 既 and 又." }
    ],
    8: [
      { value: "鉴于……", pinyin: "jiànyú……", meaning: "in view of; considering that……", prompt: "Write a reasoned sentence that introduces a decision or conclusion by considering a relevant fact. Use 鉴于." },
      { value: "与此同时", pinyin: "yǔ cǐ tóng shí", meaning: "meanwhile; at the same time", prompt: "Describe two developments happening at the same time and connect them naturally with 与此同时." },
      { value: "尽管如此", pinyin: "jǐnguǎn rú cǐ", meaning: "despite this; nevertheless", prompt: "State a difficulty or limitation, then use 尽管如此 to introduce a contrasting response or outcome." }
    ],
    9: [
      { value: "由此可见", pinyin: "yóu cǐ kě jiàn", meaning: "from this it can be seen that……", prompt: "Give a brief observation and draw a logical conclusion using 由此可见." },
      { value: "不仅如此……更……", pinyin: "bùjǐn rú cǐ……gèng……", meaning: "not only that……, even more……", prompt: "Build an argument by adding a stronger point. Use 不仅如此 and 更 to show the development." },
      { value: "相较之下", pinyin: "xiāng jiào zhī xià", meaning: "by comparison; in contrast", prompt: "Compare two situations, approaches or outcomes and make the contrast clear using 相较之下." }
    ]
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function shuffle(items) {
    var copy = items.slice();
    for (var i = copy.length - 1; i > 0; i -= 1) {
      var j = Math.floor(Math.random() * (i + 1));
      var temp = copy[i];
      copy[i] = copy[j];
      copy[j] = temp;
    }
    return copy;
  }

  function difficultyFor(level) {
    if (level <= 3) return "beginner";
    if (level <= 6) return "intermediate";
    return "advanced";
  }


  function normalizePinyinKey(value) {
    var normalized = String(value || "")
      .toLowerCase()
      .replace(/[üǖǘǚǜ]/g, "v")
      .replace(/u:/g, "v");
    if (typeof normalized.normalize === "function") {
      normalized = normalized.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    }
    return normalized.replace(/[1-5]/g, "").replace(/[^a-zv]/g, "");
  }

  function buildPinyinIndex() {
    var vocabulary = window.MandarinWritingVocabulary;
    if (!Array.isArray(vocabulary) || !vocabulary.length) return null;

    var index = Object.create(null);
    vocabulary.forEach(function (item) {
      if (!item || !item.h) return;
      var readings = [];
      [item.pk, item.learnerPinyin, item.p].forEach(function (raw) {
        String(raw || "").split(/\s*\/\s*/).forEach(function (reading) {
          var key = normalizePinyinKey(reading);
          if (key && readings.indexOf(key) === -1) readings.push(key);
        });
      });
      if (!readings.length) return;

      var candidate = {
        hanzi: String(item.h),
        pinyin: String(item.learnerPinyin || item.p || item.pk || ""),
        meaning: String(item.learnerMeaning || item.e || "").replace(/\s+/g, " ").trim(),
        frequency: Number(item.f) > 0 ? Number(item.f) : 100000000
      };

      readings.forEach(function (key) {
        if (!index[key]) index[key] = [];
        if (!index[key].some(function (existing) { return existing.hanzi === candidate.hanzi; })) {
          index[key].push(candidate);
        }
      });
    });

    Object.keys(index).forEach(function (key) {
      index[key].sort(function (a, b) {
        return a.frequency - b.frequency || a.hanzi.localeCompare(b.hanzi);
      });
    });
    return index;
  }

  function getPinyinIndex() {
    if (!PINYIN_INDEX) PINYIN_INDEX = buildPinyinIndex();
    return PINYIN_INDEX;
  }

  function renderPinyinCandidates() {
    var textarea = byId("writing-answer");
    var panel = byId("writing-pinyin-candidates");
    if (!textarea || !panel) return;

    var cursor = textarea.selectionStart;
    var beforeCursor = textarea.value.slice(0, cursor);
    var token = beforeCursor.match(/[A-Za-züÜvV:1-5]+$/);
    if (!token) {
      ACTIVE_PINYIN_RANGE = null;
      panel.hidden = true;
      panel.innerHTML = "";
      return;
    }

    var key = normalizePinyinKey(token[0]);
    if (key.length < 2) {
      ACTIVE_PINYIN_RANGE = null;
      panel.hidden = true;
      panel.innerHTML = "";
      return;
    }

    var index = getPinyinIndex();
    var matches = index && index[key] ? index[key] : [];
    if (!matches.length) {
      ACTIVE_PINYIN_RANGE = null;
      panel.hidden = true;
      panel.innerHTML = "";
      return;
    }

    ACTIVE_PINYIN_RANGE = {
      start: cursor - token[0].length,
      end: cursor
    };

    var visible = matches.slice(0, 12);
    panel.innerHTML =
      '<div class="writing-pinyin-match-label">Choose the intended Hanzi for <strong>' +
        escapeHtml(token[0]) + '</strong></div>' +
      '<div class="writing-pinyin-candidate-list">' +
        visible.map(function (candidate) {
          var meaning = candidate.meaning.length > 62
            ? candidate.meaning.slice(0, 59) + "…"
            : candidate.meaning;
          return '<button type="button" class="writing-pinyin-candidate" data-writing-hanzi="' +
            escapeHtml(candidate.hanzi) + '" title="' + escapeHtml(candidate.meaning) + '">' +
            '<strong lang="zh-CN">' + escapeHtml(candidate.hanzi) + '</strong>' +
            '<span><small>' + escapeHtml(candidate.pinyin) + '</small>' +
            (meaning ? '<em>' + escapeHtml(meaning) + '</em>' : '') + '</span>' +
          '</button>';
        }).join("") +
      '</div>';
    panel.hidden = false;
  }

  function insertPinyinCandidate(hanzi) {
    var textarea = byId("writing-answer");
    var range = ACTIVE_PINYIN_RANGE;
    if (!textarea || !range || !hanzi) return;

    textarea.setRangeText(hanzi, range.start, range.end, "end");
    ACTIVE_PINYIN_RANGE = null;
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    textarea.focus();
  }

  function connectorDeck(level, count) {
    var source = BANKS[level] || BANKS[1];
    var deck = [];
    while (deck.length < count) deck = deck.concat(shuffle(source));
    return deck.slice(0, count);
  }

  function renderIntro() {
    SESSION = null;
    byId(ROOT_ID).innerHTML =
      '<div class="writing-hero">' +
        '<div><span class="writing-eyebrow">HSK 1–9 · SENTENCE CONSTRUCTION</span>' +
          '<h3>Turn a connecting word into your own sentence.</h3>' +
          '<p>Each question gives you a connector and a writing prompt. Write in simplified Chinese, submit your sentence, and receive an AI assessment with a score, explanation and suggested correction.</p></div>' +
        '<div class="writing-hero-symbol" aria-hidden="true">写</div>' +
      '</div>' +
      '<div class="writing-setup-card">' +
        '<div class="writing-setup-field"><label for="writing-level">HSK level</label>' +
          '<select id="writing-level" class="filter-select">' +
            '<option value="1">HSK 1 · Beginner</option><option value="2">HSK 2 · Beginner</option><option value="3">HSK 3 · Beginner</option>' +
            '<option value="4">HSK 4 · Intermediate</option><option value="5">HSK 5 · Intermediate</option><option value="6">HSK 6 · Intermediate</option>' +
            '<option value="7">HSK 7 · Advanced</option><option value="8">HSK 8 · Advanced</option><option value="9">HSK 9 · Advanced</option>' +
          '</select></div>' +
        '<div class="writing-setup-field"><label for="writing-count">Questions per test</label>' +
          '<select id="writing-count" class="filter-select"><option value="5">5 questions</option><option value="10">10 questions</option></select></div>' +
        '<button type="button" class="btn btn-primary writing-start" id="writing-start">Start writing test →</button>' +
      '</div>' +
      '<div class="writing-howto"><h4>How it works</h4>' +
        '<div class="writing-howto-grid"><div><strong>01 · Read</strong><span>Study the connector, pinyin and meaning.</span></div>' +
          '<div><strong>02 · Write</strong><span>Create your own complete Mandarin sentence.</span></div>' +
          '<div><strong>03 · Get marked</strong><span>Receive a score out of 10, grammar feedback and a natural correction.</span></div></div>' +
      '</div>' +
      '<p class="writing-level-note">The connector bank progresses in difficulty from HSK 1 to HSK 9. The main vocabulary dataset groups HSK 7–9 into one advanced band; this writing test keeps levels 7, 8 and 9 as separate practice stages.</p>';

    byId("writing-start").addEventListener("click", startTest);
  }

  function startTest() {
    var level = Number(byId("writing-level").value);
    var count = Number(byId("writing-count").value);
    SESSION = {
      level: level,
      count: count,
      index: 0,
      deck: connectorDeck(level, count),
      results: []
    };
    renderChallenge();
  }

  function renderChallenge() {
    var task = SESSION.deck[SESSION.index];
    var level = SESSION.level;
    var progress = Math.round((SESSION.index / SESSION.count) * 100);
    var guidance = level <= 3
      ? "Aim for one clear, simple sentence."
      : level <= 6
        ? "Aim for one complete sentence with a clear relationship between its clauses."
        : "Aim for a precise, natural sentence with a clear logical relationship.";

    byId(ROOT_ID).innerHTML =
      '<div class="writing-session-header"><div><span class="writing-eyebrow">HSK ' + level + ' · WRITING TEST</span>' +
        '<h3>Question ' + (SESSION.index + 1) + ' of ' + SESSION.count + '</h3></div>' +
        '<button type="button" class="btn btn-secondary writing-exit" id="writing-exit">End test</button></div>' +
      '<div class="writing-progress"><span style="width:' + progress + '%"></span></div>' +
      '<article class="writing-task-card">' +
        '<div class="writing-task-meta"><span>YOUR CONNECTOR</span><span>Sentence construction</span></div>' +
        '<div class="writing-connector"><strong lang="zh-CN">' + escapeHtml(task.value) + '</strong>' +
          '<span class="writing-connector-pinyin">' + escapeHtml(task.pinyin) + '</span>' +
          '<span class="writing-connector-meaning">' + escapeHtml(task.meaning) + '</span></div>' +
        '<p class="writing-prompt">' + escapeHtml(task.prompt) + '</p>' +
        '<label class="writing-answer-label" for="writing-answer">Write your sentence in Mandarin</label>' +
        '<textarea id="writing-answer" class="writing-answer" rows="4" maxlength="800" placeholder="Type Pinyin here, then choose a Hanzi suggestion…" lang="zh-CN"></textarea>' +
        '<div class="writing-pinyin-helper"><span>Type Pinyin directly in the answer box (for example: wo, ni, xuexi). Choose a suggestion to replace it with Hanzi. For longer phrases, select one word at a time.</span>' +
          '<div id="writing-pinyin-candidates" class="writing-pinyin-candidates" hidden aria-live="polite"></div></div>' +
        '<div class="writing-answer-footer"><span>' + escapeHtml(guidance) + '</span><span id="writing-char-count">0 / 800</span></div>' +
        '<div class="writing-submit-row"><button type="button" class="btn btn-primary" id="writing-mark">Mark my sentence</button></div>' +
        '<div id="writing-feedback" class="writing-feedback" aria-live="polite"></div>' +
      '</article>' +
      '<p class="writing-assessment-note">Marking checks whether the sentence answers the prompt, uses the connector correctly, and is grammatical, meaningful and natural for the selected level.</p>';

    byId("writing-exit").addEventListener("click", renderIntro);
    byId("writing-mark").addEventListener("click", markSentence);
    byId("writing-answer").addEventListener("input", function () {
      byId("writing-char-count").textContent = this.value.length + " / 800";
      if (SESSION && SESSION.results[SESSION.index]) {
        delete SESSION.results[SESSION.index];
        byId("writing-feedback").innerHTML =
          '<p class="writing-edit-notice">Your sentence has changed. Mark the revised version again before moving on.</p>';
      }
      renderPinyinCandidates();
    });
    var candidatePanel = byId("writing-pinyin-candidates");
    candidatePanel.addEventListener("mousedown", function (event) {
      if (event.target.closest && event.target.closest(".writing-pinyin-candidate")) event.preventDefault();
    });
    candidatePanel.addEventListener("click", function (event) {
      var candidate = event.target.closest ? event.target.closest(".writing-pinyin-candidate") : null;
      if (candidate) insertPinyinCandidate(candidate.getAttribute("data-writing-hanzi"));
    });
  }

  function parseReply(reply) {
    var text = String(reply || "");
    var first = text.indexOf("{");
    var last = text.lastIndexOf("}");
    if (first < 0 || last <= first) throw new Error("The sentence checker returned an unreadable result.");
    return JSON.parse(text.slice(first, last + 1));
  }

  async function markSentence() {
    if (!SESSION) return;
    var sentenceInput = byId("writing-answer");
    var feedback = byId("writing-feedback");
    var button = byId("writing-mark");
    var sentence = sentenceInput.value.trim();
    var task = SESSION.deck[SESSION.index];

    if (!sentence) {
      feedback.innerHTML = '<p class="writing-error">Write a sentence before submitting.</p>';
      sentenceInput.focus();
      return;
    }
    if (!/[\u3400-\u9fff]/.test(sentence)) {
      feedback.innerHTML = '<p class="writing-error">Please write your answer in Chinese characters, not only in pinyin or English.</p>';
      sentenceInput.focus();
      return;
    }

    button.disabled = true;
    button.textContent = "Marking sentence…";
    feedback.innerHTML = '<div class="writing-checking">Checking connector use, grammar and naturalness…</div>';

    try {
      var response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "sentence-check",
          level: difficultyFor(SESSION.level),
          hskLevel: SESSION.level,
          sentence: sentence,
          connector: task.value,
          prompt: task.prompt
        })
      });
      var data = await response.json().catch(function () { return {}; });
      if (!response.ok) throw new Error(data.error || "The sentence checker could not respond.");
      var result = parseReply(data.reply);
      var score = Number(result.score);
      if (!Number.isFinite(score)) throw new Error("The sentence checker did not provide a valid score.");
      score = Math.max(0, Math.min(10, Math.round(score)));

      SESSION.results[SESSION.index] = {
        connector: task.value,
        sentence: sentence,
        score: score,
        correct: Boolean(result.correct),
        feedback: String(result.feedback || ""),
        correction: String(result.correction || ""),
        pinyin: String(result.pinyin || ""),
        translation: String(result.translation || "")
      };
      renderMarkingResult();
      button.disabled = false;
      button.textContent = "Mark revised sentence";
    } catch (error) {
      button.disabled = false;
      button.textContent = "Try marking again";
      feedback.innerHTML =
        '<div class="writing-error-panel"><strong>Marking unavailable</strong><p>' +
          escapeHtml(error.message) + '</p><small>Your sentence is still here. Please try again.</small></div>';
    }
  }

  function renderMarkingResult() {
    var result = SESSION.results[SESSION.index];
    var feedback = byId("writing-feedback");
    feedback.innerHTML =
      '<div class="writing-result ' + (result.correct ? "is-correct" : "needs-work") + '">' +
        '<div class="writing-result-top"><div><span class="writing-result-kicker">' +
          (result.correct ? "GOOD WORK" : "KEEP PRACTISING") + '</span><strong>' +
          (result.correct ? "Your sentence works well." : "Your sentence needs revision.") +
        '</strong></div><div class="writing-score">' + result.score + '<small>/10</small></div></div>' +
        '<div class="writing-feedback-copy">' + escapeHtml(result.feedback || "No additional feedback was provided.") + '</div>' +
      '</div>' +
      (result.correction ? '<div class="writing-correction"><span>Suggested natural version</span><strong lang="zh-CN">' +
        escapeHtml(result.correction) + '</strong>' +
        (result.pinyin ? '<small>' + escapeHtml(result.pinyin) + '</small>' : '') +
        (result.translation ? '<small>' + escapeHtml(result.translation) + '</small>' : '') +
      '</div>' : '') +
      '<div class="writing-result-actions"><span>You can edit your sentence and mark it again, or continue to the next connector.</span>' +
        '<button type="button" class="btn btn-primary" id="writing-next">' +
          (SESSION.index === SESSION.count - 1 ? "View test results →" : "Next connector →") +
        '</button></div>';

    byId("writing-next").addEventListener("click", function () {
      if (SESSION.index < SESSION.count - 1) {
        SESSION.index += 1;
        renderChallenge();
      } else {
        renderSummary();
      }
    });
  }

  function renderSummary() {
    var results = SESSION.results.filter(Boolean);
    var total = results.reduce(function (sum, item) { return sum + item.score; }, 0);
    var average = results.length ? (total / results.length).toFixed(1) : "0.0";
    var correct = results.filter(function (item) { return item.correct; }).length;

    byId(ROOT_ID).innerHTML =
      '<div class="writing-summary-card">' +
        '<span class="writing-eyebrow">TEST COMPLETED · HSK ' + SESSION.level + '</span>' +
        '<h3>Your writing results</h3>' +
        '<div class="writing-summary-score">' + average + '<small>/10 average</small></div>' +
        '<div class="writing-summary-stats"><div><strong>' + results.length + '/' + SESSION.count + '</strong><span>Marked sentences</span></div>' +
          '<div><strong>' + correct + '</strong><span>Marked as correct</span></div></div>' +
        '<div class="writing-summary-list"><h4>Question review</h4>' +
          results.map(function (item, index) {
            return '<div class="writing-summary-row"><div><strong>' + (index + 1) + '. ' +
              escapeHtml(item.connector) + '</strong><span lang="zh-CN">' + escapeHtml(item.sentence) +
              '</span></div><b>' + item.score + '/10</b></div>';
          }).join("") +
        '</div>' +
        '<div class="writing-summary-actions"><button type="button" class="btn btn-secondary" id="writing-back">Choose another level</button>' +
          '<button type="button" class="btn btn-primary" id="writing-restart">Try this level again</button></div>' +
      '</div>';

    byId("writing-back").addEventListener("click", renderIntro);
    byId("writing-restart").addEventListener("click", function () {
      var level = SESSION.level;
      var count = SESSION.count;
      SESSION = { level: level, count: count, index: 0, deck: connectorDeck(level, count), results: [] };
      renderChallenge();
    });
  }

  function init() {
    if (byId(ROOT_ID)) renderIntro();
  }

  document.addEventListener("DOMContentLoaded", init);
})();