// Topic home, flashcards and a short quiz. Shares $, escapeHtml, shuffleList and speakMandarinText with app.js.
const LEARN_STARS_KEY = "mandarin-starred-words-v1";
const LEARN_SEEN_KEY = "mandarin-topic-progress-v1";

function learningMeaningText(item) {
  return window.MandarinDictionary ? window.MandarinDictionary.primary(item) : String(item && item.e || "");
}
function learningMeaningHTML(item, options) {
  return window.MandarinDictionary ? window.MandarinDictionary.render(item, options || {}) : escapeHtml(item && item.e || "");
}

const learn = { topics: [], topic: null, deck: [], index: 0, quiz: [], score: 0, answered: false, difficultyFilter: "All" };

function learnRead(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) || fallback;
  } catch {
    return fallback;
  }
}

function learnWrite(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Flashcards still work when browser storage is unavailable.
  }
}

function learnedCount(topic) {
  const seen = new Set(learnRead(LEARN_SEEN_KEY, []));
  return topic.words.filter((word) => seen.has(word.h)).length;
}

function starredTopic() {
  const starred = new Set(learnRead(LEARN_STARS_KEY, []));
  const words = new Map();
  learn.topics.forEach((topic) => topic.words.forEach((word) => {
    if (starred.has(word.h)) words.set(word.h, word);
  }));
  return { id: "starred", name: "My starred words", icon: "⭐", difficulty: "Mixed", words: [...words.values()] };
}

function renderTopicHome() {
  const starred = starredTopic();
  const topics = starred.words.length ? [starred, ...learn.topics] : learn.topics;
  const filters = ["All", "Foundation", "Intermediate", "Advanced"];
  const visibleTopics = topics.filter((topic) => {
    const difficulty = topic.difficulty || "Foundation";
    return learn.difficultyFilter === "All" || difficulty === learn.difficultyFilter;
  });
  const cards = visibleTopics.map((topic) => {
    const done = learnedCount(topic);
    const percent = Math.round((done / topic.words.length) * 100);
    const difficulty = topic.difficulty || "Foundation";
    return '<button type="button" class="topic-card" data-topic="' + escapeHtml(topic.id) + '">' +
      '<span class="topic-card-top"><span class="topic-icon" aria-hidden="true">' + topic.icon + "</span>" +
      '<span class="topic-level topic-level-' + difficulty.toLowerCase() + '">' + escapeHtml(difficulty) + "</span></span>" +
      '<span class="topic-name">' + escapeHtml(topic.name) + "</span>" +
      '<span class="topic-count">' + done + " of " + topic.words.length + " words learned</span>" +
      '<span class="learn-progress"><span style="width:' + percent + '%"></span></span></button>';
  }).join("");

  $("learn-root").innerHTML =
    '<div class="learn-hero"><div>' +
      "<h2>Build a stronger Mandarin vocabulary</h2>" +
      "<p>Move beyond everyday basics with focused topics, more words per round and challenging vocabulary.</p>" +
    "</div>" +
    '<div class="learn-hero-art" aria-hidden="true"><span>汉</span></div></div>' +
    '<div class="learn-home-toolbar"><h3 class="learn-heading">Explore topics</h3>' +
      '<span class="learn-round-note">15 cards per round · 8 quiz questions</span></div>' +
    '<div class="learn-level-filters" role="group" aria-label="Filter topics by difficulty">' +
      filters.map((filter) => '<button type="button" class="learn-level-filter' +
        (learn.difficultyFilter === filter ? " active" : "") + '" data-difficulty-filter="' + filter + '">' +
        filter + "</button>").join("") +
    "</div>" +
    (cards ? '<div class="topic-grid">' + cards + "</div>" : '<p class="learn-empty">No topics in this difficulty group yet.</p>');

  $("learn-root").querySelectorAll("[data-difficulty-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      learn.difficultyFilter = button.dataset.difficultyFilter;
      renderTopicHome();
    });
  });
  $("learn-root").querySelectorAll("[data-topic]").forEach((button) => {
    button.addEventListener("click", () => {
      const id = button.dataset.topic;
      const topic = id === "starred" ? starredTopic() : learn.topics.find((item) => item.id === id);
      if (topic) startCards(topic);
    });
  });
}

function learnScreen(title, progress, body) {
  $("learn-root").innerHTML =
    '<div class="learn-phone">' +
      '<div class="learn-top"><button type="button" class="learn-back" aria-label="Back to topics">‹</button>' +
      "<h3>" + escapeHtml(title) + "</h3><span></span></div>" +
      '<div class="learn-progress"><span style="width:' + progress + '%"></span></div>' +
      body +
    "</div>";
  $("learn-root").querySelector(".learn-back").addEventListener("click", renderTopicHome);
}

// Words not yet seen come first, ten per round.
function startCards(topic) {
  const seen = new Set(learnRead(LEARN_SEEN_KEY, []));
  const fresh = topic.words.filter((word) => !seen.has(word.h));
  const known = shuffleList(topic.words.filter((word) => seen.has(word.h)));
  learn.topic = topic;
  learn.deck = fresh.concat(known).slice(0, 15);
  learn.index = 0;
  renderCard();
}

function renderCard() {
  const word = learn.deck[learn.index];
  const starred = learnRead(LEARN_STARS_KEY, []).includes(word.h);
  const seen = learnRead(LEARN_SEEN_KEY, []);
  if (!seen.includes(word.h)) learnWrite(LEARN_SEEN_KEY, seen.concat(word.h));
  const last = learn.index === learn.deck.length - 1;

  learnScreen(learn.topic.name, ((learn.index + 1) / learn.deck.length) * 100,
    '<div class="flash-card">' +
      '<button type="button" class="flash-star' + (starred ? " is-on" : "") + '" aria-pressed="' + starred + '" aria-label="Star this word">★</button>' +
      '<div class="flash-hanzi' + (word.h.length > 2 ? " is-long" : "") + '" lang="zh-CN">' + escapeHtml(word.h) + "</div>" +
      '<button type="button" class="flash-sound">' + escapeHtml(word.p) + ' <span aria-hidden="true">🔊</span></button>' +
      '<div class="flash-meaning">' + learningMeaningHTML(word) + "</div>" +
    "</div>" +
    '<p class="learn-count">Card ' + (learn.index + 1) + " of " + learn.deck.length + "</p>" +
    '<div class="learn-actions">' +
      (learn.index ? '<button type="button" class="btn btn-secondary" id="learn-prev">Back</button>' : "") +
      '<button type="button" class="btn btn-primary" id="learn-next">' + (last ? "Take the quiz" : "Next") + "</button>" +
    "</div>");

  $("learn-root").querySelector(".flash-sound").addEventListener("click", () => speakMandarinText(word.h, 0.78, "zh-CN"));
  $("learn-root").querySelector(".flash-star").addEventListener("click", () => {
    const stars = learnRead(LEARN_STARS_KEY, []);
    learnWrite(LEARN_STARS_KEY, stars.includes(word.h) ? stars.filter((h) => h !== word.h) : stars.concat(word.h));
    renderCard();
  });
  if (learn.index) $("learn-prev").addEventListener("click", () => { learn.index -= 1; renderCard(); });
  $("learn-next").addEventListener("click", () => {
    if (!last) {
      learn.index += 1;
      renderCard();
      return;
    }
    learn.quiz = shuffleList(learn.deck).slice(0, Math.min(8, learn.deck.length));
    learn.index = 0;
    learn.score = 0;
    renderTopicQuestion();
  });
}

function renderTopicQuestion() {
  const word = learn.quiz[learn.index];
  const correctMeaning = learningMeaningText(word);
  const pool = new Map(learn.topics.flatMap((topic) => topic.words).map((item) => [learningMeaningText(item), item]));
  pool.delete(correctMeaning);
  const sameTopic = shuffleList(learn.topic.words.filter((item) => learningMeaningText(item) !== correctMeaning));
  const others = shuffleList([...pool.values()]);
  const wrong = [...new Set(sameTopic.concat(others).map((item) => learningMeaningText(item)))].slice(0, 3);
  const options = shuffleList([correctMeaning, ...wrong]);
  learn.answered = false;

  learnScreen("Learning", (learn.index / learn.quiz.length) * 100,
    '<p class="quiz-question">Choose the most accurate English meaning</p>' +
    '<div class="flash-hanzi quiz-hanzi' + (word.h.length > 2 ? " is-long" : "") + '" lang="zh-CN">' + escapeHtml(word.h) + "</div>" +
    '<div class="quiz-choices">' + options.map((option) =>
      '<button type="button" class="quiz-choice" data-answer="' + escapeHtml(option) + '">' + escapeHtml(option) + "</button>").join("") +
    "</div>" +
    '<p class="learn-count" aria-live="polite" id="learn-feedback">Question ' + (learn.index + 1) + " of " + learn.quiz.length + "</p>" +
    '<div class="learn-actions"><button type="button" class="btn btn-primary" id="learn-next" disabled>Next</button></div>');

  const buttons = $("learn-root").querySelectorAll(".quiz-choice");
  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      if (learn.answered) return;
      learn.answered = true;
      const correct = button.dataset.answer === correctMeaning;
      if (correct) learn.score += 1;
      buttons.forEach((item) => {
        item.disabled = true;
        if (item.dataset.answer === correctMeaning) item.classList.add("is-correct");
      });
      if (!correct) button.classList.add("is-wrong");
      $("learn-feedback").textContent = (correct ? "Correct! " : "Not quite. ") + word.h + " (" + word.p + ") means " + correctMeaning + ".";
      $("learn-next").disabled = false;
    });
  });
  $("learn-next").addEventListener("click", () => {
    learn.index += 1;
    if (learn.index < learn.quiz.length) renderTopicQuestion();
    else renderTopicResult();
  });
}

function renderTopicResult() {
  learnScreen("Learning", 100,
    '<div class="result-art" aria-hidden="true">🎉</div>' +
    '<h2 class="result-title">' + (learn.score === learn.quiz.length ? "Congratulations!" : "Nice work!") + "</h2>" +
    '<p class="result-text">You answered <b>' + learn.score + " of " + learn.quiz.length + "</b> questions correctly. " +
      "You have learned " + learnedCount(learn.topic) + " of " + learn.topic.words.length + " words in " + escapeHtml(learn.topic.name) + ".</p>" +
    '<div class="learn-actions"><button type="button" class="btn btn-secondary" id="learn-home">All topics</button>' +
    '<button type="button" class="btn btn-primary" id="learn-again">Learn more</button></div>');
  $("learn-home").addEventListener("click", renderTopicHome);
  $("learn-again").addEventListener("click", () => startCards(learn.topic));
}

async function initLearn() {
  try {
    const response = await fetch("data/topics.json");
    if (!response.ok) throw new Error("Could not load the topics.");
    const topics = await response.json();
    let dictionary = typeof state !== "undefined" && Array.isArray(state.vocab) ? state.vocab : [];
    if (!dictionary.length) {
      try {
        const vocabResponse = await fetch("data/vocab.json");
        if (vocabResponse.ok) dictionary = await vocabResponse.json();
      } catch (_) {
        // Topic cards remain available with their built-in concise meanings.
      }
    }
    const dictionaryByHanzi = new Map(dictionary.map((item) => [item.h, item]));
    learn.topics = topics.map((topic) => ({
      ...topic,
      words: topic.words.map((word) => {
        const fullEntry = dictionaryByHanzi.get(word.h);
        return fullEntry ? { ...word, ...fullEntry } : word;
      })
    }));
    renderTopicHome();
  } catch (error) {
    $("learn-root").innerHTML = '<p class="panel-desc">' + escapeHtml(error.message) + "</p>";
  }
}

document.addEventListener("DOMContentLoaded", initLearn);
