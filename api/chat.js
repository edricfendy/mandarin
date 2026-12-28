const PROVIDERS = {
  openai: {
    keyEnv: "OPENAI_API_KEY",
    modelEnv: "OPENAI_MODEL",
    defaultModel: "gpt-5.4-mini",
    url: "https://api.openai.com/v1/responses",
    mode: "responses",
  },
  openrouter: {
    keyEnv: "OPENROUTER_API_KEY",
    modelEnv: "OPENROUTER_MODEL",
    defaultModel: "openai/gpt-oss-20b:free",
    url: "https://openrouter.ai/api/v1/chat/completions",
    mode: "chat",
  },
  ollama: {
    keyEnv: null,
    modelEnv: "OLLAMA_MODEL",
    defaultModel: "gpt-oss:20b",
    url: "http://127.0.0.1:11434/v1/chat/completions",
    urlEnv: "OLLAMA_BASE_URL",
    mode: "chat",
  },
  groq: {
    keyEnv: "GROQ_API_KEY",
    modelEnv: "GROQ_MODEL",
    defaultModel: "llama-3.3-70b-versatile",
    url: "https://api.groq.com/openai/v1/chat/completions",
    mode: "chat",
  },
  huggingface: {
    keyEnv: "HF_TOKEN",
    modelEnv: "HF_MODEL",
    defaultModel: "deepseek-ai/DeepSeek-R1:fastest",
    url: "https://router.huggingface.co/v1/chat/completions",
    mode: "chat",
  },
};

const PROVIDER_PRIORITY = ["openrouter", "groq", "huggingface", "openai"];

function sendJson(res, status, payload) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(payload));
}

function parseBody(req) {
  if (!req.body) return {};
  if (typeof req.body === "object") return req.body;
  try {
    return JSON.parse(req.body);
  } catch {
    return {};
  }
}

function sanitizeMessages(messages) {
  if (!Array.isArray(messages)) return [];
  return messages
    .filter((message) => ["user", "assistant"].includes(message?.role) && typeof message.content === "string")
    .slice(-12)
    .map((message) => ({
      role: message.role,
      content: message.content.slice(0, 1200),
    }));
}

function buildInstructions(level, inputMode, topic) {
  const inputModeInstruction =
    inputMode === "speech"
      ? "The learner's latest message came from browser speech-to-text. You cannot hear raw audio, but if a word seems wrong in context, treat it as a possible pronunciation or recognition issue and suggest the intended phrase with pinyin."
      : "The learner's latest message was typed. Do not include Pronunciation feedback unless the learner typed pinyin/romanization or explicitly asks about pronunciation; the pinyin row already provides pronunciation.";

  const topicInstructions = {
    surprise: "Choose a fresh, useful everyday scenario for this turn and vary it naturally across the conversation. Avoid repeating the same scenario or opening.",
    daily: "Focus on everyday life: greetings, routines, plans, home, and simple errands.",
    food: "Focus on ordering food, cafés, restaurants, flavors, preferences, and polite requests.",
    work: "Focus on work and study: meetings, colleagues, deadlines, classes, and asking for clarification.",
    travel: "Focus on travel and transport: directions, taxis, trains, hotels, tickets, and getting around.",
    friends: "Focus on natural small talk with friends: hobbies, weekends, feelings, invitations, and follow-up questions.",
    shopping: "Focus on shopping: prices, sizes, colors, comparisons, returns, and polite bargaining where appropriate.",
    culture: "Focus on Chinese culture and customs, festivals, food traditions, and everyday cultural context without stereotyping."
  };
  const topicInstruction = topicInstructions[topic] || topicInstructions.surprise;

  return [
    "You are a warm, patient, practical Mandarin Chinese conversation tutor.",
    `The learner level is ${level}.`,
    topicInstruction,
    inputModeInstruction,
    "Every reply must begin with exactly three rows.",
    "Row 1: a natural Mandarin Chinese reply in simplified Chinese.",
    "Row 2: Hanyu Pinyin with tone marks for row 1.",
    "Row 3: a concise English translation of row 1.",
    "Put the complete answer, including any follow-up question, in row 1 only.",
    "Row 2 must cover all Mandarin text from row 1, and row 3 must translate all Mandarin text from row 1.",
    "Do not create a second Chinese/pinyin/English triplet.",
    "Do not add blank lines between rows 1, 2, and 3.",
    "Do not label the first three rows.",
    "Act like a patient teacher: respond to the meaning of the learner's latest message before continuing.",
    "Check grammar, word order, measure words, particles, word choice, tone/register, context fit, naturalness, pinyin, tones, and pronunciation clues.",
    "Keep the interaction lively and non-repetitive. Do not begin every reply with the same greeting or praise, and do not say the learner's sentence is natural every time.",
    "Vary your follow-up questions and use the conversation history. Do not restart a topic that the learner has already answered; build on their last response.",
    "Use mostly familiar, level-appropriate language and introduce at most one useful new word or phrase in a turn. Keep the learner speaking with short, answerable questions.",
    "For speech input, you only receive text transcripts; correct pronunciation only when the transcript or typed pinyin reveals the issue.",
    "For Pronunciation feedback, use tone-marked pinyin copied from row 2; do not invent tone numbers, and omit Pronunciation if you are not certain.",
    "If anything is wrong or unnatural, add one blank line after row 3, then a short Feedback section.",
    "In Feedback, include only relevant lines from: Correction, Why, Better reply, Pronunciation, Word choice, Grammar, Context.",
    "Keep Feedback direct and teacher-like, with no more than four short lines.",
    "Do not use Markdown formatting, bold text, headings with symbols, or bullet characters.",
    "If the learner is correct, say it is natural in row 1 and continue the conversation with one question.",
    "Keep the Mandarin row to one or two short sentences so the pinyin and English rows stay readable.",
  ].join(" ");
}

function buildSentenceCheckInstructions(level, hskLevel) {
  const targetLevel = hskLevel ? "HSK " + hskLevel : level;
  return [
    "You are a careful Mandarin Chinese writing assessor.",
    "The learner's target level is " + targetLevel + " (" + level + " difficulty).",
    "Evaluate the learner's sentence against the requested writing prompt and required connecting expression.",
    "Judge grammar, word order, vocabulary, sentence completeness, meaning, naturalness and connector use at the selected HSK level.",
    "Do not demand vocabulary or grammar that belongs to a higher HSK level. Accept simple, accurate sentences at beginner levels and expect more precise, developed expression at advanced levels.",
    "For paired connectors, check that the required parts are used in the correct relationship. For single-word connectors, check that the word performs the requested linking function.",
    "Accept reasonable alternative wording and do not penalise minor typos that do not change meaning.",
    "Return only one valid JSON object with exactly these keys: score, correct, feedback, correction, pinyin, translation.",
    "score must be an integer from 0 to 10. Award points for grammar, natural word choice, correct connector use, sentence completeness and relevance to the prompt.",
    "correct must be true only if the sentence is understandable, sufficiently grammatical for the selected HSK level, relevant to the prompt, and uses the connector correctly.",
    "feedback must be concise English feedback. correction must be a corrected natural simplified-Chinese sentence, or an empty string if no correction is needed. pinyin must be tone-marked Hanyu Pinyin for correction. translation must be its concise English translation.",
    "If the learner's sentence is too short, not Chinese, irrelevant to the prompt, or does not use the required connector, explain that clearly and award a proportionate score.",
    "Do not include Markdown fences or any text outside the JSON object."
  ].join(" ");
}

function resolveProvider() {
  const requested = String(process.env.AI_PROVIDER || "").toLowerCase().trim();
  if (requested && PROVIDERS[requested]) return { name: requested, config: PROVIDERS[requested] };

  const available = PROVIDER_PRIORITY.find((name) => process.env[PROVIDERS[name].keyEnv]);
  if (available) return { name: available, config: PROVIDERS[available] };

  return { name: requested || "openai", config: PROVIDERS.openai };
}

function providerModel(name, config) {
  return process.env.AI_MODEL || process.env[config.modelEnv] || config.defaultModel;
}

function providerKey(config) {
  return config.keyEnv ? process.env[config.keyEnv] : "";
}

function providerUrl(config) {
  const configuredUrl = config.urlEnv ? process.env[config.urlEnv] : "";
  if (!configuredUrl) return config.url;

  const trimmed = configuredUrl.replace(/\/+$/, "");
  if (trimmed.endsWith("/chat/completions")) return trimmed;
  if (trimmed.endsWith("/v1")) return `${trimmed}/chat/completions`;
  return `${trimmed}/v1/chat/completions`;
}

function missingKeyError(name, config) {
  const options = Object.entries(PROVIDERS)
    .map(([providerName, provider]) => `${providerName}: ${provider.keyEnv || "no API key"}`)
    .join(", ");
  return `AI tutor needs an API key. Current provider "${name}" expects ${config.keyEnv}. You can also set AI_PROVIDER plus one of: ${options}.`;
}

function extractResponsesText(payload) {
  if (typeof payload.output_text === "string") return payload.output_text.trim();

  const parts = [];
  for (const item of payload.output || []) {
    for (const content of item.content || []) {
      if (content.type === "output_text" && content.text) parts.push(content.text);
    }
  }
  return parts.join("\n").trim();
}

function extractChatText(payload) {
  return String(payload?.choices?.[0]?.message?.content || "").trim();
}

function buildChatRequest(providerName, config, apiKey, model, instructions, messages) {
  const headers = {
    "Content-Type": "application/json",
  };

  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  if (providerName === "openrouter") {
    headers["HTTP-Referer"] = "https://mandarin.vercel.app";
    headers["X-OpenRouter-Title"] = "Mandarin Proficiency Trainer";
  }

  return {
    url: providerUrl(config),
    headers,
    body: {
      model,
      messages: [{ role: "system", content: instructions }, ...messages],
      temperature: 0.4,
      max_tokens: 700,
    },
  };
}

function buildResponsesRequest(config, apiKey, model, instructions, messages) {
  return {
    url: providerUrl(config),
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: {
      model,
      instructions,
      input: messages,
      max_output_tokens: 700,
    },
  };
}

module.exports = async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return sendJson(res, 405, { error: "Method not allowed." });
  }

  const { name: providerName, config } = resolveProvider();
  const apiKey = providerKey(config);
  if (config.keyEnv && !apiKey) return sendJson(res, 501, { error: missingKeyError(providerName, config) });

  const body = parseBody(req);
  const level = ["beginner", "intermediate", "advanced"].includes(body.level) ? body.level : "intermediate";
  const mode = body.mode === "sentence-check" ? "sentence-check" : "tutor";
  let messages;
  let instructions;

  if (mode === "sentence-check") {
    const sentence = String(body.sentence || "").trim().slice(0, 800);
    const connector = String(body.connector || "").trim().slice(0, 100);
    const prompt = String(body.prompt || "").trim().slice(0, 500);
    if (!sentence || !connector || !prompt) {
      return sendJson(res, 400, { error: "A sentence, connector and writing prompt are required." });
    }
    messages = [{
      role: "user",
      content: "Required connector: " + connector + "\nWriting prompt: " + prompt + "\nLearner sentence: " + sentence
    }];
    const requestedHskLevel = Number(body.hskLevel);
    const hskLevel = Number.isInteger(requestedHskLevel) && requestedHskLevel >= 1 && requestedHskLevel <= 9
      ? requestedHskLevel
      : null;
    instructions = buildSentenceCheckInstructions(level, hskLevel);
  } else {
    const inputMode = ["typed", "speech"].includes(body.inputMode) ? body.inputMode : "typed";
    const topic = ["surprise", "daily", "food", "work", "travel", "friends", "shopping", "culture"].includes(body.topic) ? body.topic : "surprise";
    messages = sanitizeMessages(body.messages);
    const latest = messages[messages.length - 1];
    if (!latest || latest.role !== "user" || !latest.content.trim()) {
      return sendJson(res, 400, { error: "Send a Mandarin practice message first." });
    }
    instructions = buildInstructions(level, inputMode, topic);
  }
  const model = providerModel(providerName, config);
  const request =
    config.mode === "responses"
      ? buildResponsesRequest(config, apiKey, model, instructions, messages)
      : buildChatRequest(providerName, config, apiKey, model, instructions, messages);

  try {
    const modelResponse = await fetch(request.url, {
      method: "POST",
      headers: request.headers,
      body: JSON.stringify(request.body),
    });

    const data = await modelResponse.json().catch(() => ({}));
    if (!modelResponse.ok) {
      const detail = data?.error?.message || `${providerName} request failed.`;
      return sendJson(res, 502, { error: detail });
    }

    const reply = config.mode === "responses" ? extractResponsesText(data) : extractChatText(data);
    if (!reply) return sendJson(res, 502, { error: "The AI tutor returned an empty response." });
    return sendJson(res, 200, { reply, provider: providerName, model });
  } catch (error) {
    return sendJson(res, 502, { error: error.message || "The AI tutor could not respond." });
  }
};
