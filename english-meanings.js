/* Learner-first English glosses for the Mandarin vocabulary explorer.
   Full CC-CEDICT definitions remain available as expandable reference notes. */
window.MandarinEnglish = (function () {
  "use strict";

  const overrides = {
    "的": ["de", "possessive or attributive particle; of; -'s"],
    "了": ["le", "particle marking a completed action or a change of state"],
    "我": ["wǒ", "I; me"],
    "是": ["shì", "to be; yes"],
    "你": ["nǐ", "you"],
    "他": ["tā", "he; him"],
    "她": ["tā", "she; her"],
    "它": ["tā", "it"],
    "这": ["zhè", "this; these"],
    "那": ["nà", "that; those"],
    "哪": ["nǎ", "which; what"],
    "谁": ["shéi", "who"],
    "在": ["zài", "to be at; to be in; to be doing (an action in progress)"],
    "不": ["bù", "not; no"],
    "有": ["yǒu", "to have; there is; there are"],
    "就": ["jiù", "then; right away; just; exactly; only"],
    "个": ["gè", "general measure word; individual"],
    "人": ["rén", "person; people"],
    "和": ["hé", "and; with; together"],
    "要": ["yào", "to want; to need; have to; will"],
    "说": ["shuō", "to speak; to say; to tell; to explain"],
    "好": ["hǎo", "good; well; fine; okay"],
    "一": ["yī", "one"],
    "也": ["yě", "also; too; as well"],
    "会": ["huì", "can; know how to; will; to meet"],
    "都": ["dōu", "all; both; entirely"],
    "对": ["duì", "correct; right; towards; to; for"],
    "上": ["shàng", "up; above; to go up; to attend"],
    "到": ["dào", "to arrive; to reach; until"],
    "来": ["lái", "to come"],
    "很": ["hěn", "very; quite"],
    "还": ["hái", "still; yet; also; in addition"],
    "去": ["qù", "to go; to go to"],
    "着": ["zhe", "aspect particle marking an ongoing action or state"],
    "想": ["xiǎng", "to think; to want; to miss"],
    "给": ["gěi", "to give; to; for"],
    "能": ["néng", "can; to be able to"],
    "把": ["bǎ", "to hold; to take; object marker used to introduce the object before the verb"],
    "看": ["kàn", "to see; to look at; to watch; to read"],
    "做": ["zuò", "to do; to make"],
    "被": ["bèi", "passive marker; by; quilt"],
    "让": ["ràng", "to let; to allow; to make"],
    "但": ["dàn", "but; however"],
    "为": ["wéi", "to be; to act as; to serve as"],
    "吧": ["ba", "sentence-final particle used to soften a suggestion or request"],
    "得": ["de", "structural particle linking a verb or adjective to a complement"],
    "点": ["diǎn", "point; dot; o'clock; a little; to order"],
    "过": ["guo", "aspect particle marking past experience"],
    "没": ["méi", "not; have not; does not exist"],
    "大": ["dà", "big; large; great"],
    "下": ["xià", "down; below; next; to go down"],
    "从": ["cóng", "from; through; to follow"],
    "中": ["zhōng", "middle; centre; among; within"],
    "里": ["lǐ", "inside; within; in"],
    "外": ["wài", "outside; outer; external"],
    "真": ["zhēn", "real; true; really"],
    "年": ["nián", "year"],
    "用": ["yòng", "to use"],
    "多": ["duō", "many; much; more"],
    "两": ["liǎng", "two; both"],
    "吗": ["ma", "question particle"],
    "天": ["tiān", "day; sky"],
    "等": ["děng", "to wait; to await; and so on"],
    "出": ["chū", "to go out; to come out; to appear"],
    "再": ["zài", "again; once more"],
    "又": ["yòu", "again; also"],
    "可": ["kě", "can; may; be able to"],
    "呢": ["ne", "sentence-final particle used in questions and to indicate continuation"],
    "只": ["zhǐ", "only; merely; just"],
    "次": ["cì", "time; occasion; measure word for occurrences"],
    "将": ["jiāng", "will; about to; to take"],
    "小": ["xiǎo", "small; little; young"],
    "走": ["zǒu", "to walk; to go; to leave"],
    "事": ["shì", "matter; thing"],
    "就是": ["jiù shì", "that is; exactly; precisely; simply"],
    "后": ["hòu", "after; behind; later"],
    "时": ["shí", "time; hour; period"],
    "该": ["gāi", "should; ought to; to be one's turn"],
    "家": ["jiā", "home; family"],
    "前": ["qián", "front; before; earlier"],
    "更": ["gèng", "more; even more; further"],
    "爱": ["ài", "to love; to like"],
    "地": ["de", "adverbial particle used before a verb to indicate manner"],
    "才": ["cái", "only; not until; then; just"],
    "跟": ["gēn", "with; and; to follow"],
    "喜欢": ["xǐ huan", "to like; to enjoy"],
    "吃": ["chī", "to eat"],
    "喝": ["hē", "to drink"],
    "与": ["yǔ", "and; with; to participate in (formal)"],
    "并": ["bìng", "and; furthermore; at the same time"],
    "像": ["xiàng", "to resemble; to be like; to look like"],
    "找": ["zhǎo", "to look for; to find"],
    "快": ["kuài", "fast; quick; soon"],
    "打": ["dǎ", "to hit; to strike; to play; to make (a phone call)"],
    "当": ["dāng", "to be; to act as; when; during"],
    "比": ["bǐ", "to compare; than; ratio"],
    "话": ["huà", "speech; words; what someone says"],
    "所以": ["suǒ yǐ", "so; therefore"],
    "所": ["suǒ", "place; that which; measure word for buildings and institutions"],
    "之": ["zhī", "of; it; him; her (literary)"],
    "月": ["yuè", "month; moon"],
    "觉得": ["jué de", "to feel; to think"],
    "向": ["xiàng", "towards; to; to face"],
    "以": ["yǐ", "by means of; with; according to"],
    "认为": ["rèn wéi", "to believe; to think; to consider"],
    "应该": ["yīng gāi", "should; ought to"],
    "位": ["wèi", "position; place; polite measure word for people"],
    "带": ["dài", "to bring; to take along; to carry; to wear"],
    "死": ["sǐ", "to die; dead"],
    "几": ["jǐ", "how many; how much; several; a few"],
    "见": ["jiàn", "to see; to meet"],
    "种": ["zhǒng", "kind; type; sort; species"],
    "希望": ["xī wàng", "to hope; to wish"],
    "车": ["chē", "car; vehicle"],
    "一些": ["yī xiē", "some; a few"],
    "找到": ["zhǎo dào", "to find"],
    "发现": ["fā xiàn", "to discover; to notice"],
    "大家": ["dà jiā", "everyone; everybody"],
    "听": ["tīng", "to listen; to hear"],
    "手": ["shǒu", "hand"],
    "非常": ["fēi cháng", "very; extremely"],
    "开": ["kāi", "to open; to start; to turn on"],
    "一定": ["yī dìng", "certainly; definitely; must"],
    "却": ["què", "but; yet; however"],
    "叫": ["jiào", "to call; to be called; to shout"],
    "一直": ["yì zhí", "continuously; all along; straight"],
    "生活": ["shēng huó", "life; to live"],
    "孩子": ["hái zi", "child"],
    "这里": ["zhè lǐ", "here; this place"],
    "发生": ["fā shēng", "to happen; to occur"],
    "别": ["bié", "don't; do not; other; another"],
    "请": ["qǐng", "please; to ask; to invite"],
    "不过": ["bú guò", "but; however; only"],
    "钱": ["qián", "money; cash"],
    "公司": ["gōng sī", "company"],
    "不要": ["bù yào", "don't; must not"],
    "本": ["běn", "measure word for books; this; root"],
    "第一": ["dì yī", "first; number one"],
    "回": ["huí", "to return; to go back"],
    "东西": ["dōng xi", "thing; object"],
    "成": ["chéng", "to become; to turn into; to succeed"],
    "为了": ["wèi le", "for; in order to"],
    "三": ["sān", "three"],
    "名": ["míng", "name; measure word for people"],
    "一样": ["yī yàng", "same; alike"],
    "长": ["cháng", "long; length"],
    "重": ["zhòng", "heavy; important; serious"],
    "差": ["chà", "poor; not good; to differ; to be short of"],
    "便": ["biàn", "convenient; then; soon afterwards"],
    "背": ["bèi", "back; to memorize; to turn one's back"],
    "朝": ["cháo", "towards; facing; dynasty"],
    "处": ["chù", "place; location"],
    "藏": ["cáng", "to hide; to store"],
    "角": ["jiǎo", "corner; angle; horn"],
    "省": ["shěng", "province; to save; to economize"],
    "降": ["jiàng", "to fall; to descend"],
    "发": ["fā", "to send out; to issue; to develop"],
    "教": ["jiāo", "to teach; to instruct"],
    "觉": ["jué", "to feel; to realize; to become aware"],
    "空": ["kōng", "empty; space; sky"],
    "难": ["nán", "difficult; hard"],
    "数": ["shù", "number; amount; several"],
    "太": ["tài", "too; very; extremely"],
    "最": ["zuì", "most; -est; the highest degree"],
    "所有": ["suǒ yǒu", "all; every; everything"],
    "于": ["yú", "at; in; to; by; than (formal)"],
    "啦": ["la", "sentence-final particle expressing emphasis, affirmation or a relaxed tone"],
    "哦": ["o", "oh; sentence-final particle expressing realization or acknowledgement"],
    "地方": ["dì fang", "place; location; area"],
    "早": ["zǎo", "early; morning"],
    "晚": ["wǎn", "late; evening"],
    "门": ["mén", "door; gate"],
    "头": ["tóu", "head; top; end"],
    "心": ["xīn", "heart; mind"],
    "名字": ["míng zi", "name"],
    "意思": ["yì si", "meaning; intention; interest; fun"],
    "关系": ["guān xi", "relationship; connection"],
    "方面": ["fāng miàn", "aspect; area; respect"],
    "方法": ["fāng fǎ", "method; way"],
    "变化": ["biàn huà", "change; to change"],
    "名字": ["míng zi", "name"],
    "早上": ["zǎo shang", "morning"],
    "晚上": ["wǎn shang", "evening"],
    "每天": ["měi tiān", "every day"],
    "自己": ["zì jǐ", "oneself; one's own"],
    "他们": ["tā men", "they; them"],
    "我们": ["wǒ men", "we; us"],
    "你们": ["nǐ men", "you (plural)"],
    "她们": ["tā men", "they (female)"],
    "它们": ["tā men", "they (things or animals)"],
    "什么": ["shén me", "what; something; anything"],
    "怎么": ["zěn me", "how; what; why"],
    "多少": ["duō shao", "how many; how much"],
    "哪里": ["nǎ lǐ", "where; which place"],
    "那里": ["nà lǐ", "there; that place"],
    "那么": ["nà me", "so; like that; to that extent"],
    "这样": ["zhè yàng", "like this; this way"],
    "时候": ["shí hou", "time; moment"],
    "时间": ["shí jiān", "time; period"],
    "现在": ["xiàn zài", "now; at present"],
    "今天": ["jīn tiān", "today"],
    "明天": ["míng tiān", "tomorrow"],
    "昨天": ["zuó tiān", "yesterday"],
    "因为": ["yīn wèi", "because; because of"],
    "如果": ["rú guǒ", "if"],
    "但是": ["dàn shì", "but; however"],
    "还是": ["hái shi", "or; still"],
    "一起": ["yì qǐ", "together"],
    "已经": ["yǐ jīng", "already"],
    "可能": ["kě néng", "possible; maybe; might"],
    "需要": ["xū yào", "to need; to require"],
    "知道": ["zhī dào", "to know"],
    "认识": ["rèn shi", "to know; to be acquainted with; to recognize"],
    "学习": ["xué xí", "to study; to learn"],
    "学生": ["xué sheng", "student"],
    "老师": ["lǎo shī", "teacher"],
    "学校": ["xué xiào", "school"],
    "朋友": ["péng you", "friend"],
    "工作": ["gōng zuò", "work; job; to work"],
    "问题": ["wèn tí", "question; problem; issue"],
    "事情": ["shì qing", "matter; thing; affair"],
    "开始": ["kāi shǐ", "to begin; to start"],
    "结束": ["jié shù", "to end; to finish"],
    "了解": ["liǎo jiě", "to understand; to find out"],
    "告诉": ["gào su", "to tell; to inform"],
    "帮助": ["bāng zhù", "to help; to assist"],
    "准备": ["zhǔn bèi", "to prepare; to get ready"],
    "安排": ["ān pái", "to arrange; to schedule"],
    "参加": ["cān jiā", "to take part in; to attend"],
    "完成": ["wán chéng", "to complete; to finish"],
    "提高": ["tí gāo", "to improve; to raise"],
    "影响": ["yǐng xiǎng", "to influence; to affect"],
    "决定": ["jué dìng", "to decide; decision"],
    "选择": ["xuǎn zé", "to choose; to select"],
    "经验": ["jīng yàn", "experience"],
    "情况": ["qíng kuàng", "situation; circumstances"],
    "重要": ["zhòng yào", "important"],
    "主要": ["zhǔ yào", "main; principal"],
    "结果": ["jié guǒ", "result; outcome"],
    "原因": ["yuán yīn", "reason; cause"],
    "办法": ["bàn fǎ", "method; way; solution"],
    "机会": ["jī huì", "opportunity; chance"],
    "注意": ["zhù yì", "to pay attention to; to notice"],
    "认真": ["rèn zhēn", "serious; earnest; conscientious"],
    "清楚": ["qīng chu", "clear; clearly; to understand clearly"],
    "容易": ["róng yì", "easy"],
    "困难": ["kùn nan", "difficult; difficulty"],
    "安全": ["ān quán", "safe; safety"],
    "成功": ["chéng gōng", "to succeed; success"],
    "失败": ["shī bài", "to fail; failure"],
    "发展": ["fā zhǎn", "to develop; development"],
    "社会": ["shè huì", "society"],
    "文化": ["wén huà", "culture"],
    "经济": ["jīng jì", "economy; economic"],
    "环境": ["huán jìng", "environment; surroundings"],
    "技术": ["jì shù", "technology; technique"],
    "科学": ["kē xué", "science"],
    "历史": ["lì shǐ", "history"],
    "世界": ["shì jiè", "world"],
    "国家": ["guó jiā", "country; nation"],
    "政府": ["zhèng fǔ", "government"],
    "市场": ["shì chǎng", "market"],
    "产品": ["chǎn pǐn", "product"],
    "价格": ["jià gé", "price"],
    "质量": ["zhì liàng", "quality"],
    "管理": ["guǎn lǐ", "to manage; management"],
    "负责": ["fù zé", "to be responsible for; to take charge of"],
    "提供": ["tí gōng", "to provide; to supply"],
    "使用": ["shǐ yòng", "to use"],
    "包括": ["bāo kuò", "to include"],
    "根据": ["gēn jù", "according to; based on"],
    "通过": ["tōng guò", "to pass; through; by means of"],
    "进行": ["jìn xíng", "to carry out; to conduct"],
    "特别": ["tè bié", "special; especially"],
    "当然": ["dāng rán", "of course; certainly"],
    "其实": ["qí shí", "actually; in fact"],
    "终于": ["zhōng yú", "finally; at last"],
    "突然": ["tū rán", "suddenly"],
    "马上": ["mǎ shàng", "at once; right away"],
    "以前": ["yǐ qián", "before; previously"],
    "以后": ["yǐ hòu", "after; later; in the future"],
    "附近": ["fù jìn", "nearby; in the vicinity"],
    "比较": ["bǐ jiào", "relatively; comparatively; quite"],
    "中文": ["zhōng wén", "Chinese language; written Chinese"],
    "中国": ["zhōng guó", "China"],
    "行": ["xíng", "to walk; to go; to do; capable; okay; all right"],
    "号": ["hào", "number; date; mark; sign; size"],
    "场": ["chǎng", "place for an activity; scene; measure word for events"],
    "正": ["zhèng", "correct; proper; main; exactly; just"],
    "跑": ["pǎo", "to run; to run away; to move quickly"],
    "读": ["dú", "to read; to study; to attend school"],
    "底": ["dǐ", "bottom; base; background; foundation"],
    "节": ["jié", "joint; section; part; festival; to save"],
    "胜": ["shèng", "victory; success; to win; to defeat"],
    "格": ["gé", "standard; pattern; style; character"],
    "尺": ["chǐ", "Chinese foot; ruler"],
    "占": ["zhàn", "to occupy; to take up; to account for"],
    "鸟": ["niǎo", "bird"],
    "合": ["hé", "to close; to join; to fit; together"],
    "板": ["bǎn", "board; plank; plate"],
    "吓": ["xià", "to frighten; to scare"],
    "台": ["tái", "platform; stage; desk; table; station; measure word for machines"],
    "派": ["pài", "to send; to assign; to appoint; group; faction"],
    "啥": ["shá", "what (colloquial)"],
    "看到": ["kàn dào", "to see; to catch sight of"],
    "见到": ["jiàn dào", "to see; to meet"],
    "干吗": ["gàn má", "what for; why; what are you doing? (colloquial)"],
    "体检": ["tǐ jiǎn", "medical check-up; physical examination"],
    "文献": ["wén xiàn", "literature; reference materials"],
    "做主": ["zuò zhǔ", "to make a decision; to decide on behalf of others"],
    "效仿": ["xiào fǎng", "to imitate; to emulate"],
    "一点儿": ["yī diǎn r", "a little; a bit"],
    "一块儿": ["yī kuài r", "together; at the same time"],
    "看得见": ["kàn de jiàn", "to be able to see; visible"],
    "玩意儿": ["wán yì r", "thing; object; gadget (colloquial)"],
    "大伙儿": ["dà huǒ r", "everyone; everybody (colloquial)"],
    "差点儿": ["chà diǎn r", "almost; nearly"],
    "好玩儿": ["hǎo wán r", "fun; interesting"],
    "小孩儿": ["xiǎo hái r", "child; kid"],
    "干活儿": ["gàn huó r", "to work; to do a job"],
    "没准儿": ["méi zhǔn r", "maybe; perhaps; not certain"],
    "老伴儿": ["lǎo bàn r", "spouse; partner"],
    "聊天儿": ["liáo tiān r", "to chat; to have a conversation"],
    "使劲儿": ["shǐ jìn r", "to use force; to try hard"],
    "墨水儿": ["mò shuǐ r", "ink"],
    "大腕儿": ["dà wàn r", "celebrity; big shot"],
    "快点儿": ["kuài diǎn r", "hurry up; a little faster"],
    "打盹儿": ["dǎ dǔn r", "to doze; to take a nap"],
    "贪玩儿": ["tān wán r", "to love playing; to be too playful"],
    "面条儿": ["miàn tiáo r", "noodles"],
    "无可厚非": ["wú kě hòu fēi", "understandable; not open to criticism"],
    "一个劲儿": ["yī gè jìn r", "continuously; nonstop"],
    "差一点儿": ["chà yī diǎn r", "almost; nearly"],
    "抑扬顿挫": ["yì yáng dùn cuò", "rhythm and intonation; cadence"],
    "如醉如痴": ["rú zuì rú chī", "completely absorbed; fascinated"],
    "得意扬扬": ["dé yì yáng yáng", "smug; pleased with oneself"],
    "贤惠": ["xián huì", "kind; considerate; capable"],
    "纯朴": ["chún pǔ", "simple; honest; unpretentious"],
    "火暴": ["huǒ bào", "fiery; hot-tempered; explosive"],
    "泰斗": ["tài dǒu", "eminent authority; leading expert"],
    "馅儿": ["xiàn r", "filling (in food)"],
    "老头儿": ["lǎo tóu r", "old man"],
    "水灵灵": ["shuǐ líng líng", "fresh-looking; bright and lively"],
    "下功夫": ["xià gōng fu", "to make an effort; to devote time and effort"],
    "兜儿": ["dōu r", "pocket; pouch"],
    "摊儿": ["tān r", "stall; stand; small shop"],
    "做证": ["zuò zhèng", "to testify; to give evidence"]
  };

  function exactPinyinKey(value) {
    return String(value || "").toLowerCase().normalize("NFC").replace(/\s+/g, "");
  }

  function broadPinyinKey(value) {
    return exactPinyinKey(value).normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]/g, "");
  }

  function getReadings(item) {
    return String(item && item.p || "").split(/\s*\/\s*/).map(function (value) {
      return value.trim();
    }).filter(Boolean);
  }

  function matchReading(readings, preferred) {
    const exact = readings.find(function (reading) {
      return exactPinyinKey(reading) === exactPinyinKey(preferred);
    });
    if (exact) return exact;
    return readings.find(function (reading) {
      return broadPinyinKey(reading) === broadPinyinKey(preferred);
    }) || "";
  }

  function parseMeaningGroups(item) {
    const readings = getReadings(item);
    return String(item && item.e || "").split(/\s+\|\s+/).map(function (raw) {
      const separator = raw.indexOf(":");
      if (separator <= 0) return { pinyin: "", text: raw.trim() };
      const prefix = raw.slice(0, separator).trim();
      const reading = readings.find(function (candidate) {
        return exactPinyinKey(candidate) === exactPinyinKey(prefix);
      }) || readings.find(function (candidate) {
        return broadPinyinKey(candidate) === broadPinyinKey(prefix);
      });
      return reading
        ? { pinyin: reading, text: raw.slice(separator + 1).trim() }
        : { pinyin: "", text: raw.trim() };
    });
  }

  function cleanSense(value) {
    let sense = String(value || "").trim()
      // CEDICT uses "CL:" for measure-word/classifier notes. These are
      // dictionary metadata, not English meanings; discard the note and
      // anything following it before removing Chinese characters.
      .replace(/\s*\bCL\s*:.*/i, "")
      .replace(/\[[^\]]*\]/g, "")
      .replace(/\s+/g, " ");
    if (!sense) return "";

    const leadingNote = sense.match(/^\(([^()]*)\)\s*(.*)$/);
    if (leadingNote) {
      const note = leadingNote[1].trim();
      const remainder = leadingNote[2].trim();
      const isDictionaryLabel = /^(?:bound form|literary|coll(?:oquial)?\.?|dialect|archaic|math\.?|sports?|pronoun|specifier|adverb|noun|verb|classifier|tw|taiwan|fig\.?|onom\.?|old|abbr\.?|physics|grammar|negative prefix|third-person|first-person|plural|singular|used before|used after)/i.test(note);
      if (remainder) sense = isDictionaryLabel ? remainder : note + " " + remainder;
      else if (isDictionaryLabel) return "";
      else sense = note;
    }

    sense = sense
      .replace(/\s*\((?:as in|literally|of sb|of sth|esp\.?|especially|usu\.?|usually|taiwan pr\.?|also pr\.?|followed by|used after|used before|often used|commonly used|used in|indicates|indicating).*?\)/gi, "")
      .replace(/\s*\([^)]*[\u3400-\u9fff][^)]*\)/g, "")
      .replace(/[\u3400-\u9fff]+/g, " ")
      .replace(/\s+/g, " ")
      .replace(/^[,;:.\s]+|[,;:.\s]+$/g, "")
      .trim();

    if (!sense || /\b(surname|variant of|abbr\.? for|also pr\.?|taiwan pr\.?|obsolete variant|old variant)\b/i.test(sense)) return "";
    if (/^(?:see|cf\.?|abbr\.? for|dialectal equivalent of)\b/i.test(sense)) return "";
    return sense;
  }

  function deriveProfile(item) {
    const readings = getReadings(item);
    const override = overrides[item.h];
    const preferred = override ? override[0] : (readings[0] || "");
    const selectedReading = matchReading(readings, preferred) || readings[0] || "";
    if (override) {
      return { pinyin: selectedReading || preferred, meaning: override[1] };
    }

    const groups = parseMeaningGroups(item);
    const preferredGroup = groups.find(function (group) {
      return group.pinyin && broadPinyinKey(group.pinyin) === broadPinyinKey(selectedReading);
    }) || groups.find(function (group) { return group.pinyin; }) || groups[0];
    const orderedGroups = preferredGroup
      ? [preferredGroup].concat(groups.filter(function (group) { return group !== preferredGroup; }))
      : groups;
    let selectedGroup = preferredGroup;
    let unique = [];

    for (const group of orderedGroups) {
      const senses = String(group && group.text || "")
        .split(/[;；]/)
        .map(cleanSense)
        .filter(Boolean);
      const groupSenses = [];
      senses.forEach(function (sense) {
        if (!groupSenses.some(function (existing) {
          return broadPinyinKey(existing) === broadPinyinKey(sense);
        })) groupSenses.push(sense);
      });
      if (groupSenses.length) {
        selectedGroup = group;
        unique = groupSenses;
        break;
      }
    }

    let meaning = unique.slice(0, 3).join("; ");
    if (!meaning) meaning = "See full dictionary entry";
    if (meaning.length > 115) {
      meaning = meaning.slice(0, 112).replace(/\s+\S*$/, "") + "…";
    }
    return { pinyin: (selectedGroup && selectedGroup.pinyin) || selectedReading, meaning: meaning };
  }

  function dictionaryMeaning(item) {
    return parseMeaningGroups(item).map(function (group) {
      const senses = String(group && group.text || "")
        .split(/[;；]/)
        .map(function (sense) {
          // Remove the classifier label only; preserve later English senses.
          return sense.replace(/\\s*\\bCL\\s*:.*/i, "").trim();
        })
        .filter(Boolean);
      const text = senses.join("; ");
      return text ? (group.pinyin ? group.pinyin + ": " : "") + text : "";
    }).filter(Boolean).join(" | ");
  }

  function prepare(vocabulary) {
    (Array.isArray(vocabulary) ? vocabulary : []).forEach(function (item) {
      if (!item || !item.h) return;
      const profile = deriveProfile(item);
      item.learnerPinyin = profile.pinyin || String(item.p || "").split(/\s*\/\s*/)[0] || "";
      item.learnerMeaning = profile.meaning || String(item.e || "See full dictionary entry");
    });
    return vocabulary;
  }

  function meaning(item) {
    return String(item && (item.learnerMeaning || item.e) || "");
  }

  function pinyin(item) {
    return String(item && (item.learnerPinyin || item.p) || "");
  }

  return {
    prepare: prepare,
    meaning: meaning,
    dictionaryMeaning: dictionaryMeaning,
    pinyin: pinyin
  };
})();
