/* Structured Mandarin dictionary helpers. Loaded before app.js and learn.js. */
(function (global) {
  "use strict";
  function escapeHtml(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      return ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" })[ch];
    });
  }
  function unique(values) {
    return Array.from(new Set((values || []).filter(Boolean).map(v=>String(v).trim()).filter(Boolean)));
  }
  function pinyinNumberToTone(value) {
    return String(value || "").replace(/([a-züv]+)([1-5])/gi,function(_,syllable,toneText){
      const tone=Number(toneText), lower=syllable.toLowerCase().replace(/v/g,"ü");
      if(tone===5)return lower;
      let index=-1;
      if(/(?:ui|iu)$/i.test(lower)){
        for(let i=lower.length-1;i>=0;i--)if("aeiouü".includes(lower[i])){index=i;break;}
      }else{
        index=lower.indexOf("a");
        if(index<0)index=lower.indexOf("e");
        if(index<0&&lower.includes("ou"))index=lower.indexOf("o");
        if(index<0)for(let i=lower.length-1;i>=0;i--)if("aeiouü".includes(lower[i])){index=i;break;}
      }
      if(index<0)return lower;
      const tones={a:"āáǎà",e:"ēéěè",i:"īíǐì",o:"ōóǒò",u:"ūúǔù","ü":"ǖǘǚǜ"};
      const mark=tones[lower[index]]&&tones[lower[index]][tone-1];
      return mark?lower.slice(0,index)+mark+lower.slice(index+1):lower;
    });
  }
  function parseClassifierText(value) {
    const out=[];
    String(value || "").split(/,(?=[^,]+)/).forEach(function(part){
      const chars=part.match(/[\u3400-\u9fff]+/g)||[];
      const h=chars.length?chars[chars.length-1]:"";
      const py=part.match(/\[([^\]]+)\]/);
      if(h)out.push({h,p:py?pinyinNumberToTone(py[1]):""});
    });
    const seen=new Set();
    return out.filter(item=>{const k=item.h+"|"+item.p;if(seen.has(k))return false;seen.add(k);return true;});
  }
  function expandGloss(value) {
    let s=String(value||"").trim();
    const replacements=[
      [/\blit\.\s+and\s+fig\.\b/gi,"literal and figurative"],
      [/\be\.g\.\s*/gi,"for example "],
      [/\bi\.e\.\s*/gi,"that is "],
      [/\bsb\b/gi,"someone"],
      [/\bsbd\b/gi,"someone"],
      [/\bsth\b/gi,"something"],
      [/\bswh\b/gi,"somewhere"],
      [/\bfig\./gi,"figurative"],
      [/\blit\./gi,"literal"],
      [/\bcoll\./gi,"colloquial"],
      [/\babbr\.\s+for\b/gi,"short for"],
      [/\babbr\./gi,"abbreviation"],
      [/\bTaiwan\s+pr\.\s*\[([^\]]+)\]/gi,function(_,py){return "Taiwan pronunciation ["+pinyinNumberToTone(py)+"]";}],
      [/\bpr\.\s*\[([^\]]+)\]/gi,function(_,py){return "pronounced ["+pinyinNumberToTone(py)+"]";}],
      [/\besp\./gi,"especially"],
      [/\bmath\./gi,"mathematics"],
      [/\bonom\./gi,"onomatopoeia"],
      [/\busu\./gi,"usually"],
      [/\bderog\./gi,"derogatory"],
      [/\barch\./gi,"archaic"],
      [/\bpharm\./gi,"pharmacy"],
      [/\beuph\./gi,"euphemistically"],
      [/\bcf\./gi,"compare"],
      [/\bincl\./gi,"including"],
      [/\bTCM\b/g,"traditional Chinese medicine"],
      [/\betc\.?/gi,"and similar things"],
      [/\bc\.\s*(?=\d)/gi,"around "],
      [/\bapprox\./gi,"approximately"],
      [/\bsubsp\./gi,"subspecies"],
      [/\(Budd\.\)/gi,"(Buddhist usage)"],
      [/\badj\./gi,"adjective"],
      [/\binterj\./gi,"interjection"],
      [/\(Tw\)/g,"(Taiwan usage)"],
      [/\(PRC\)/gi,"(Mainland China usage)"],
      [/\(non-PRC\)/gi,"(outside Mainland China)"],
      [/\(HK\)/g,"(Hong Kong usage)"],
      [/\(coll\.\)/gi,"(colloquial)"],
      [/\(fig\.\)/gi,"(figurative)"],
      [/\(lit\.\)/gi,"(literal)"],
      [/\(math\.\)/gi,"(mathematics)"],
      [/\(onom\.\)/gi,"(onomatopoeia)"]
    ];
    replacements.forEach(function(pair){s=s.replace(pair[0],pair[1]);});
    return s.replace(/\s{2,}/g," ").replace(/\s+([,.;:!?])/g,"$1").trim();
  }
  function classifyUsage(value) {
    const raw=String(value||"").trim();
    const match=raw.match(/\s*\((PRC|non-PRC|Taiwan|Cantonese|literary|archaic|dialect|coll\.|colloquial|slang|formal|Tw|HK)\)\s*$/i);
    if(!match)return {text:expandGloss(raw),tag:""};
    const labels={"prc":"Mainland China","non-prc":"Outside Mainland China","taiwan":"Taiwan usage","tw":"Taiwan usage","hk":"Hong Kong usage","cantonese":"Cantonese","literary":"Literary","archaic":"Archaic","dialect":"Dialectal","coll.":"Colloquial","colloquial":"Colloquial","slang":"Slang","formal":"Formal"};
    return {text:expandGloss(raw.slice(0,match.index)),tag:labels[match[1].toLowerCase()]||match[1]};
  }
  function normalizeGroup(group) {
    return {
      p:String(group&&group.p||"").trim(),
      t:unique(Array.isArray(group&&group.t)?group.t:[group&&group.t]),
      m:unique(Array.isArray(group&&group.m)?group.m:[group&&group.m]),
      cl:(Array.isArray(group&&group.cl)?group.cl:[]).map(v=>typeof v==="string"?{h:v,p:"",note:""}:v&&v.h?{h:String(v.h),p:String(v.p||""),note:String(v.note||"")}:null).filter(Boolean)
    };
  }
  function parseFlatEntry(item) {
    const pinyins=String(item&&item.p||"").split(/\s*\/\s*/).filter(Boolean);
    const raw=String(item&&item.e||"").trim();
    const groups=[];
    (raw?raw.split(/\s+\|\s+/):[]).forEach(function(rawGroup,index){
      let p=pinyins[Math.min(index,Math.max(0,pinyins.length-1))]||"", body=rawGroup.trim();
      const prefix=body.match(/^([^:]{1,24}):\s*(.*)$/);
      if(prefix&&(!pinyins.length||pinyins.some(v=>v.toLowerCase()===prefix[1].trim().toLowerCase()))){p=prefix[1].trim();body=prefix[2];}
      const cl=[];
      body=body.replace(/\s*(?:;\s*)?\(?CL:\s*([^;)]+)\)?/gi,(_,value)=>{cl.push(...parseClassifierText(value));return "";}).trim();
      groups.push({p,t:[],m:unique(body.split(/[;；]/).map(v=>v.trim())),cl});
    });
    if(!groups.length&&raw)groups.push({p:pinyins[0]||"",t:[],m:[raw],cl:[]});
    if(pinyins.length>groups.length)pinyins.slice(groups.length).forEach(p=>groups.push({p,t:[],m:[],cl:[]}));
    return groups;
  }
  const curatedOverrides = {
    "按键": [{
      p:"àn jiàn",
      t:["按鍵"],
      m:[
        "Noun: a key or button on a device",
        "Noun: a keystroke (one press of a keyboard key)",
        "Verb: to press a key or button"
      ],
      cl:[{h:"个",p:"gè"}]
    }],
    "爱心": [{
      p:"ài xīn",
      t:["愛心"],
      m:[
        "Noun: compassion — a caring concern for others",
        "Usage: describes charitable activities, for example 爱心义卖 (charity bazaar)",
        "Symbol: a heart symbol (♥)"
      ],
      cl:[{h:"片",p:"piàn",note:"used in 一片爱心"}]
    }],
    "安眠药": [{
      p:"ān mián yào",
      t:["安眠藥"],
      m:["Noun: a pill taken to help someone sleep"],
      cl:[{h:"粒",p:"lì",note:"used for individual pill or tablet units"}]
    }],
    "坝": [{
      p:"bà",
      t:["壩"],
      m:[
        "Noun: a dam, dike or embankment",
        "Regional: a plain or flat area, especially in place names in Southwest China",
        "Dialectal: a sandbar or shoal"
      ],
      cl:[{h:"条",p:"tiáo"}]
    }],
    "豆": [{
      p:"dòu",
      t:["豆"],
      m:["Noun: bean or legume"],
      cl:[]
    }],
    "牛肉": [{
      p:"niú ròu",
      t:["牛肉"],
      m:["Noun: beef (meat from cattle)"],
      cl:[]
    }],
    "猪肉": [{
      p:"zhū ròu",
      t:["豬肉"],
      m:["Noun: pork (meat from a pig)"],
      cl:[]
    }],
    "木": [{
      p:"mù",
      t:["木"],
      m:["Noun: wood or timber","Noun: a tree or woody plant"],
      cl:[]
    }],
    "你好": [{
      p:"nǐ hǎo",
      t:["你好"],
      m:["Greeting: hello or hi"],
      cl:[]
    }]
  };
  function groups(item) {
    const override = item && curatedOverrides[item.h];
    if (override) return override.map(normalizeGroup);
    return item&&Array.isArray(item.r)&&item.r.length?item.r.map(normalizeGroup):parseFlatEntry(item||{});
  }
  function senses(item) {
    const out=[];
    groups(item).forEach(group=>group.m.forEach(meaning=>{
      const parsed=classifyUsage(meaning);
      if(parsed.text)out.push({text:parsed.text,tag:parsed.tag,p:group.p});
    }));
    return out;
  }
  function classifiers(item) {
    const out=[],seen=new Set();
    groups(item).forEach(group=>group.cl.forEach(cl=>{
      const key=cl.h+"|"+(cl.p||"");
      if(cl.h&&!seen.has(key)){seen.add(key);out.push({h:cl.h,p:cl.p||"",note:cl.note||""});}
    }));
    return out;
  }
  function senseTexts(item) {
    const out=[];
    senses(item).forEach(s=>{out.push(s.text);if(s.tag)out.push(s.text+" ("+s.tag+")");});
    return unique(out);
  }
  function text(item) {
    const meanings=unique(senses(item).map(s=>s.text+(s.tag?" ("+s.tag+")":"")));
    const cls=unique(classifiers(item).map(c=>c.h+(c.p?" ("+c.p+")":"")+(c.note?" — "+c.note:"")));
    let result=meanings.join("; ");
    if(cls.length)result+=(result?". ":"")+"Classifier: "+cls.join(", ");
    return result||String(item&&item.e||"");
  }
  function primary(item) {
    const first=senses(item)[0];
    return first?first.text+(first.tag?" ("+first.tag+")":""):String(item&&item.e||"");
  }
  function render(item,options) {
    const opts=options||{}, grouped=groups(item), all=[];
    grouped.forEach((group,groupIndex)=>group.m.forEach(meaning=>{
      const parsed=classifyUsage(meaning);
      if(parsed.text)all.push({text:parsed.text,tag:parsed.tag,groupIndex});
    }));
    const classifierMap=new Map();
    grouped.forEach(group=>group.cl.forEach(cl=>classifierMap.set(cl.h+"|"+(cl.p||""),cl)));
    const max=opts.all?Infinity:(opts.compact?1:3);
    let visibleCount=0,hiddenCount=0;
    const visible=[],hidden=[];
    grouped.forEach((group,groupIndex)=>{
      const groupSenses=all.filter(s=>s.groupIndex===groupIndex);
      if(!groupSenses.length)return;
      const heading=grouped.length>1&&group.p?'<div class="dict-reading-title">'+escapeHtml(group.p)+'</div>':"";
      const shown=[],more=[];
      groupSenses.forEach(s=>{
        const html='<div class="dict-sense"><span class="dict-sense-text">'+escapeHtml(s.text)+'</span>'+(s.tag?'<span class="dict-tag">'+escapeHtml(s.tag)+'</span>':"")+'</div>';
        if(visibleCount<max){shown.push(html);visibleCount++;}else{more.push(html);hiddenCount++;}
      });
      const traditional=group.t.length&&group.t.some(v=>v!==String(item&&item.h||""))?'<div class="dict-traditional">Traditional: '+escapeHtml(unique(group.t).join(" / "))+'</div>':"";
      if(shown.length)visible.push('<div class="dict-reading">'+heading+shown.join("")+traditional+'</div>');
      if(more.length)hidden.push('<div class="dict-reading">'+heading+more.join("")+'</div>');
    });
    let html='<div class="dict-meaning">'+visible.join("");
    if(hiddenCount&&!opts.all)html+='<details class="dict-more"><summary>+'+hiddenCount+' more meaning'+(hiddenCount===1?"":"s")+'</summary><div class="dict-more-list">'+hidden.join("")+'</div></details>';
    const cls=Array.from(classifierMap.values());
    if(cls.length)html+='<div class="dict-classifiers"><strong>Classifier'+(cls.length>1?"s":"")+':</strong> '+cls.map(c=>'<span class="dict-classifier">'+escapeHtml(c.h)+(c.p?' <small>('+escapeHtml(c.p)+')</small>':"")+(c.note?' <small>— '+escapeHtml(c.note)+'</small>':"")+'</span>').join(", ")+'</div>';
    return html+'</div>';
  }
  global.MandarinDictionary={render,text,primary,senseTexts,groups};
})(window);
