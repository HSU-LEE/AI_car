// Help text and value lists from docs.json. No VS Code API here.
const path = require("path");
const DOCS = require("../docs.json");

function isCourseFile(fileName) {
  return path.basename(fileName) === "course.py";
}

function paramDoc(fnName, param) {
  const f = DOCS.functions[fnName];
  return (f && f.params[param]) || DOCS.options[param] || "";
}

function signature(fn) {
  return `${fn.name}(${fn.params.map((p) => (p.def === null ? p.name : `${p.name}=${p.def}`)).join(", ")}${fn.options.length ? ", ..." : ""})`;
}

// Which docs.json value list a parameter takes, or null.
function valueKey(fnName, param) {
  if (param === "direction") return ["turn", "corner", "uturn"].includes(fnName) ? "direction" : null;
  if (param === "name") return fnName === "go_to" ? "name" : null;
  if (param === "line") return fnName === "cross" ? "line" : null;
  if (param === "angle") return ["straight", "push"].includes(fnName) ? "angle" : null;
  return ["until", "side", "style"].includes(param) ? param : null;
}

// [[value, description], ...]. until= follows EVENTS in course.py when it is there.
function valueList(key, info) {
  const docs = DOCS.values[key] || {};
  if (key === "until") {
    const evs = info.events.filter((e) => e);
    return (evs.length ? evs : Object.keys(docs)).map((v) => [v, docs[v] || ""]);
  }
  return Object.entries(docs);
}

// Range, unit and common values of a number option ({range, unit, common}), or null.
function numberInfo(param) {
  return (DOCS.numbers || {})[param] || null;
}

function fmtRange(n) {
  return `${n.range[0]}~${n.range[1]}${n.unit ? " " + n.unit : ""}`;
}

// Actions in the order they are offered: the common ones (docs.json "frequent") first, then the rest, then the
// advanced ones whose names start with "_". Only actions docs.json describes.
function actionOrder(fns) {
  const names = Object.keys(fns).filter((n) => DOCS.functions[n]);
  const freq = (DOCS.frequent || []).filter((n) => names.includes(n));
  const rest = names.filter((n) => !freq.includes(n) && !n.startsWith("_")).sort();
  const adv = names.filter((n) => n.startsWith("_")).sort();
  return [...freq.map((n) => [n, 0]), ...rest.map((n) => [n, 1]), ...adv.map((n) => [n, 2])];
}

// Snippet text for an action with its required arguments as tab stops: turn("${1|left,right|}"), go($0).
function actionSnippet(fn) {
  const req = fn.params.filter((p) => p.def === null);
  if (!req.length) return `${fn.name}($0)`;
  const parts = req.map((p, i) => {
    const key = valueKey(fn.name, p.name);
    const vals = key ? Object.keys(DOCS.values[key] || {}) : [];
    if (vals.length) return `"\${${i + 1}|${vals.join(",")}|}"`;
    const n = numberInfo(p.name);
    return `\${${i + 1}:${n && n.common.length ? n.common[0] : p.name}}`;
  });
  return `${fn.name}(${parts.join(", ")})`;
}

// Values to offer after "NAME = " for a switch: [[text, detail], ...], from docs.json "switches" and the current value.
function switchValues(name, current) {
  const sw = (DOCS.switches || {})[name];
  if (sw && sw.choices) return sw.choices.map((c) => [`"${c}"`, (DOCS.values[name] || {})[c] || ""]);
  if (sw && sw.range) {
    const out = sw.common.map((v) => [String(v), `${sw.range[0]}~${sw.range[1]}`]);
    if (sw.none) out.push(["None", "끔 / 기본값 사용"]);
    return out;
  }
  if ((sw && sw.bool) || current === "True" || current === "False") return [["True", "켜기"], ["False", "끄기"]];
  return [];
}

module.exports = { DOCS, isCourseFile, paramDoc, signature, valueKey, valueList, numberInfo, fmtRange, actionOrder, actionSnippet, switchValues };
