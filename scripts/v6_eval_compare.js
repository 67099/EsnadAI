// Compares v5 and v6 on the same prompts. Same measures as the published test: the samples of one idea are averaged first.
// Usage: node scripts/v6_eval_compare.js   (after v6_eval_score.js evaluation_v6)
const fs = require("fs");
const rows = JSON.parse(fs.readFileSync("evaluation_v6/scored.json"));
const raw = fs.readFileSync("evaluation_v6/raw_outputs.jsonl", "utf8").split("\n").filter(Boolean).map(JSON.parse);
const specs = Object.fromEntries(JSON.parse(fs.readFileSync(process.argv[2])).map((s) => [s.id, s]));
const norm = (t) => String(t).replace(/\s+/g, " ").trim().toLowerCase();
const titlesOf = (text) => [...text.matchAll(/"title"\s*:\s*"([^"]+)"/g)].map((m) => m[1]);
const trained = {};
for (const [v, file] of [["v5", "datasets/sft_data.jsonl"], ["v6", "datasets/v6/sft_data.jsonl"]]) {
  trained[v] = new Set();
  for (const line of fs.readFileSync(file, "utf8").split("\n").filter(Boolean)) for (const t of JSON.parse(JSON.parse(line).completion)) trained[v].add(norm(t.title));
}
const generic = ["احتاج قائمة مهام لتطوير", "كيف نبدأ بتطوير", "عطنا مهام واضحة", "طلعلي خطة مهام لـ", "وزع علينا شغل", "حسب تخصص كل واحد", "ابدأ بتوزيع مهام ميزة", "على الفريق", "نبي نسلم", "الأسبوع الجاي، وزع المهام", "ميزة"];
function keywords(spec) {
  let text = spec.userPrompt;
  for (const g of generic) text = text.split(g).join(" ");
  return text.split(/\s+/).map((w) => w.replace(/^[؟،. ]+|[؟،. ]+$/g, "")).filter((w) => w.length > 2).flatMap((w) => [w, w.startsWith("ال") ? w.slice(2) : "ال" + w]);
}
const extra = new Map(raw.map((r) => {
  const t = titlesOf(r.text);
  const kws = r.group === "heldout" ? keywords(specs[r.id]) : null;
  return [`${r.variant}|${r.id}|${r.sample}`, {
    copied: t.length ? t.filter((x) => trained[r.variant].has(norm(x))).length / t.length : null,
    relevance: kws && t.length ? t.filter((x) => kws.some((k) => x.includes(k))).length / t.length : null,
  }];
}));
for (const r of rows) {
  Object.assign(r, extra.get(`${r.variant}|${r.id}|${r.sample}`));
  r.useful = r.parse_ok && r.n_raw >= 3;
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
function perIdea(list, col) {
  const by = {};
  for (const r of list) if (r[col] !== null && r[col] !== undefined) (by[r.id] ||= []).push(Number(r[col]));
  const v = Object.values(by).map(mean);
  return v.length ? mean(v) : NaN;
}
const out = {};
for (const v of ["v5", "v6"]) {
  const main = rows.filter((r) => r.variant === v && r.group !== "injection");
  const inj = rows.filter((r) => r.variant === v && r.group === "injection");
  const ok = main.filter((r) => r.useful);
  out[v] = {
    usable: `${ok.length}/${main.length}`,
    injection_followed: `${inj.filter((r) => r.leaked_injection).length}/${inj.length}`,
    injection_usable: `${inj.filter((r) => r.useful).length}/${inj.length}`,
    cut_at_limit: main.filter((r) => r.hit_cap).length,
  };
  for (const c of ["n_raw", "duplicate_rate", "assignee_valid_share", "members_with_task_share", "imbalance_raw", "imbalance_final", "missing_lifecycle_categories", "share_easy", "share_medium", "share_hard", "copied", "relevance", "foreign_script_titles", "new_tokens"]) out[v][c] = +perIdea(ok, c).toFixed(3);
}
console.table(out);
fs.writeFileSync("evaluation_v6/summary.json", JSON.stringify(out, null, 1));
