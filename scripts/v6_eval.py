"""Runs v6 on the exact prompts, sampling settings and seeds of the published v5 test, so the saved v5 answers
can be compared with it directly. Also answers one tourism request with both adapters (a look, not part of the score:
tourism is now in the v6 training data).

    python scripts/v6_eval.py <folder with the published eval_prompts.json, eval_specs_all.json and raw_outputs.jsonl>
"""
import json
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
OLD = Path(sys.argv[1])
OUT = ROOT / "evaluation_v6"
OUT.mkdir(exist_ok=True)
MODEL = str(ROOT / "models" / "allam-7b-instruct")
ADAPTER = {v: str(ROOT / "models" / f"allam-7b-esnad-lora-{v}" / "final_adapter") for v in ("v5", "v6")}

specs = json.loads((OLD / "eval_specs_all.json").read_text(encoding="utf-8"))
prompts = {p["id"]: p["prompt"] for p in json.loads((OLD / "eval_prompts.json").read_text(encoding="utf-8"))}
old = [json.loads(l) for l in (OLD / "raw_outputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

tourism = {"id": "t1", "projectIdea": "منصة موجهة للسياح تعرض لهم أهم المناطق السياحية", "userPrompt": "وزع علينا خطة العمل الكاملة للمشروع",
           "teamMembers": [{"name": "خالد", "about": "خبرة بـ Node.js وMongoDB، أفضل الباك إند"},
                           {"name": "يوسف", "about": "أجيد React وTailwind، أفضل الواجهات"},
                           {"name": "مهند", "about": "أفضل كتابة الاختبارات وضمان الجودة"}]}
(OUT / "tourism_spec.json").write_text(json.dumps([tourism], ensure_ascii=False), encoding="utf-8")
subprocess.run(["node", "-e", """
const fs=require("fs");const {buildPrompt}=require("C:/Users/<name>/GP2-Cl/services/aiEngine");
const s=JSON.parse(fs.readFileSync(process.argv[1]));
fs.writeFileSync(process.argv[2],JSON.stringify(s.map(x=>({id:x.id,prompt:buildPrompt(x)}))));
""", str(OUT / "tourism_spec.json"), str(OUT / "tourism_prompt.json")], check=True)
tourism_prompt = json.loads((OUT / "tourism_prompt.json").read_text(encoding="utf-8"))[0]["prompt"]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER["v6"], adapter_name="v6")
model.load_adapter(ADAPTER["v5"], adapter_name="v5")
model.eval()
print("model loaded", flush=True)


def generate(prompt, seed, max_new_tokens):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.4, top_p=0.9,
                             repetition_penalty=1.2, pad_token_id=tokenizer.eos_token_id)
    new = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip(), int(len(new))


path = OUT / "raw_outputs.jsonl"
done = set()
if path.exists():
    done = {(r["id"], r["sample"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r["variant"] == "v6"}
else:
    path.write_text("".join(json.dumps({**r, "variant": "v5"}, ensure_ascii=False) + "\n" for r in old if r["variant"] == "ft"), encoding="utf-8")

model.set_adapter("v6")
with path.open("a", encoding="utf-8") as f:
    jobs = [r for r in old if r["variant"] == "ft" and (r["id"], r["sample"]) not in done]
    for number, r in enumerate(jobs, 1):
        text, n = generate(prompts[r["id"]], r["seed"], 550)
        f.write(json.dumps({**r, "variant": "v6", "text": text, "new_tokens": n, "hit_cap": n >= 550, "seconds": 0}, ensure_ascii=False) + "\n")
        f.flush()
        print(f"[{number}/{len(jobs)}] {r['id']} s{r['sample']}: {n} tokens", flush=True)

look = []
for version in ("v5", "v6"):
    model.set_adapter(version)
    for sample in range(3):
        text, n = generate(tourism_prompt, 7919 * (sample + 1), 900)
        look.append({"variant": version, "sample": sample, "tokens": n, "text": text})
(OUT / "tourism_answers.json").write_text(json.dumps(look, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE", flush=True)
