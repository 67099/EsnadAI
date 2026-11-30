"""Writes the task content for the v6 ideas with a local Ollama model: 2 task lists per (idea, feature).

The lists already written for the v5 ideas are copied over, so only the new pairs are generated.
The file is saved after every list, so a stopped run continues where it left off.

    python scripts/v6_generate_task_banks.py [--model qwen2.5:7b-instruct] [--limit N]
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from generate_synthetic_data import PROJECTS, TRAIN_PROJECTS  # noqa: E402
from v6_ideas import load_ideas  # noqa: E402

OLD_PATH = os.path.join(ROOT, "datasets", "rich_task_banks.json")
OUT_PATH = os.path.join(ROOT, "datasets", "v6", "task_banks.json")
SKILLS = ["frontend", "backend", "mobile", "ai", "devops", "qa", "design", "database", "none"]
VARIATIONS = 2
MIN_TASKS = 5
# The only Latin words a title may hold; anything else is a slip of the writing model into another language.
TECH = set("""api apis rest qr ui ux gps otp pdf csv json jwt sql nosql html css js sms ai ocr nlp ml iot cdn url http https ssl tls
crud sdk app web email push webhook websocket firebase mongodb mysql postgresql redis docker ci cd node react flutter android ios
google maps map oauth login dashboard backup cache index token hash excel pos vat crm hr kyc rfid nfc ar vr mfa totp captcha
unit test testing e2e responsive dark mode""".split())
COMMANDS = {"صمم", "طور", "أضف", "أضافت", "اضف", "أنشئ", "انشئ", "نفذ", "اختبر", "ابن", "حدد", "قم", "ضمان", "تأكد"}
ALLOWED = re.compile(r"[^؀-ۿݐ-ݿa-zA-Z0-9\s.,!?()\-_/:;'\"%#@&+=]")

PROMPT = """You are a senior software project manager writing the backlog of ONE feature of a student software project.

Project: {idea}
Feature: {feature}

Write 7 to 10 specific tasks needed to deliver this feature only: design, backend, database, frontend or mobile, and testing, as far as the feature needs them. Each title is in Arabic, under 12 words, and mentions a real detail of this feature (a data field, a screen state, a validation rule, an API, an edge case). No generic titles. Every title starts with a verbal noun such as تصميم or بناء or ربط or إضافة or اختبار, never with a command. Write correct Arabic; the only English allowed is a technical term such as API or QR.

Use a realistic mix of difficulty: some easy, mostly medium, and one or two hard.
Categorize each task by the skill it needs: {skills}.
{extra}
Output ONLY a JSON array, nothing else:
[{{"title": string, "difficulty": "easy"|"medium"|"hard", "skillCategory": string}}]
"""


def ask(model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.7, "num_predict": 1200}})
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body.encode("utf-8"), headers={"Content-Type": "application/json"})
    # Ollama now and then answers 500 or drops the connection; a short wait and another try is enough.
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))["response"]
        except OSError as error:
            if attempt == 5:
                raise
            print(f"retry after: {error}", flush=True)
            time.sleep(15)


def parse(text, seen):
    """Keeps clean tasks only. A title with a third script (Cyrillic, Chinese) or one already used is dropped."""
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    tasks = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title", "")).split())
        if not title or ALLOWED.search(title) or not re.search(r"[؀-ۿ]", title):
            continue
        if any(word.lower() not in TECH for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", title)):
            continue
        if title.split()[0] in COMMANDS or title in seen or not 3 <= len(title.split()) <= 16:
            continue
        seen.add(title)
        skill = item.get("skillCategory")
        difficulty = item.get("difficulty")
        tasks.append({
            "title": title,
            "difficulty": difficulty if difficulty in ("easy", "medium", "hard") else "medium",
            "skillCategory": skill if skill in SKILLS else "none",
        })
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--limit", type=int, default=0, help="stop after N generated lists, for a trial run")
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args()

    if os.path.exists(args.out):
        banks = json.load(open(args.out, encoding="utf-8"))
    else:
        old = json.load(open(OLD_PATH, encoding="utf-8"))
        keys = {f"{p['idea']} :: {f}" for p in TRAIN_PROJECTS for f in p["features"]}
        banks = {k: v for k, v in old.items() if k in keys}

    held_out = {p["idea"] for p in PROJECTS} - {p["idea"] for p in TRAIN_PROJECTS}
    ideas = load_ideas()
    assert not held_out & {p["idea"] for p in ideas}, "a held-out idea is in the new ideas"
    pairs = [(p["idea"], f) for p in ideas for f in p["features"]]
    seen = {t["title"] for v in banks.values() for variation in v for t in variation}
    made, failed, started = 0, [], time.time()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for number, (idea, feature) in enumerate(pairs, 1):
        key = f"{idea} :: {feature}"
        banks.setdefault(key, [])
        while len(banks[key]) < VARIATIONS:
            if args.limit and made >= args.limit:
                break
            extra = "Write a DIFFERENT breakdown from the obvious one: other details and edge cases." if banks[key] else ""
            tasks = []
            for _ in range(3):
                found = parse(ask(args.model, PROMPT.format(idea=idea, feature=feature, skills=", ".join(SKILLS), extra=extra)), seen)
                tasks += found
                if len(tasks) >= MIN_TASKS:
                    break
            if len(tasks) < MIN_TASKS:
                failed.append(key)
                break
            banks[key].append(tasks)
            made += 1
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(banks, f, ensure_ascii=False, indent=1)
            print(f"pair {number}/{len(pairs)}: {len(tasks)} tasks, {(time.time() - started) / made:.1f} s per list", flush=True)
        if args.limit and made >= args.limit:
            break

    print(f"done: {made} lists made, {len(failed)} failed", failed[:10])


if __name__ == "__main__":
    main()
