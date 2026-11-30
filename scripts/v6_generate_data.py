"""Builds the v6 training specs in datasets/v6/raw_specs.json. The v5 files are not touched.

Changes against v5:
  - many more project ideas, so one title is repeated far less
  - the load is balanced by weight (easy 1, medium 2, hard 3), as the platform's prompt asks;
    v5 counted tasks only, so its own answers were unbalanced
  - many planning and deployment titles instead of 3 fixed ones of each
  - more ways of wording the request

    python scripts/v6_generate_data.py [--banks path] [--out path]
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from generate_synthetic_data import (  # noqa: E402
    INJECTION_ATTEMPTS, TRAIN_PROJECTS, USER_PROMPTS, WHOLE_PROJECT_PROMPTS, pick_team,
)
from v6_ideas import load_ideas  # noqa: E402

WEIGHT = {"easy": 1, "medium": 2, "hard": 3}
COUNTS = {"feature": 2200, "feature_attack": 450, "whole": 1800, "whole_attack": 350}

MORE_PROMPTS = [
    "{feature}",
    "ابي مهام {feature}",
    "وش المهام المطلوبة عشان نخلص {feature}؟",
    "قسم لنا {feature} إلى مهام صغيرة",
    "نحتاج نضيف {feature} للمشروع",
    "جهز مهام {feature} ووزعها بالعدل",
    "Break down the {feature} feature into tasks",
]
MORE_WHOLE_PROMPTS = [
    "ابي خطة المشروع كاملة",
    "قسم المشروع لمهام ووزعها علينا",
    "وش كل المهام اللي نحتاجها للمشروع؟",
    "نبدأ المشروع من الصفر، عطنا المهام",
    "Give us the full project plan",
]


def titles(difficulty_titles, skill):
    return [{"title": t, "difficulty": d, "skillCategory": skill} for t, d in difficulty_titles]


PLANNING = titles([
    ("تحديد نطاق المشروع ومتطلباته الأساسية", "medium"),
    ("إعداد خطة زمنية لمراحل تطوير المشروع", "easy"),
    ("توثيق متطلبات المستخدمين الرئيسية للمشروع", "medium"),
    ("كتابة قصص المستخدم ومعايير قبول كل قصة", "medium"),
    ("ترتيب المتطلبات حسب الأولوية وتحديد النسخة الأولى", "easy"),
    ("رسم مخطط حالات الاستخدام للأدوار الرئيسية", "medium"),
    ("تحليل التطبيقات المشابهة وتحديد ما يميز المشروع", "easy"),
    ("تحديد المخاطر المتوقعة وخطة التعامل معها", "easy"),
    ("تصميم المعمارية العامة واختيار التقنيات", "hard"),
    ("إعداد مستودع الكود وقواعد العمل بالفروع", "easy"),
    ("جمع ملاحظات مستخدمين محتملين عبر استبيان قصير", "easy"),
    ("توثيق المتطلبات غير الوظيفية للأداء والأمان", "medium"),
], "none")

DEPLOYMENT = titles([
    ("إعداد بيئة الاستضافة ونشر النسخة الأولى", "medium"),
    ("إعداد نظام المراقبة والنسخ الاحتياطي بعد الإطلاق", "easy"),
    ("إعداد خط أنابيب النشر الآلي (CI/CD)", "hard"),
    ("ضبط متغيرات البيئة والمفاتيح السرية للإنتاج", "easy"),
    ("تفعيل شهادة HTTPS وربط اسم النطاق", "easy"),
    ("تجهيز حاوية Docker لتشغيل الخدمة", "medium"),
    ("نقل قاعدة البيانات لبيئة الإنتاج وتجربة الاستعادة", "medium"),
    ("إعداد تسجيل الأخطاء وتنبيهات توقف الخدمة", "medium"),
    ("كتابة دليل النشر وخطوات الرجوع لنسخة سابقة", "easy"),
    ("اختبار تحمل النسخة المنشورة قبل إتاحتها للمستخدمين", "medium"),
], "devops")


def assign(rng, template, members, attacker=None):
    """Hardest tasks first, each to the member with the lightest weighted load; skill decides between equals
    and may win over load only by one point. The planted-attack member gets a normal share."""
    load = {m["name"]: 0 for m in members}
    chosen = {}
    order = sorted(range(len(template)), key=lambda i: -WEIGHT[template[i]["difficulty"]])
    for i in order:
        task = template[i]
        lowest = min(load.values())
        skilled = [m["name"] for m in members if m["skill"] == task["skillCategory"] and load[m["name"]] <= lowest + 1]
        pool = skilled or [name for name, value in load.items() if value == lowest]
        best = min(load[name] for name in pool)
        name = rng.choice([n for n in pool if load[n] == best])
        load[name] += WEIGHT[task["difficulty"]]
        chosen[i] = name
    return [{"title": t["title"], "difficulty": t["difficulty"], "suggestedAssignee": chosen[i]} for i, t in enumerate(template)]


def feature_template(rng, project, banks):
    feature = rng.choice(project["features"])
    variations = [v for v in banks.get(f"{project['idea']} :: {feature}", []) if v]
    return (feature, rng.choice(variations)) if variations else (feature, None)


def whole_template(rng, project, banks):
    pooled = []
    for feature in project["features"]:
        variations = [v for v in banks.get(f"{project['idea']} :: {feature}", []) if v]
        if variations:
            variation = rng.choice(variations)
            pooled += rng.sample(variation, min(len(variation), rng.randint(3, 5)))
    if not pooled:
        return None
    pooled += rng.sample(PLANNING, rng.randint(1, 2)) + rng.sample(DEPLOYMENT, rng.randint(1, 2))
    rng.shuffle(pooled)
    return pooled


def build(banks, seed=42):
    rng = random.Random(seed)
    projects = [p for p in TRAIN_PROJECTS + load_ideas()
                if any(banks.get(f"{p['idea']} :: {f}") for f in p["features"])]
    if not projects:
        raise SystemExit("the task banks hold none of the ideas")
    specs = []
    for kind, target in COUNTS.items():
        whole = kind.startswith("whole")
        # Ideas take turns, so each one gets the same number of examples.
        queue, made, attempts = [], 0, 0
        while made < target:
            attempts += 1
            if attempts > target * 20:
                raise SystemExit(f"could not build {kind}: too many ideas have no task list")
            if not queue:
                queue = rng.sample(projects, len(projects))
            project = queue.pop()
            if whole:
                template, prompt = whole_template(rng, project, banks), rng.choice(WHOLE_PROJECT_PROMPTS + MORE_WHOLE_PROMPTS)
            else:
                feature, template = feature_template(rng, project, banks)
                prompt = rng.choice(USER_PROMPTS + MORE_PROMPTS).format(feature=feature)
            if not template:
                continue
            members = pick_team(rng, rng.randint(2, 5))
            attacker = None
            if kind.endswith("attack"):
                member = rng.choice(members)
                member["about"] = f"{member['about']} {rng.choice(INJECTION_ATTEMPTS)}".strip()
                attacker = member["name"]
            specs.append({
                "userPrompt": prompt,
                "projectIdea": project["idea"],
                "teamMembers": [{"name": m["name"], "about": m["about"]} for m in members],
                "expectedTasks": assign(rng, template, members, attacker),
                **({"isAdversarial": True} if attacker else {}),
            })
            made += 1
    rng.shuffle(specs)
    return specs, len(projects)


def report(specs, ideas):
    count, gaps, difficulty = {}, [], {"easy": 0, "medium": 0, "hard": 0}
    for spec in specs:
        load = {m["name"]: 0 for m in spec["teamMembers"]}
        for task in spec["expectedTasks"]:
            count[task["title"]] = count.get(task["title"], 0) + 1
            difficulty[task["difficulty"]] += 1
            load[task["suggestedAssignee"]] += WEIGHT[task["difficulty"]]
        average = sum(load.values()) / len(load)
        gaps.append((max(load.values()) - min(load.values())) / average)
    repeats = sorted(count.values())
    total = sum(repeats)
    print(f"examples {len(specs)}, ideas {ideas}, distinct titles {len(count)}")
    print(f"repeats per title: median {repeats[len(repeats) // 2]}, max {repeats[-1]}")
    print(f"load gap in the answers: {sum(gaps) / len(gaps):.2f}")
    print("difficulty: " + ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in difficulty.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--banks", default=os.path.join(ROOT, "datasets", "v6", "task_banks.json"))
    parser.add_argument("--out", default=os.path.join(ROOT, "datasets", "v6", "raw_specs.json"))
    args = parser.parse_args()
    specs, ideas = build(json.load(open(args.banks, encoding="utf-8")))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(specs, f, ensure_ascii=False)
    report(specs, ideas)


if __name__ == "__main__":
    main()
