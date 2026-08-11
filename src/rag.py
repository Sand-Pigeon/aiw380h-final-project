import json
import os
from pathlib import Path
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

import preprocessing
import llm as llm_module

PROJECT_ROOT = Path("/home/azir/Documents/School/AI380H/Final Project")
BENCHMARK_CSV = PROJECT_ROOT / "data/benchmark/counselingbench.csv"
SAMPLE_CSV = PROJECT_ROOT / "data/benchmark/sample_500.csv"
REPORTS_DIR = Path(os.environ.get("COUNSEL_RAG_REPORTS_DIR", str(PROJECT_ROOT / "reports")))

SAMPLE_SIZE = 500
SEED = 1


def get_sample():
    if SAMPLE_CSV.exists():
        return pd.read_csv(SAMPLE_CSV)

    df = pd.read_csv(BENCHMARK_CSV)
    frac = SAMPLE_SIZE / len(df)
    parts = [g.sample(frac=frac, random_state=SEED) for _, g in df.groupby("Competency")]
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    print(f"built sample: {len(sample)} questions -> {SAMPLE_CSV}")
    return sample


def run(split, embed, llm, run_name, n_results=5):
    collection = preprocessing.run(split, embed)
    sample = get_sample()

    baseline_correct = 0
    rag_correct = 0
    total = 0
    stats = defaultdict(lambda: {"baseline_correct": 0, "rag_correct": 0, "total": 0})

    progress = tqdm(sample.iterrows(), total=len(sample))
    for _, row in progress:
        correct = row["Correct Answer (Letter)"]
        competency = row["Competency"]

        baseline_pred = llm_module.ask(row, llm)

        query = f"{row['Presenting Problem']} {row['Question']}"
        results = collection.query(query_texts=[query], n_results=n_results)
        context = "\n\n".join(results["documents"][0])
        rag_pred = llm_module.ask(row, llm, context=context)

        total += 1
        stats[competency]["total"] += 1
        if baseline_pred == correct:
            baseline_correct += 1
            stats[competency]["baseline_correct"] += 1
        if rag_pred == correct:
            rag_correct += 1
            stats[competency]["rag_correct"] += 1

        progress.set_postfix(
            baseline=f"{baseline_correct / total:.2%}",
            rag=f"{rag_correct / total:.2%}",
        )

    by_competency = {}
    for c, s in stats.items():
        by_competency[c] = {"baseline": s["baseline_correct"] / s["total"], "rag": s["rag_correct"] / s["total"]}

    payload = {
        "overall": {
            "baseline": baseline_correct / total,
            "rag": rag_correct / total,
        },
        "by_competency": by_competency,
        "n_questions": total,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"{run_name}.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"saved results to {out_path}")
    print(json.dumps(payload, indent=2))
    return payload
