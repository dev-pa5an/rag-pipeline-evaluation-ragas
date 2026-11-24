import sys
import json
import asyncio
from pathlib import Path
import numpy as np
import pandas as pd

from clients import llm_large as llm, embeddings
from ragas.metrics.collections import (
    FactualCorrectness,
    ContextPrecision, # user_input, reference, retrieved_contexts
    ContextRecall,    # user_input, reference, retrieved_contexts
    AnswerRelevancy,  # user_input, response
    Faithfulness,     # user_input, response, retrieved_contexts
)

EVALSET_PATH = Path(__file__).resolve().parent / "evalset"
if str(EVALSET_PATH) not in sys.path:
    sys.path.insert(0, str(EVALSET_PATH))

import argparse

# Ensure embeddings supports async methods even if initialized with a sync client
if hasattr(embeddings, "aembed_text") and not getattr(embeddings, "is_async", False):
    embeddings.aembed_text = lambda text, **kwargs: asyncio.to_thread(embeddings.embed_text, text, **kwargs)
    embeddings.aembed_texts = lambda texts, **kwargs: asyncio.to_thread(embeddings.embed_texts, texts, **kwargs)
    
evaltest_files = []

PROJECT_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, required=True)
args = parser.parse_args()
i = args.index

evalset_names = ["evaltest_singlehop_specific.csv", "evaltest_multihop_specific.csv", "evaltest_multihop_abstract.csv", "evalset_outofscope.csv"]

if i < 0 or i >= len(evalset_names):
    raise ValueError(f"Invalid dataset index: {i}")

DATASET_PATH = EVALSET_PATH / "tests" / evalset_names[i]
evalset_name = Path(evalset_names[i]).stem

OUTPUT_CSV_PATH = PROJECT_ROOT / "metrics" / f"{evalset_name}_results.csv"


async def safe_score(scorer_func, *args, metric_name="metric"):
    """Safely executes an ascore function, logging errors and returning NaN on failure."""
    try:
        result = await scorer_func(*args)
        val = getattr(result, "value", result)
        return float(val) if val is not None else np.nan
    except Exception as e:
        err_msg = str(e).strip()
        cause = getattr(e, "__cause__", None)
        if not err_msg:
            err_msg = f"{type(e).__name__}" + (f" (cause: {cause})" if cause else "")
        elif cause:
            err_msg += f" (cause: {cause})"
        print(f"    [Warning] {metric_name} failed: {err_msg}")
        return np.nan


async def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {DATASET_PATH}")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    print(f"Loaded {len(eval_data)} samples from {DATASET_PATH.name}")

    factual_correctness_scorer = FactualCorrectness(llm=llm, mode='f1', atomicity='high', coverage='high')
    context_precision_scorer = ContextPrecision(llm=llm)
    context_recall_scorer = ContextRecall(llm=llm)
    answer_relevancy_scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)
    faithfulness_scorer = Faithfulness(llm=llm)

    results = []

    for idx, data in enumerate(eval_data, start=1):
        user_input = data.get("user_input", "")
        reference = data.get("reference", "")
        retrieved_contexts = data.get("retrieved_contexts", [])
        response = data.get("response", "")

        print(f"\n[{idx}/{len(eval_data)}] Evaluating: {user_input[:80]}...")

        # 1. Factual Correctness
        if response and reference:
            fc_score = await safe_score(
                factual_correctness_scorer.ascore,
                response, 
                reference,
                metric_name="FactualCorrectness"
            )
        else:
            fc_score = np.nan

        # 2. Context Precision
        if user_input and reference and retrieved_contexts:
            cp_score = await safe_score(
                context_precision_scorer.ascore,
                user_input,
                reference,
                retrieved_contexts,
                metric_name="ContextPrecision",
            )
        else:
            cp_score = np.nan

        # 2. Context Recall
        if user_input and reference and retrieved_contexts:
            cr_score = await safe_score(
                context_recall_scorer.ascore,
                user_input,
                retrieved_contexts,
                reference,
                metric_name="ContextRecall",
            )
        else:
            cr_score = np.nan

        # 3. Answer Relevancy
        if user_input and response:
            ar_score = await safe_score(
                answer_relevancy_scorer.ascore,
                user_input,
                response,
                metric_name="AnswerRelevancy",
            )
        else:
            ar_score = np.nan

        # 4. Faithfulness
        if user_input and response and retrieved_contexts:
            f_score = await safe_score(
                faithfulness_scorer.ascore,
                user_input,
                response,
                retrieved_contexts,
                metric_name="Faithfulness",
            )
        else:
            f_score = np.nan

        row = {
            "user_input": user_input,
            "response": response,
            "reference": reference,
            "factual_correctness": fc_score,
            "context_precision": cp_score,
            "context_recall": cr_score,
            "answer_relevancy": ar_score,
            "faithfulness": f_score,
        }
        results.append(row)

        print(
            f"FC: {fc_score:.3f} | CP: {cp_score:.3f} | CR: {cr_score:.3f} | "
            f"AR: {ar_score:.3f} | Faithfulness: {f_score:.3f}"
        )

        # Save intermediate results incrementally so progress is preserved
        pd.DataFrame(results).to_csv(OUTPUT_CSV_PATH, index=False)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {OUTPUT_CSV_PATH}\n")
    print("Average scores:")
    print(results_df[["factual_correctness","context_precision", "context_recall", "answer_relevancy", "faithfulness"]].mean())


if __name__ == "__main__":
    asyncio.run(main())
