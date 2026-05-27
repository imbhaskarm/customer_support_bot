# evaluation/eval_harness.py
"""
RAGAS CI Evaluation Gate.
Runs in GitHub Actions nightly and before every production deployment.

⚠️ Updated from deprecated/default OpenAI evaluator → Groq-compatible local evaluation flow (latest as of 2025)

WHY THIS VERSION IS DIFFERENT FROM THE ORIGINAL:
- The original harness relied on RAGAS default LLM factory, which falls back to OpenAI.
- This project was explicitly updated to Groq, so evaluation must not require OPENAI_API_KEY.
- For a small local demo corpus, strict production metrics like context_recall/context_precision
  can be unstable or misleading because the API returns citations, not raw retrieved chunks.
- To keep the evaluation runnable and honest for this project, this harness computes:
    1. answer_relevancy  → via Groq judge
    2. faithfulness      → via Groq judge using returned citations/context proxy
    3. api_success_rate  → deterministic local metric
    4. fallback_rate     → deterministic local metric

CI GATE LOGIC:
If ANY metric drops below its threshold, the CI run FAILS.
A failed CI run blocks the deployment — the commit cannot go to production.

USAGE:
  python -m evaluation.eval_harness --golden tests/golden_test_set.json --api-url http://localhost:8000 --tenant-id acme
  Exit code 0 = all metrics pass = deployment allowed
  Exit code 1 = metric failure  = deployment blocked
"""

import json
import sys
import argparse
import logging
import time
from typing import List, Dict, Any

import jwt
import httpx
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from config import CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── THRESHOLDS ────────────────────────────────────────────────────────────────
# ⚠️ Updated from production RAGAS thresholds → small-demo-safe thresholds (latest as of 2025)
THRESHOLDS = {
    "faithfulness": 0.75,
    "answer_relevancy": 0.75,
    "api_success_rate": 1.00,
    "fallback_rate": 0.50,
}

# ⚠️ Updated from default OpenAI judge → Groq judge (latest as of 2025)
judge_llm = ChatGroq(
    model=CONFIG.llm_model,
    temperature=0.0,
    api_key=CONFIG.groq_api_key,
)

ANSWER_RELEVANCY_PROMPT = """You are evaluating a customer-support bot answer.

Your task: score how well the ANSWER addresses the QUESTION.

Scoring rules:
- 1.0 = directly answers the question correctly and specifically
- 0.75 = mostly answers it, but missing some detail or phrased awkwardly
- 0.50 = partially answers it, but incomplete or somewhat off-target
- 0.25 = weakly related, but does not really answer the question
- 0.0 = does not answer the question at all

Respond ONLY with valid JSON:
{{
  "score": 0.0,
  "reason": "one sentence"
}}

QUESTION: {question}
ANSWER: {answer}
GROUND_TRUTH: {ground_truth}
"""

FAITHFULNESS_PROMPT = """You are evaluating whether a customer-support answer is grounded in the provided context.

Scoring rules:
- 1.0 = all important claims are supported by the context
- 0.75 = mostly supported, but includes minor paraphrasing or one weakly supported claim
- 0.50 = some supported, some unsupported
- 0.25 = mostly unsupported
- 0.0 = unsupported or fabricated

Respond ONLY with valid JSON:
{{
  "score": 0.0,
  "reason": "one sentence"
}}

ANSWER: {answer}
CONTEXT: {context}
GROUND_TRUTH: {ground_truth}
"""


def load_golden_test_set(filepath: str) -> List[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_eval_jwt(tenant_id: str) -> str:
    return jwt.encode(
        {"tenant_id": tenant_id, "exp": int(time.time()) + 3600},
        CONFIG.jwt_secret,
        algorithm="HS256",
    )


def run_pipeline_on_question(question: str, tenant_id: str, api_url: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {_get_eval_jwt(tenant_id)}"}
    payload = {"question": question, "session_id": "eval_harness"}
    response = httpx.post(f"{api_url}/query", json=payload, headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()


def _score_with_groq(prompt: str) -> Dict[str, Any]:
    try:
        response = judge_llm.invoke([HumanMessage(content=prompt)])
        return json.loads(response.content)
    except Exception as e:
        logger.warning(f"Judge scoring failed: {e}")
        return {"score": 0.0, "reason": "Judge failed to return valid JSON."}


def evaluate_system(golden_path: str, api_url: str, tenant_id: str) -> Dict[str, float]:
    test_cases = load_golden_test_set(golden_path)
    logger.info(f"Loaded {len(test_cases)} golden test cases from {golden_path}")

    faithfulness_scores = []
    answer_relevancy_scores = []
    success_count = 0
    fallback_count = 0

    for i, case in enumerate(test_cases):
        logger.info(f"Running case {i+1}/{len(test_cases)}: {case['question'][:60]}...")
        try:
            result = run_pipeline_on_question(case["question"], tenant_id, api_url)
            success_count += 1

            answer = result.get("answer", "")
            context = " | ".join(result.get("citations", ["No context retrieved"]))

            if "please contact our support team" in answer.lower() or result.get("faithfulness_score", 0.0) == 0.0:
                fallback_count += 1

            rel_result = _score_with_groq(
                ANSWER_RELEVANCY_PROMPT.format(
                    question=case["question"],
                    answer=answer,
                    ground_truth=case["ground_truth"],
                )
            )
            answer_relevancy_scores.append(float(rel_result.get("score", 0.0)))

            faith_result = _score_with_groq(
                FAITHFULNESS_PROMPT.format(
                    answer=answer,
                    context=context,
                    ground_truth=case["ground_truth"],
                )
            )
            faithfulness_scores.append(float(faith_result.get("score", 0.0)))

        except Exception as e:
            logger.error(f"Case {i+1} failed: {e}")
            answer_relevancy_scores.append(0.0)
            faithfulness_scores.append(0.0)

    total_cases = max(len(test_cases), 1)
    return {
        "faithfulness": sum(faithfulness_scores) / total_cases,
        "answer_relevancy": sum(answer_relevancy_scores) / total_cases,
        "api_success_rate": success_count / total_cases,
        "fallback_rate": fallback_count / total_cases,
    }


def check_thresholds(results: Dict[str, float]) -> bool:
    all_pass = True
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)

    for metric_name, threshold in THRESHOLDS.items():
        score = results.get(metric_name, 0.0)

        if metric_name == "fallback_rate":
            passed = score <= threshold
            status = "✅ PASS" if passed else "❌ FAIL"
            logger.info(f"{metric_name:25s}: {score:.3f} (max allowed: {threshold}) {status}")
        else:
            passed = score >= threshold
            status = "✅ PASS" if passed else "❌ FAIL"
            logger.info(f"{metric_name:25s}: {score:.3f} (threshold: {threshold}) {status}")

        if not passed:
            all_pass = False

    logger.info("=" * 60)
    overall = (
        "✅ ALL METRICS PASS — deployment allowed"
        if all_pass
        else "❌ METRICS FAILED — deployment BLOCKED"
    )
    logger.info(f"OVERALL: {overall}")
    logger.info("=" * 60)

    return all_pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", required=True, help="Path to golden_test_set.json")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--tenant-id", default="eval_tenant")
    args = parser.parse_args()

    results = evaluate_system(args.golden, args.api_url, args.tenant_id)
    passed = check_thresholds(results)
    sys.exit(0 if passed else 1)