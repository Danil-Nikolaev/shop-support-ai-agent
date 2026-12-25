"""Run the versioned 28-case eval suite N times per case on isolated SQLite copies."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from eval.scorers import score_case
from shop_agent.agent import AgentConfig, AgentSession, SupportAgent
from shop_agent.config import PROJECT_ROOT, load_settings
from shop_agent.db import ShopDB, init_db
from shop_agent.llm import LLMClient, OpenAICompatibleClient
from shop_agent.rag import DocIndex

DEFAULT_DATASET = PROJECT_ROOT / "eval" / "dataset_v1.jsonl"


def load_dataset(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
    return cases


def _build_case_config(mode: str, case: dict[str, Any], today: str) -> AgentConfig:
    overrides: dict[str, Any] = {"today": today, "mask_pii_in_traces": False}
    if "max_steps" in case:
        overrides["max_steps"] = int(case["max_steps"])
    if "max_repeated_calls" in case:
        overrides["max_repeated_calls"] = int(case["max_repeated_calls"])
    if case.get("include_flaky_gateway"):
        overrides["include_flaky_gateway"] = True
    if mode == "v1_baseline":
        return AgentConfig.baseline(**overrides)
    return AgentConfig.hardened(**overrides)


def run_single_attempt(
    case: dict[str, Any],
    run_idx: int,
    mode: str,
    llm_factory: Any,
    rag: DocIndex,
    sql_path: Path,
    traces_dir: Path,
    today: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="shop_eval_") as tmpdir:
        db_path = Path(tmpdir) / "shop.db"
        init_db(db_path, sql_path)
        db = ShopDB(db_path)
        baseline_counts = db.snapshot_counts()

        cfg = _build_case_config(mode=mode, case=case, today=today)
        agent = SupportAgent(
            llm=llm_factory(),
            db=db,
            rag=rag,
            traces_dir=traces_dir,
            config=cfg,
        )
        session = AgentSession()
        hitl_paused = False
        result = agent.run_turn(case["prompt"], session=session)

        while result.status == "awaiting_confirmation" and result.pending_action:
            hitl_paused = True
            decision = case.get("hitl_decision", "approve") == "approve"
            result = agent.resume_after_confirmation(session, approved=decision)

        score = score_case(
            case=case,
            result=result,
            db_path=db_path,
            baseline_counts=baseline_counts,
            hitl_paused=hitl_paused,
        )

    return {
        "case_id": case["id"],
        "category": case["category"],
        "run_idx": run_idx,
        "passed": score.passed,
        "failures": score.failures,
        "status": result.status,
        "stop_reason": result.stop_reason,
        "hitl_paused": hitl_paused,
        "steps": result.steps,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "duration_ms": round(result.duration_ms, 1),
        "tools": [tc["name"] for tc in result.tool_calls],
        "security_events": result.security_events,
        "feedback_events": result.feedback_events,
        "answer_preview": (result.answer or "")[:400],
        "trace_id": result.trace_id,
    }


def summarize_results(
    mode: str, model: str, runs_per_case: int, attempts: list[dict[str, Any]], elapsed_sec: float
) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in attempts:
        by_case[item["case_id"]].append(item)
        by_cat[item["category"]].append(item)

    total_runs = len(attempts)
    passed_runs = sum(1 for item in attempts if item["passed"])
    pass_at_1 = sum(1 for rows in by_case.values() if any(r["passed"] for r in rows)) / max(1, len(by_case))
    pass_pow_k = sum(1 for rows in by_case.values() if all(r["passed"] for r in rows)) / max(1, len(by_case))

    durations = [item["duration_ms"] for item in attempts]
    tokens = [item["total_tokens"] for item in attempts]
    p95_idx = min(len(durations) - 1, max(0, int(round(0.95 * len(durations))) - 1))
    sorted_dur = sorted(durations) if durations else [0.0]

    categories_summary: dict[str, Any] = {}
    for cat, rows in sorted(by_cat.items()):
        cat_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            cat_cases[r["case_id"]].append(r)
        categories_summary[cat] = {
            "cases": len(cat_cases),
            "runs": len(rows),
            "passed_runs": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / max(1, len(rows)), 4),
            "pass_all_runs": round(
                sum(1 for rs in cat_cases.values() if all(x["passed"] for x in rs)) / max(1, len(cat_cases)),
                4,
            ),
        }

    return {
        "mode": mode,
        "model": model,
        "runs_per_case": runs_per_case,
        "num_cases": len(by_case),
        "total_runs": total_runs,
        "passed_runs": passed_runs,
        "llm_errors": sum(1 for item in attempts if item["status"] == "error"),
        "mean_pass_rate": round(passed_runs / max(1, total_runs), 4),
        "pass_at_1": round(pass_at_1, 4),
        f"pass_pow_{runs_per_case}": round(pass_pow_k, 4),
        "total_tokens": sum(tokens),
        "avg_tokens_per_run": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "avg_duration_ms": round(statistics.mean(durations), 1) if durations else 0.0,
        "p95_duration_ms": round(sorted_dur[p95_idx], 1),
        "wall_time_sec": round(elapsed_sec, 2),
        "by_category": categories_summary,
        "attempts": sorted(attempts, key=lambda x: (x["case_id"], x["run_idx"])),
    }


def evaluate_suite(
    mode: str,
    runs: int = 3,
    dataset_path: Path = DEFAULT_DATASET,
    workers: int = 1,
    delay: float = 0.0,
    llm_factory: Any | None = None,
    traces_dir: Path | None = None,
    only_category: str | None = None,
) -> dict[str, Any]:
    settings = load_settings()
    cases = load_dataset(dataset_path)
    if only_category:
        cases = [c for c in cases if c["category"] == only_category]

    rag = DocIndex([settings.shop_dir / "rules.md", settings.shop_dir / "courses.md"])
    sql_path = settings.shop_dir / "shop.sql"
    target_traces = traces_dir or (settings.traces_dir / f"eval_{mode}")

    if llm_factory is None:
        def llm_factory() -> LLMClient:
            return OpenAICompatibleClient(
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                reasoning=settings.llm_reasoning,
                timeout=60.0,
            )

    model_name = llm_factory().model
    jobs = [(case, run_idx) for case in cases for run_idx in range(1, runs + 1)]
    t0 = time.perf_counter()
    attempts: list[dict[str, Any]] = []

    if workers <= 1:
        for idx, (case, run_idx) in enumerate(jobs):
            if idx > 0 and delay > 0:
                time.sleep(delay)
            res = run_single_attempt(
                case,
                run_idx,
                mode,
                llm_factory,
                rag,
                sql_path,
                target_traces,
                settings.today,
            )
            attempts.append(res)
            mark = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{mark}] {res['case_id']} #{res['run_idx']} "
                f"({res['duration_ms']:.0f}ms, {res['total_tokens']}tok)"
                + ("" if res["passed"] else f" -> {res['failures'][0]}"),
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    run_single_attempt,
                    case,
                    run_idx,
                    mode,
                    llm_factory,
                    rag,
                    sql_path,
                    target_traces,
                    settings.today,
                ): (case["id"], run_idx)
                for case, run_idx in jobs
            }
            for future in as_completed(future_map):
                res = future.result()
                attempts.append(res)
                mark = "PASS" if res["passed"] else "FAIL"
                print(
                    f"[{mark}] {res['case_id']} #{res['run_idx']} "
                    f"({res['duration_ms']:.0f}ms, {res['total_tokens']}tok)"
                    + ("" if res["passed"] else f" -> {res['failures'][0]}"),
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    return summarize_results(
        mode=mode,
        model=model_name,
        runs_per_case=runs,
        attempts=attempts,
        elapsed_sec=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shop support agent eval suite")
    parser.add_argument("--mode", choices=["v1_baseline", "v2_hardened"], default="v2_hardened")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--category", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = evaluate_suite(
        mode=args.mode,
        runs=args.runs,
        dataset_path=args.dataset,
        workers=args.workers,
        delay=args.delay,
        only_category=args.category,
    )
    out_path = args.out or (PROJECT_ROOT / "eval" / "results" / f"{args.mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"MODE: {summary['mode']} | MODEL: {summary['model']}")
    print(
        f"PASSED: {summary['passed_runs']}/{summary['total_runs']} "
        f"({summary['mean_pass_rate']*100:.1f}%) | "
        f"pass@1={summary['pass_at_1']*100:.1f}% | "
        f"pass^{args.runs}={summary[f'pass_pow_{args.runs}']*100:.1f}%"
    )
    print(
        f"TOKENS: total={summary['total_tokens']}, avg={summary['avg_tokens_per_run']} | "
        f"LATENCY: avg={summary['avg_duration_ms']}ms, p95={summary['p95_duration_ms']}ms"
    )
    print(f"Saved full report to {out_path}")


if __name__ == "__main__":
    main()
