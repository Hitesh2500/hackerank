"""Command line and Python API for the campaign allocation agent."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Iterable

from diagnostics import diagnose
from enrichment import MediaTool, creative_approval, enrich_case
from evidence import EvidenceStore, JSON_FIELDS, OUTPUT_FIELDS, Row, read_requests, source_ids
from models import LocalModel, SemanticRouter, VISION_MODEL
from planning import analyze_case, plan_budget

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT.parent / "dataset"


def unique_references(references: Iterable[Row]) -> list[Row]:
    # Preserve complementary claims made from the same record.
    unique: dict[str, list[str]] = {}
    for row in references:
        source, detail = row["source_id"], row["detail"].strip()
        details = unique.setdefault(source, [])
        if detail and detail not in details:
            details.append(detail)
    return [{"source_id": source, "detail": " ".join(details)} for source, details in unique.items()]


def output_row(row: Row) -> Row:
    result = dict(row)
    for field in JSON_FIELDS:
        result[field] = json.dumps(row[field], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return result


def validate_plan(request: Row, evidence: Row, output: Row) -> list[str]:
    if tuple(output) != OUTPUT_FIELDS or output["case_id"] != request["case_id"]:
        raise ValueError("Output does not match published fields or case ID")
    for field in JSON_FIELDS:
        value = output[field]
        if not isinstance(value, list) or any(not isinstance(entry, dict) for entry in value):
            raise ValueError(f"{field} must be an array of objects")
    if not output["rationale"].strip():
        raise ValueError("A rationale is required")
    amount = Decimal(str(output["unallocated_budget_usd"]))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Unallocated budget must be finite and nonnegative")
    eligible = {s["scope_id"]: s for s in evidence["scopes"] if s["eligible"] == 1}
    clients = {row["ad_id"] for row in evidence["ads"] if row["ad_source"] == "campaign"}
    observations = {(d["ad_id"], d["scope_id"]) for d in evidence["deliveries"]}
    metrics = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in output["decision_metrics_json"]}
    scopes: Counter = Counter()
    pairs = set()
    for row in output["allocations_json"]:
        key = row["ad_variant_id"], row["scope"]["scope_id"]
        spend = Decimal(str(row["allocation_usd"]))
        if (not spend.is_finite() or spend <= 0 or key in pairs or key not in observations
                or key[0] not in clients or key[1] not in eligible):
            raise ValueError(f"Invalid funded placement {key}")
        metric = metrics[key]
        historical = metric["secondary"]
        secondary_ok = historical["meets_limit"] is True or (
            metric.get("portfolio_secondary", {}).get("meets_limit") is True
            and "signed_projection" in metric
        )
        if not secondary_ok or metric.get("creative_clearance", {}).get("eligible", True) is not True:
            raise ValueError(f"Funded placement {key} did not clear required limits")
        if "placement_cap_usd" in metric and "signed_projection" not in metric:
            if spend > Decimal(str(metric["placement_cap_usd"])):
                raise ValueError(f"Spend exceeds placement cap for {key}")
        pairs.add(key)
        amount += spend
        scopes[key[1]] += spend
    for key, spend in scopes.items():
        cap = eligible[key]["max_spend_usd"]
        if cap is not None and spend > Decimal(str(cap)):
            raise ValueError(f"Scope spend exceeds cap for {key}")
    if amount != Decimal(request["budget_usd"]):
        raise ValueError(f"Rollout allocations and unallocated budget reconcile to {amount}")
    output_row(output)
    return ["exact schema and JSON", "case identity", "eligible observed campaign placements",
            "scope and placement caps", "secondary and creative clearance", "budget reconciliation"]


class CampaignAgent:
    """Run the tools and combine their validated results into a case recommendation."""

    def __init__(self, dataset: Path, vision: LocalModel | None = None):
        self.store = EvidenceStore(dataset)
        self.vision = vision
        self.media = MediaTool(self.store.dataset, describer=vision.describe if vision else None)

    def recommend(self, request: Row, route: Row | None = None) -> tuple[Row, Row]:
        route = route or {"status": "disabled", "route": "rollout"}
        tools: list[Row] = []

        def record(tool: str, arguments: Row, result: Row) -> None:
            tools.append({"tool": tool, "arguments": arguments, "result": result})

        arguments = {"case_id": request["case_id"], "as_of": request["as_of"]}
        brief = self.store.get_client_brief(request["campaign_id"])
        record("get_client_brief", {"campaign_id": request["campaign_id"]},
               {"path": brief.path, "source_ids": [request["campaign_id"]], "excerpt": brief.text})
        evidence = self.store.get_campaign_performance(request)
        record("get_campaign_performance", arguments, {
            "counts": {name: len(rows) for name, rows in evidence.items()},
            "source_ids": source_ids(evidence),
            "pending_reports": sorted(row["report_id"] for row in evidence["outcomes"] + evidence["secondary"]
                                      if row["settles_on"] is not None),
        })
        evidence["brief"] = brief.text
        record("reason_about_request", {"question": request["question"]}, route)
        candidates = analyze_case(
            request, evidence["scopes"], evidence["deliveries"], evidence["outcomes"],
            evidence["secondary"], evidence["limits"], evidence["ads"],
        )
        record("compare_performance", arguments, {
            "source_ids": sorted({row["delivery_id"] for c in candidates for row in c.deliveries}),
            "placements": [c.decision_metrics(request) for c in candidates],
        })
        vision_calls_before = self.vision.calls if self.vision else 0
        clearance = creative_approval(request, evidence, candidates, self.media)
        plan = plan_budget(request, candidates, creative_approval=clearance)
        record("plan_budget", {"budget_usd": request["budget_usd"]}, {
            "allocations": plan["allocations"], "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "creative_clearances": [
                {"ad_variant_id": ad, "scope_id": scope, **decision}
                for (ad, scope), decision in (clearance or {}).items()
            ],
        })
        extra = enrich_case(request, evidence, candidates, plan, self.media, focus=route["route"])
        record("inspect_creatives_and_comparisons", arguments, {
            "source_ids": sorted({r["source_id"] for r in extra["evidence_refs"]}),
            "creative_recommendations": extra["creative_recommendations"],
            "comparisons": extra["comparisons"],
            "vision_calls": self.vision.calls - vision_calls_before if self.vision else 0,
            "media_observations": extra.get("media_observations", []),
        })
        routes = [route["route"]]
        alternate = route.get("alternate")
        if alternate and route.get("margin", 1) < 0.075:
            routes.append(alternate)
        question = request["question"].lower()
        # Explicit calculations remain available even if a semantic label is ambiguous.
        for query, action in (
            (r"percentage.point|same cohort|stress.test|additional (?:rejection|return|failure|cancellation)|exactly at", "threshold"),
            (r"pending|unfinished|report.*arriv|report.*lands|reconciliation", "reporting"),
            (r"per \$100|order starts|raw (?:click|install)|installs.*lead|leading on", "funnel"),
            (r"combined historical|together.*rate|another dollar|which.*still.*room|could still expand", "portfolio"),
        ):
            if re.search(query, question) and action not in routes:
                routes.append(action)
        diagnostics = [diagnose(action, request, evidence, candidates, plan) for action in routes]
        record("analyze_question_details", {"routes": routes}, {
            "notes": [note for item in diagnostics for note in item["notes"]],
            "source_ids": sorted({r["source_id"] for item in diagnostics for r in item["evidence_refs"]}),
        })
        rationale_notes = extra.get("rationale_notes", [])
        if isinstance(rationale_notes, str):
            rationale_notes = [rationale_notes]
        brief_ref = {
            "source_id": request["campaign_id"],
            "detail": f"Campaign brief ({brief.path}). This request applies the {request['success_event']} definition and uses remaining budget of ${float(request['budget_usd']):g}.",
        }
        notes = [plan["rationale"], *rationale_notes,
                 *(note for item in diagnostics for note in item["notes"])]
        output = {
            "case_id": request["case_id"],
            "allocations_json": plan["allocations"],
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "decision_metrics_json": plan["decision_metrics"],
            "creative_recommendations_json": extra["creative_recommendations"],
            "comparisons_json": extra["comparisons"],
            "evidence_refs_json": unique_references([
                brief_ref, *plan["evidence_refs"], *extra["evidence_refs"],
                *(r for item in diagnostics for r in item["evidence_refs"]),
            ]),
            "rationale": " ".join(" ".join(note.split()) for note in notes if note),
        }
        checks = validate_plan(request, evidence, output)
        trace = {
            **arguments, "campaign_id": request["campaign_id"], "request": request,
            "tool_calls": tools, "reasoning_summary": output["rationale"], "recommendation": output,
            "validation": {"status": "passed", "checks": checks},
            "usage": {"language": route.get("usage", {}), "vision_calls": (
                self.vision.calls - vision_calls_before if self.vision else 0
            )},
        }
        return output, trace


def atomic_write(path: Path, write: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                dir=path.parent, prefix=f".{path.name}.") as stream:
            temporary = Path(stream.name)
            write(stream)
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def file_hash(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def run(
    dataset: Path,
    requests_file: Path,
    output_path: Path,
    traces_path: Path,
    usage_path: Path,
    router: SemanticRouter | None = None,
    vision: LocalModel | None = None,
) -> dict[str, Any]:
    """Generate CSV, scored tool traces and usage from a single run."""
    requests = read_requests(requests_file)
    if output_path.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Write predictions outside the release dataset")
    if len({p.resolve() for p in (output_path, traces_path, usage_path)}) != 3:
        raise ValueError("Output, traces and usage paths must be distinct")
    agent = CampaignAgent(dataset, vision=vision)
    routes = router.routes([row["question"] for row in requests]) if router else [None] * len(requests)
    outputs, traces = [], []
    for i, (request, route) in enumerate(zip(requests, routes, strict=True), start=1):
        try:
            output, trace = agent.recommend(request, route)
        except Exception as error:
            raise RuntimeError(f"Could not produce a valid plan for {request['case_id']} (row {i})") from error
        outputs.append(output_row(output))
        traces.append(trace)
        if i % 25 == 0 or i == len(requests):
            LOG.info("Validated %d/%d requests", i, len(requests))

    def write_csv(stream: Any) -> None:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)

    def write_traces(stream: Any) -> None:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

    atomic_write(output_path, write_csv)
    atomic_write(traces_path, write_traces)
    models = [model.report() for model in (router, vision) if model is not None]
    totals = {k: sum(model[k] for model in models) for k in ("input_tokens", "output_tokens", "cost_usd", "calls", "failures")}
    lines = [
        "# Full-run model usage", "", f"Requests processed **{len(requests)}**.",
        f"Predictions SHA-256 `{file_hash(output_path)}`.", f"Scored traces SHA-256 `{file_hash(traces_path)}`.", "",
        "| Provider | Model | Calls | Input tokens | Output tokens | Failed calls | Estimated API cost |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in models:
        lines.append(f"| {item['provider']} | {item['model']} | {item['calls']} | {item['input_tokens']} | "
                     f"{item['output_tokens']} | {item['failures']} | ${item['cost_usd']:.2f} |")
    tokens = totals["input_tokens"] + totals["output_tokens"]
    lines += [
        "", f"Total calls **{totals['calls']}**. Total tokens **{tokens:,}**. Average tokens per request "
        f"**{tokens / len(requests):.2f}**. Estimated API cost **${totals['cost_usd']:.2f}** and "
        f"**${totals['cost_usd'] / len(requests):.4f}** per request.", "",
        "The encoder includes the prototype batch and counts unpadded input tokens. It returns embeddings "
        "and emits zero text tokens. Vision token counts come from llama.cpp usage. All inference is local. "
        "The API cost excludes hardware and electricity. Development coding-agent usage belongs to the separate transcript.",
    ]
    if not models:
        lines += ["", "Both model tools were disabled for this run."]
    atomic_write(usage_path, lambda stream: stream.write("\n".join(lines) + "\n"))
    return {"requests": len(outputs), "models": models, "output_sha256": file_hash(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--requests", type=Path, default=None, help="Defaults to the scored request CSV")
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--traces", type=Path, default=Path("run/scored_traces.jsonl"))
    parser.add_argument("--usage", type=Path, default=Path("run/usage_report.md"))
    parser.add_argument("--model-dir", type=Path, default=None, help="Local ONNX semantic model and tokenizer")
    parser.add_argument("--vision-url", default=None, help="Optional local SmolVLM llama.cpp base URL")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    router = SemanticRouter(args.model_dir) if args.model_dir else None
    vision = LocalModel(args.vision_url, VISION_MODEL, timeout=90) if args.vision_url else None
    if vision:
        vision.check()
    result = run(args.dataset, args.requests or args.dataset / "marketing_requests.csv",
                 args.output, args.traces, args.usage, router=router, vision=vision)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
