"""Independently audit a generated allocation CSV and its tool-call traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import operator
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

HEADER = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)
JSON_COLUMNS = tuple(column for column in HEADER if column.endswith("_json"))
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
OPERATORS = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}
DATA_FILES = {
    "case_scopes": "scope_id",
    "ads": "ad_id",
    "delivery_report": "delivery_id",
    "outcome_reports": "report_id",
    "secondary_reports": "report_id",
    "ad_limits": "limit_id",
    "ab_tests": "comparison_id",
    "video_segment_metrics": "segment_report_id",
}
GROUPS = {
    "Output format": "CSV fields, JSON objects, coverage and rationale",
    "Evidence": "source availability, scope, cutoff and traced tool use",
    "Metrics": "qualifying events, settled snapshot arithmetic and exact secondary limits",
    "Decisions": "spend, scope caps, ad caps, capacity and funded evidence",
    "Creative and tests": "cited creative ideas, completed arm records and experiment feasibility",
}


def number(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, list, dict)):
        return None
    try:
        numeric = float(value)
    except (ValueError, OverflowError, TypeError):
        return None
    return numeric if math.isfinite(numeric) else None


def close(actual: Any, expected: Any, precision: float = 0.011) -> bool:
    a, b = number(actual), number(expected)
    if a is None or b is None:
        return actual is None and expected is None
    return abs(a - b) <= precision


def strict_json(value: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"JSON constant {token} is invalid")

    return json.loads(value, parse_constant=reject_constant)


def read_csv(path: Path) -> tuple[tuple[str, ...], list[dict]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        return tuple(reader.fieldnames or ()), list(reader)


def index(rows: Iterable[dict], *columns: str) -> dict[tuple, list[dict]]:
    by_key = defaultdict(list)
    for row in rows:
        by_key[tuple(row[column] for column in columns)].append(row)
    return by_key


def latest(rows: Iterable[dict], cutoff: str, *, effective: bool = False) -> dict | None:
    visible = (
        row for row in rows
        if row["reported_on"] <= cutoff and (not effective or row["effective_on"] <= cutoff)
    )
    return max(
        visible,
        key=lambda row: (
            row["effective_on"] if effective else row["reported_on"],
            row["reported_on"],
            int((row.get("report_id") or row["limit_id"]).rsplit("_", 1)[-1]),
        ),
        default=None,
    )


def strings_in(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings_in(item)


@dataclass
class Verdict:
    case_id: str
    checks: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def check(self, group: str, passed: bool, detail: str) -> bool:
        self.checks[group]["total"] += 1
        if passed:
            self.checks[group]["passed"] += 1
        else:
            self.failures.append(f"{group} — {detail}")
        return passed


class Evidence:
    """Read SQLite directly so the evaluator uses its own joins and cutoff logic."""

    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.tables = {}
        self.sources = defaultdict(list)
        for table, key in DATA_FILES.items():
            path = (self.directory / f"{table}.sqlite").as_uri()
            with closing(sqlite3.connect(f"{path}?mode=ro", uri=True)) as connection:
                connection.row_factory = sqlite3.Row
                rows = [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]
            self.tables[table] = rows
            for row in rows:
                self.sources[row[key]].append((table, row))

        self.scopes = {row["scope_id"]: row for row in self.tables["case_scopes"]}
        self.ads = {row["ad_id"]: row for row in self.tables["ads"]}
        self.deliveries = {row["delivery_id"]: row for row in self.tables["delivery_report"]}
        self.placements = index(self.tables["delivery_report"], "scope_id", "ad_id")
        self.outcomes = index(self.tables["outcome_reports"], "delivery_id", "event", "stage")
        self.secondary = index(self.tables["secondary_reports"], "delivery_id", "metric")
        self.limits = index(self.tables["ad_limits"], "scope_id", "ad_id")
        self.comparisons = index(self.tables["ab_tests"], "comparison_id")
        self.briefs = {}
        for path in sorted((self.directory / "campaign_briefs").glob("*.md")):
            campaign = re.search(r"\bCampaign ID\*\*\s+\x60([^\x60]+)\x60", path.read_text(encoding="utf-8"))
            if campaign:
                self.briefs[campaign[1]] = path.relative_to(self.directory).as_posix()

    def deliveries_for(self, key: tuple, cutoff: str) -> list[dict]:
        return [row for row in self.placements.get(key, ()) if row["delivery_date"] <= cutoff]

    def scope_of(self, table: str, row: dict) -> dict | None:
        scope = row.get("scope_id")
        if not scope and table != "ads":
            scope = self.deliveries.get(row.get("delivery_id"), {}).get("scope_id")
        return self.scopes.get(scope)

    def source_problem(self, source: str, request: dict) -> str | None:
        case_id, campaign, cutoff = (request[key] for key in ("case_id", "campaign_id", "as_of"))
        if source in {case_id, campaign, f"request:{case_id}", f"brief:{campaign}"}:
            return None
        brief = self.briefs.get(campaign)
        if brief and (source == brief or source.endswith(f"/{brief}")):
            return None
        records = self.sources.get(source, ())
        if not records:
            media = source.removeprefix("dataset/")
            for row in self.tables["ads"]:
                if row["campaign_id"] != campaign:
                    continue
                if any(part.strip() == media for part in (row["media_path"] or "").splitlines()) and (
                    self.directory / media
                ).is_file():
                    return None
            return f"{source} does not identify a supplied source"
        failures = []
        for table, row in records:
            scope = self.scope_of(table, row)
            delivery = self.deliveries.get(row.get("delivery_id"), {})
            ad = self.ads.get(delivery.get("ad_id"), {})
            is_peer = ad.get("ad_source") == "peer" and ad.get("campaign_id") == campaign
            named_delivery = row.get("delivery_id") and row["delivery_id"] in request["question"]
            if scope and scope["case_id"] != case_id and not (is_peer or named_delivery):
                failures.append("has a scope outside the request")
                continue
            if table == "ads" and row["campaign_id"] != campaign:
                failures.append("belongs to a different campaign")
                continue
            if row.get("reported_on", "") > cutoff or row.get("delivery_date", "") > cutoff:
                failures.append("was unavailable at the cutoff")
                continue
            return None
        return f"{source} {failures[0]}"

    def metric_sources(self, delivery_ids: list[str], request: dict) -> tuple[list, list]:
        cutoff = request["as_of"]
        signed_only = "latest signed seven-day reconciliation" in request["question"].lower()
        return (
            [
                latest(
                    (
                        report
                        for report in self.outcomes.get((delivery_id, request["success_event"], "outcome"), ())
                        if not signed_only
                        or "signed seven-day reconciliation" in (report["measurement_definition"] or "").lower()
                    ),
                    cutoff,
                )
                for delivery_id in delivery_ids
            ],
            [
                latest(self.secondary.get((delivery_id, request["secondary_metric"]), ()), cutoff)
                for delivery_id in delivery_ids
            ],
        )


def status_for(reports: list, fields: tuple[str, ...], cutoff: str) -> str:
    if not reports:
        return "unavailable"
    ready = [
        bool(row and all(row[field] is not None for field in fields)
             and (row["settles_on"] or "") <= cutoff)
        for row in reports
    ]
    if all(ready):
        return "confirmed"
    waiting = any(row and (row["settles_on"] or "") > cutoff for row in reports)
    if any(ready):
        return "partial_window"
    return "pending" if waiting else "unavailable"


def metric_pair(metric: dict) -> tuple:
    scope = metric.get("scope")
    return (scope.get("scope_id") if isinstance(scope, dict) else None, metric.get("ad_variant_id"))


def compare_limit(value: float, request: dict) -> bool:
    return OPERATORS[request["secondary_operator"]](value, float(request["secondary_limit_pct"]))


def check_trace(trace: dict | None, row: dict, request: dict, evidence: Evidence, verdict: Verdict) -> None:
    group = "Evidence"
    if not verdict.check(group, trace is not None, "scored execution trace is missing"):
        return
    expected = {key: request[key] for key in ("case_id", "campaign_id", "as_of")}
    verdict.check(group, all(trace.get(k) == v for k, v in expected.items()), "trace metadata differs from the request")
    calls = trace.get("tool_calls")
    if not verdict.check(group, isinstance(calls, list), "trace must contain actual tool calls"):
        return
    by_tool = {call.get("tool"): call for call in calls if isinstance(call, dict) and isinstance(call.get("tool"), str)}
    brief = evidence.briefs.get(request["campaign_id"], "")
    brief_strings = list(strings_in(by_tool.get("get_client_brief", {}).get("result")))
    verdict.check(
        group, bool(brief) and any(brief in value or request["campaign_id"] == value for value in brief_strings),
        "brief tool did not identify the correct campaign brief",
    )
    for name in ("get_campaign_performance", "compare_performance", "plan_budget", "inspect_creatives_and_comparisons"):
        verdict.check(group, by_tool.get(name, {}).get("result") is not None, f"trace omitted {name} results")
    rec = trace.get("recommendation")
    verdict.check(
        group, isinstance(rec, dict) and all(rec.get(column) == row.get(column) for column in JSON_COLUMNS)
        and close(rec.get("unallocated_budget_usd"), row.get("unallocated_budget_usd"))
        and rec.get("rationale") == row.get("rationale"),
        "trace recommendation differs from the submitted CSV",
    )
    verdict.check(group, bool(trace.get("reasoning_summary")), "trace lacks a decision summary")
    verdict.check(group, bool(trace.get("validation")), "trace lacks a validation result")
    performance = by_tool.get("get_campaign_performance", {}).get("result")
    if isinstance(performance, dict) and isinstance(performance.get("source_ids"), list):
        for source in performance["source_ids"]:
            error = (evidence.source_problem(source, request) if isinstance(source, str)
                     else "a non-string source identifier")
            if error:
                verdict.check(group, False, f"performance tool included {error}")


def check_metrics(metrics: list[dict], request: dict, evidence: Evidence, verdict: Verdict) -> dict:
    group = "Metrics"
    approved = {}
    for item in metrics:
        scope, ad = metric_pair(item)
        primary, secondary = item.get("primary"), item.get("secondary")
        key = scope, ad
        if not verdict.check(
            group, all(isinstance(value, str) for value in key)
            and evidence.scopes.get(scope, {}).get("case_id") == request["case_id"]
            and ad in evidence.ads, f"invalid metric placement {key}",
        ):
            continue
        if not verdict.check(group, isinstance(primary, dict) and isinstance(secondary, dict),
                             f"{ad} {scope} lacks primary or secondary metric objects"):
            continue
        component_field_sets = (
            (primary, {"name", "value", "unit", "status"}),
            (secondary, {"name", "value", "unit", "status", "operator", "limit", "meets_limit"}),
        )
        if not verdict.check(
            group, all(fields <= m.keys() and isinstance(m["status"], str) and m["status"] in STATUSES
                       and isinstance(m["unit"], str) and (m["value"] is None or number(m["value"]) is not None)
                       for m, fields in component_field_sets), f"{ad} {scope} has malformed metric fields",
        ):
            continue
        units = ("count",) if request["objective"] == "max_confirmed_outcomes" else ("USD",)
        verdict.check(
            group, primary["name"] == request["objective"] and primary["unit"] in units
            and secondary["unit"] == "percent" and secondary["name"] == request["secondary_metric"]
            and secondary["operator"] == request["secondary_operator"]
            and close(secondary["limit"], request["secondary_limit_pct"]),
            f"{ad} {scope} misidentifies the objective or secondary rule",
        )
        ids = item.get("delivery_ids")
        deliveries = {r["delivery_id"]: r for r in evidence.deliveries_for(key, request["as_of"])}
        if ids is None:
            ids = list(deliveries)
        if not verdict.check(group, isinstance(ids, list) and all(isinstance(i, str) for i in ids)
                             and len(set(ids)) == len(ids) and set(ids) <= deliveries.keys(),
                             f"{ad} {scope} includes unavailable or unrelated deliveries"):
            continue
        outcomes, secondary_snapshots = evidence.metric_sources(ids, request)
        primary_status = status_for(outcomes, ("count",), request["as_of"])
        definitions = {r["measurement_definition"] for r in outcomes if r and r["measurement_definition"]}
        if len(definitions) > 1:
            primary_status = "unavailable"
        secondary_status = status_for(secondary_snapshots, ("numerator", "denominator"), request["as_of"])
        windows = {row["window_days"] for row in secondary_snapshots if row}
        if secondary_status == "confirmed" and (len(windows) != 1 or any(
            row["denominator"] == 0 for row in secondary_snapshots
        )):
            secondary_status = "unavailable"
        observed_spend = sum(deliveries[i]["spend_usd"] for i in ids)
        observed_outcomes = sum(report["count"] for report in outcomes) if primary_status == "confirmed" else None
        if primary["status"] == "confirmed":
            verdict.check(group, primary_status == "confirmed", f"{ad} {scope} labels an unsettled outcome confirmed")
            if "qualifying_outcomes" in item:
                verdict.check(group, close(item["qualifying_outcomes"], observed_outcomes),
                              f"{ad} {scope} outcome count differs from the latest qualifying event tally")
            if "spend_usd" in item:
                verdict.check(group, close(item["spend_usd"], observed_spend),
                              f"{ad} {scope} historical spend differs from linked deliveries")
            if observed_outcomes is not None:
                if request["objective"] == "cost_per_outcome":
                    expected = observed_spend / observed_outcomes if observed_outcomes > 0 else None
                    verdict.check(group, close(primary["value"], expected),
                                  f"{ad} {scope} cost per outcome differs from spend divided by outcomes")
                elif request["objective"] == "max_confirmed_outcomes":
                    verdict.check(group, close(primary["value"], observed_outcomes),
                                  f"{ad} {scope} count differs from qualifying outcomes")
                elif request["objective"] == "net_value" and number(request["outcome_value_usd"]) is not None:
                    unit_net = float(request["outcome_value_usd"]) - (number(request["incentive_cost_usd"]) or 0.0)
                    expected = observed_outcomes * unit_net - observed_spend
                    verdict.check(group, close(primary["value"], expected),
                                  f"{ad} {scope} contribution differs from outcome value less spending")
                elif request["objective"] == "net_value":
                    check_signed_value(primary, request, evidence, key, observed_outcomes, observed_spend, verdict)
            forecast = item.get("booking_forecast")
            if isinstance(forecast, dict) and observed_spend > 0 and observed_outcomes is not None:
                quoted = number(forecast.get("quoted_spend_usd"))
                verdict.check(
                    group, quoted is not None and close(
                        forecast.get("projected_qualifying_outcomes"), math.floor(quoted * observed_outcomes / observed_spend + 1e-10)
                    ), f"{ad} {scope} fixed-quote forecast does not use whole outcomes from observed efficiency",
                )
        if primary["status"] in {"pending", "unavailable"}:
            verdict.check(group, primary["value"] is None, f"{ad} {scope} unresolved primary metric contains a value")
            if primary_status == "confirmed":
                verdict.check(
                    group, observed_outcomes == 0 and request["objective"] == "cost_per_outcome"
                    or request["objective"] == "net_value",
                    f"{ad} {scope} omits a settled primary metric",
                )
        if secondary["status"] == "confirmed":
            verdict.check(group, secondary_status == "confirmed",
                          f"{ad} {scope} labels unsettled or incompatible secondary evidence confirmed")
            if secondary_status == "confirmed":
                numerator = sum(report["numerator"] for report in secondary_snapshots)
                denominator = sum(report["denominator"] for report in secondary_snapshots)
                expected = 100.0 * numerator / denominator
                verdict.check(group, close(secondary["value"], expected),
                              f"{ad} {scope} secondary rate differs from the latest matched review counts")
                verdict.check(group, secondary["meets_limit"] is compare_limit(expected, request),
                              f"{ad} {scope} gives an incorrect limit result")
                for component, count in (("numerator", numerator), ("denominator", denominator)):
                    if component in secondary:
                        verdict.check(group, close(secondary[component], count),
                                      f"{ad} {scope} secondary {component} differs from record")
        if secondary["status"] in {"pending", "unavailable"}:
            verdict.check(group, secondary["value"] is None and secondary["meets_limit"] is None,
                          f"{ad} {scope} declares a value or limit verdict for an unresolved secondary metric")
            verdict.check(group, secondary_status != "confirmed", f"{ad} {scope} omits a settled secondary rate")
        if secondary["status"] == "partial_window":
            check_partial(secondary, request, verdict, f"{ad} {scope}")
        combined_projection = "combined projected" in request["question"].lower()
        usable = (
            primary["status"] == "confirmed" and primary_status == "confirmed"
            and observed_outcomes is not None and observed_outcomes > 0
        ) or combined_projection and isinstance(item.get("signed_projection"), dict)
        if usable:
            approved.setdefault(key, []).append((item, observed_spend, observed_outcomes))
    return approved


def check_signed_value(
    primary: dict, request: dict, evidence: Evidence, placement: tuple,
    outcomes: int, spend: float, verdict: Verdict,
) -> None:
    question = request["question"]
    dated = re.search(r"terms published and effective on (\d{4}-\d{2}-\d{2})", question, re.I)
    value = None
    incentive = number(request["incentive_cost_usd"]) or 0.0
    if dated and dated[1] <= request["as_of"]:
        sentence = question[dated.end():].split(". ", 1)[0]
        amounts = re.findall(r"\$([\d.]+)(?: per qualifying \w+)? for (ad_\d+)", sentence, re.I)
        value = dict((ad, number(amount)) for amount, ad in amounts).get(placement[1])
        if "already reflect returns and offer credits" in question.lower():
            incentive = 0.0
    if value is None:
        limit = latest(evidence.limits.get(placement, ()), request["as_of"], effective=True)
        quoted = re.search(r"contribution is \$([\d.]+) per qualifying", (limit or {}).get("reason", ""), re.I)
        value = number(quoted[1]) if quoted else None
    if value is not None:
        expected = (value - incentive) * outcomes - spend
        verdict.check("Metrics", close(primary.get("value"), expected),
                      f"{placement[1]} {placement[0]} net contribution differs from active economics")


def check_partial(secondary: dict, request: dict, verdict: Verdict, placement: str) -> None:
    group = "Metrics"
    question = request["question"]
    handoff = re.search(r"(\d+)\s+misroutes? among the (\d+) adjudicated", question, flags=re.I)
    unresolved = re.search(r"\b(\d+|one|two|three) (?:are )?unresolved", question, flags=re.I)
    if handoff and unresolved and "worst-case" in question.lower():
        raw = unresolved[1].lower()
        outstanding = {"one": 1, "two": 2, "three": 3}.get(raw, number(raw))
        numerator, adjudicated = map(int, handoff.groups())
        expected_max = 100.0 * (numerator + outstanding) / (adjudicated + outstanding)
        expected_min = 100.0 * numerator / (adjudicated + outstanding)
        verdict.check(group, close(secondary.get("worst_case_pct"), expected_max)
                      and close(secondary.get("best_case_pct"), expected_min),
                      f"{placement} fixed-cohort uncertainty bounds are incorrect")
        verdict.check(group, secondary["meets_limit"] is compare_limit(expected_max, request),
                      f"{placement} worst-case approval is inconsistent")
        if "max_additional_numerator" in secondary:
            allowed = math.floor(float(request["secondary_limit_pct"]) * (adjudicated + outstanding) / 100)
            verdict.check(group, close(secondary["max_additional_numerator"], max(0, allowed - numerator)),
                          f"{placement} reports the wrong number of additional adverse events allowed")
    else:
        verdict.check(group, secondary["meets_limit"] is None,
                      f"{placement} labels an incomplete window as definitive")


def check_decisions(
    row: dict, metrics: dict, request: dict, evidence: Evidence, verdict: Verdict,
) -> None:
    group = "Decisions"
    budget = float(request["budget_usd"])
    cutoff = request["as_of"]
    question = request["question"]
    remaining = number(row["unallocated_budget_usd"])
    totals = defaultdict(float)
    placements = defaultdict(float)
    allocations = row["allocations_json"]
    combined_projection = "combined projected" in question.lower()
    projected_num = projected_den = 0.0
    minimum = re.search(r"require at least (\d+) confirmed outcomes", question, re.I)
    for allocation in allocations:
        amount = number(allocation.get("allocation_usd"))
        scope_id, ad_id = metric_pair(allocation)
        if not verdict.check(
            group, amount is not None and amount > 0 and isinstance(scope_id, str) and isinstance(ad_id, str),
            "allocation requires a positive USD amount and valid scope/ad identifiers",
        ):
            continue
        placement = scope_id, ad_id
        totals[scope_id] += amount
        placements[placement] += amount
        scope, ad = evidence.scopes.get(scope_id, {}), evidence.ads.get(ad_id, {})
        if not verdict.check(
            group, scope.get("case_id") == request["case_id"] and scope.get("eligible") == 1
            and ad.get("ad_source") == "campaign" and ad.get("campaign_id") == request["campaign_id"],
            f"{ad_id} {scope_id} is a prohibited, peer, or unrelated placement",
        ):
            continue
        rows = metrics.get(placement, [])
        if combined_projection:
            rows = [m for m in rows if isinstance(m[0].get("signed_projection"), dict)]
        else:
            rows = [m for m in rows if m[0]["secondary"]["meets_limit"] is True and
                    m[0]["secondary"]["status"] in {"confirmed", "partial_window"}]
        if verdict.check(group, bool(rows), f"{ad_id} {scope_id} has no qualifying metric evidence for funding"):
            metric, historic_spend, outcomes = rows[0]
            if combined_projection:
                signed = metric["signed_projection"]
                numerator = number(signed.get("projected_secondary_numerator"))
                denominator = number(signed.get("projected_secondary_denominator"))
                verdict.check(group, close(signed.get("quoted_spend_usd"), amount, 0.001),
                              f"{ad_id} {scope_id} does not match its signed projection amount")
                if verdict.check(group, numerator is not None and denominator is not None and denominator > 0
                                 and 0 <= numerator <= denominator, f"{ad_id} {scope_id} lacks projected review counts"):
                    projected_num += numerator
                    projected_den += denominator
                    verdict.check(group, close(signed.get("projected_secondary_pct"), 100.0 * numerator / denominator),
                                  f"{ad_id} {scope_id} uses incorrect projected rate arithmetic")
                    market_cap = re.search(r"(\d+(?:\.\d+)?)% [^.;]+ cap in every funded market", question, flags=re.I)
                    if market_cap:
                        verdict.check(group, 100.0 * numerator / denominator <= float(market_cap[1]),
                                      f"{ad_id} {scope_id} violates the projected per-market limit")
            if minimum:
                verdict.check(group, outcomes is not None and outcomes >= int(minimum[1]),
                              f"{ad_id} {scope_id} funds an option below the requested outcome sample floor")
            if "require zero live-mode misroutes" in question.lower():
                live = [
                    latest(evidence.secondary.get((r["delivery_id"], "live_mode_misrouting_rate"), ()), cutoff)
                    for r in evidence.deliveries_for(placement, cutoff)
                ]
                verdict.check(group, bool(live) and all(r and r["denominator"] and r["numerator"] == 0 for r in live),
                              f"{ad_id} {scope_id} lacks evidence for the separate zero-misroute guard")
            limit = latest(evidence.limits.get(placement, ()), cutoff, effective=True)
            if limit and limit["remaining_capacity"] is not None:
                run_capacity = limit["remaining_capacity"]
                verdict.check(group, run_capacity > 0, f"{ad_id} {scope_id} has no remaining operating capacity")
                if historic_spend > 0 and outcomes is not None:
                    projected_amount = amount * outcomes / historic_spend
                    if isinstance(metric.get("booking_forecast"), dict):
                        projected_amount = math.floor(projected_amount + 1e-10)
                    verdict.check(group, projected_amount <= run_capacity + 0.011,
                                  f"{ad_id} {scope_id} projected qualifying outcomes exceed capacity")
    for scope_id, total in totals.items():
        cap = evidence.scopes.get(scope_id, {}).get("max_spend_usd")
        if cap is not None:
            verdict.check(group, total <= cap + 0.001, f"{scope_id} exceeds its {cap:g} USD scope cap")
    for (scope_id, ad_id), spend in placements.items():
        limit = latest(evidence.limits.get((scope_id, ad_id), ()), cutoff, effective=True)
        if limit and limit["max_spend_usd"] is not None:
            cap = limit["max_spend_usd"]
            verdict.check(group, spend <= cap + 0.001, f"{ad_id} {scope_id} exceeds its {cap:g} USD active ad cap")
            if "no partial blocks" in question.lower():
                verdict.check(group, close(spend, cap), f"{ad_id} {scope_id} uses part of an indivisible quote")
    if combined_projection and allocations and projected_den:
        verdict.check(group, compare_limit(100.0 * projected_num / projected_den, request),
                      "combined projected counts violate the rollout secondary rule")
        check_portfolio_terms(placements, metrics, request, evidence, verdict)
    if "full-budget alternatives" in question.lower() and allocations:
        verdict.check(group, len(placements) == 1 and close(sum(placements.values()), budget),
                      "uses a partial or multiple full-budget alternatives")
    if "one more $" in question.lower() and " block" in question.lower() and allocations:
        verdict.check(group, len(placements) == 1 and close(sum(placements.values()), budget),
                      "does not match the requested single full-budget block")
    if re.search(r"(?:book|use) at most one", question, re.I):
        verdict.check(group, len(placements) <= 1, "funds multiple alternatives under a one-booking limit")
    shared_names = re.search(r"shared cap covers ([^.]+)", question, re.I)
    shared_offers = re.findall(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)",
        question, re.I,
    )
    shared_on_date = [(date, float(cap)) for date, cap in shared_offers if date <= cutoff]
    if shared_names and shared_on_date:
        active_cap = max(shared_on_date)[1]
        ads = set(re.findall(r"\bad_\d+\b", shared_names[1]))
        booked = sum(spend for (_, ad_id), spend in placements.items() if ad_id in ads)
        verdict.check(group, booked <= active_cap + 0.001, f"shared ad cap of {active_cap:g} USD is exceeded")
    verdict.check(group, remaining is not None and remaining >= 0 and close(sum(totals.values()) + remaining, budget, 0.001),
                  "rollout spend and unallocated amount do not reconcile to the request budget")
    if not allocations:
        verdict.check(group, bool(row["decision_metrics_json"] or budget == 0),
                      "holding a nonzero budget requires an explanation backed by metric evidence")


def check_portfolio_terms(placements: dict, metrics: dict, request: dict, evidence: Evidence, verdict: Verdict) -> None:
    """Recreate the fixed amounts and counts directly from the signed booking text."""
    group = "Decisions"
    question = request["question"]
    standalones = {}
    standalone = (
        r"spend \$([\d.]+) on (ad_\d+) in ([^.]+?) for (\d+) qualifying \w+ "
        r"from (\d+) \w+ with (\d+) expected \w+"
    )
    for amount, ad_id, region, outcomes, denom, numer in re.findall(standalone, question, re.I):
        standalones[(ad_id, region.lower(), float(amount))] = tuple(map(int, (outcomes, numer, denom)))
    split_booking = re.search(
        r"spend \$([\d.]+) on ([^.:]+) (ad_\d+) for (\d+) qualifying \w+ and "
        r"\$([\d.]+) on ([^.:]+) (ad_\d+) for (\d+)", question, re.I,
    )
    split_counts = re.search(
        r"bundle projects (\d+) \w+ from (\d+) ([^.]+?) \w+ and (\d+) from (\d+) ([^.]+?) \w+\.",
        question, re.I,
    )
    bundle = {}
    if split_booking and split_counts:
        for (amount, region, ad_id, outcomes), (numer, denom, audience) in zip(
            (split_booking.groups()[:4], split_booking.groups()[4:]),
            (split_counts.groups()[:3], split_counts.groups()[3:]),
        ):
            if region.lower() == audience.lower():
                bundle[(ad_id, region.lower(), float(amount))] = tuple(map(int, (outcomes, numer, denom)))
    booked = {}
    for placement, spend in placements.items():
        scope, ad = placement
        region = evidence.scopes.get(scope, {}).get("region", "").lower()
        matches = [m[0]["signed_projection"] for m in metrics.get(placement, ()) if "signed_projection" in m[0]]
        if matches:
            fields = ("projected_qualifying_outcomes", "projected_secondary_numerator", "projected_secondary_denominator")
            booked[ad, region, spend] = tuple(number(matches[0].get(key)) for key in fields)
    if standalones and bundle:
        verdict.check(group, booked == bundle or bool(booked) and all(
            standalones.get(key) == counts for key, counts in booked.items()
        ), "fixed rollout mixes the overlapping bundle and standalones or changes their signed figures")


def text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def strings(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(text(item) for item in value)


def check_arm_results(comparison: dict, records: list[dict], request: dict, evidence: Evidence, verdict: Verdict) -> None:
    group = "Creative and tests"
    armed = index(records, "arm_id")
    cutoff = request["as_of"]
    results = comparison.get("arm_results")
    if results is None:
        return
    if not verdict.check(group, isinstance(results, list) and all(isinstance(r, dict) for r in results)
                         and all(isinstance(r.get("arm_id"), str) for r in results)
                         and Counter(r["arm_id"] for r in results) == Counter(arm for arm, in armed),
                         "completed comparison omits or duplicates reported arm results"):
        return
    for result in results:
        arm = result["arm_id"]
        ids = [r["delivery_id"] for r in armed[(arm,)]]
        if not verdict.check(group, isinstance(result.get("delivery_ids"), list)
                             and sorted(map(str, result["delivery_ids"])) == sorted(ids),
                             f"{arm} uses the wrong deliveries for its completed comparison"):
            continue
        if "spend_usd" in result:
            expected = sum(evidence.deliveries[i]["spend_usd"] for i in ids)
            verdict.check(group, close(result["spend_usd"], expected), f"{arm} uses incorrect total historical spend")
        outcomes, secondary = evidence.metric_sources(ids, request)
        if result.get("qualifying_outcomes") is not None:
            expected = sum(r["count"] for r in outcomes) if status_for(outcomes, ("count",), cutoff) == "confirmed" else None
            verdict.check(group, close(result["qualifying_outcomes"], expected),
                          f"{arm} has incorrect settled qualifying outcomes")
        stat = result.get("secondary")
        if isinstance(stat, dict) and stat.get("status") == "confirmed":
            comparable = status_for(secondary, ("numerator", "denominator"), cutoff) == "confirmed"
            if verdict.check(group, comparable, f"{arm} declares unavailable secondary results settled"):
                denominator = sum(r["denominator"] for r in secondary)
                if denominator:
                    value = 100.0 * sum(r["numerator"] for r in secondary) / denominator
                    verdict.check(group, close(stat.get("value"), value), f"{arm} secondary rate uses the wrong denominator")
                    verdict.check(group, stat.get("meets_limit") is compare_limit(value, request),
                                  f"{arm} competitor clears the wrong secondary limit")


def check_ideas(row: dict, request: dict, evidence: Evidence, verdict: Verdict) -> None:
    group = "Creative and tests"
    cited = {v["source_id"] for v in row["evidence_refs_json"] if isinstance(v.get("source_id"), str)}
    for creative in row["creative_recommendations_json"]:
        ad = creative.get("ad_variant_id")
        verdict.check(
            group, "ad_variant_id" in creative and (ad is None or isinstance(ad, str)
            and evidence.ads.get(ad, {}).get("campaign_id") == request["campaign_id"])
            and text(creative.get("element")) and text(creative.get("proposed_change")),
            "creative recommendation is missing the creative element, concrete change or valid ad",
        )
        if "source_id" in creative:
            verdict.check(group, creative["source_id"] in cited if isinstance(creative["source_id"], str) else False,
                          "creative source has no matching evidence citation")

    question = request["question"]
    explicit_media = re.search(
        r"\$(\d+(?:\.\d+)?) (?:of media )?(?:for each|per) arm", question, re.I,
    )
    fee = re.search(r"\$(\d+(?:\.\d+)?) (?:setup|production|one-time|one time) fee", question, re.I)
    expected_floor = None if not explicit_media else 2 * float(explicit_media[1]) + (
        float(fee[1]) if fee else 0
    )
    if "report both completed arms" in question.lower():
        verdict.check(group, any(c.get("status") == "analyzed" for c in row["comparisons_json"]),
                      "request explicitly asks for both completed arms")
    if re.search(r"\b(?:propose|recommend|design|draft|sketch) (?:one |a |an )?[^.]{0,60}\btest\b", question, re.I):
        verdict.check(group, any(c.get("status") == "proposed" for c in row["comparisons_json"]),
                      "request explicitly asks for a follow-up test")
    for comparison in row["comparisons_json"]:
        arms = comparison.get("arms")
        keys = ("arms", "varied", "held_fixed")
        if not verdict.check(group, all(strings(comparison.get(k)) for k in keys)
                             and len(set(arms)) == len(arms) and len(arms) >= 2,
                             "comparison needs at least two distinct, defined arms plus changed and fixed elements"):
            continue
        if comparison.get("status") == "proposed":
            verdict.check(group, "comparison_id" in comparison and comparison["comparison_id"] is None
                          and text(comparison.get("decision_rule")), "proposed test lacks a switch rule or uses a recorded ID")
            check_feasibility(comparison, request, row, expected_floor, verdict)
        elif comparison.get("status") == "analyzed":
            comparison_id = comparison.get("comparison_id")
            records = list(evidence.comparisons.get((comparison_id,), ())) if isinstance(comparison_id, str) else []
            visible = [
                r for r in records if r["reported_on"] <= request["as_of"]
                and evidence.scope_of("ab_tests", r)["case_id"] == request["case_id"]
            ]
            verdict.check(group, bool(visible) and len(visible) == len(records)
                          and set(arms) == {r["arm_id"] for r in visible} and text(comparison.get("finding")),
                          "completed test has missing, unpublished or unrelated arms")
            if visible and len(visible) == len(records):
                verdict.check(group, comparison_id in cited, f"{comparison_id} has no matching evidence citation")
                check_arm_results(comparison, visible, request, evidence, verdict)
        else:
            verdict.check(group, False, "comparison status must be proposed or analyzed")


def check_feasibility(proposal: dict, request: dict, row: dict, expected_floor: float | None, verdict: Verdict) -> None:
    group = "Creative and tests"
    if expected_floor is not None:
        verdict.check(group, close(proposal.get("estimated_cost_usd"), expected_floor),
                      "proposed cost omits a stated arm price or fee")
    if "estimated_cost_usd" in proposal:
        cost = number(proposal["estimated_cost_usd"])
        remaining = number(row["unallocated_budget_usd"])
        verdict.check(group, close(proposal.get("available_for_test_usd"), remaining),
                      "test uses a balance other than post-rollout unallocated budget")
        if cost is not None and remaining is not None:
            verdict.check(group, proposal.get("fits_budget") is (cost <= remaining + 0.001),
                          "test budget verdict disagrees with quoted cost and remaining spend")
    if isinstance(proposal.get("test_scope_id"), str):
        verdict.check(group, bool(proposal["test_scope_id"].strip()), "test scope identifier is empty")
    slots = proposal.get("slot_options", [])
    if not verdict.check(group, isinstance(slots, list), "experiment slot options must be a list"):
        return
    limit_date = proposal.get("test_result_deadline")
    lower_dated_request = re.search(r"\b(?:report|result|readout).{0,180}\bby [A-Z][a-z]+ \d{1,2}\b", request["question"])
    if lower_dated_request and expected_floor is not None:
        verdict.check(group, "fits_deadline" in proposal, "test under a result deadline lacks a timing verdict")
    for slot in slots:
        if not isinstance(slot, dict):
            verdict.check(group, False, "test slot details must use objects")
            continue
        needed = number(slot.get("required_per_arm"))
        available = number(slot.get("available_per_arm"))
        daily = number(slot.get("assigned_per_arm_per_day"))
        if needed is not None and available is not None:
            verdict.check(group, slot.get("fits_sample") is (needed <= available), "test slot sample verdict is incorrect")
        if needed is not None and daily is not None and daily > 0 and "delivery_days" in slot:
            days = math.ceil(needed / daily)
            verdict.check(group, close(slot["delivery_days"], days), "delivery duration fails to round up to full days")
            start = slot.get("start_date")
            delay = number(slot.get("reporting_days"))
            if start and delay is not None:
                try:
                    readout = date.fromisoformat(start) + timedelta(days=days + delay)
                except (TypeError, ValueError):
                    verdict.check(group, False, "experiment slot contains a malformed start date")
                else:
                    verdict.check(group, slot.get("planned_result_date") == readout.isoformat(),
                                  "planned test readout omits delivery or reporting time")
                    if isinstance(limit_date, str):
                        verdict.check(group, slot.get("fits_deadline") is (readout.isoformat() <= limit_date),
                                      "test slot timing verdict disagrees with result deadline")


def check_case(row: dict, request: dict, evidence: Evidence, trace: dict | None, use_traces: bool) -> Verdict:
    verdict = Verdict(request["case_id"])
    output_group = "Output format"
    if not verdict.check(output_group, bool(row), "missing prediction row"):
        return verdict
    if not verdict.check(output_group, set(row) == set(HEADER) and all(isinstance(v, str) for v in row.values()),
                         "prediction has malformed or absent CSV fields"):
        return verdict
    decoded = row.copy()
    for column in JSON_COLUMNS:
        cell = row[column]
        try:
            items = strict_json(cell)
        except ValueError:
            items = None
        good = verdict.check(output_group, isinstance(items, list) and all(isinstance(item, dict) for item in items),
                             f"{column} must contain a strict JSON array of objects")
        verdict.check(output_group, "\n" not in cell and "\r" not in cell,
                      f"{column} contains a line break")
        decoded[column] = items if good else []
    verdict.check(output_group, text(row["rationale"]), "plan has no rationale")
    if use_traces:
        check_trace(trace, decoded, request, evidence, verdict)
    refs = decoded["evidence_refs_json"]
    verdict.check("Evidence", bool(refs), "plan lacks source citations")
    for source in refs:
        source_id = source.get("source_id")
        if verdict.check("Evidence", text(source_id) and text(source.get("detail")),
                         "source reference lacks its ID or supporting detail"):
            error = evidence.source_problem(source_id, request)
            verdict.check("Evidence", error is None, error or "")
    metrics = check_metrics(decoded["decision_metrics_json"], request, evidence, verdict)
    check_decisions(decoded, metrics, request, evidence, verdict)
    check_ideas(decoded, request, evidence, verdict)
    return verdict


def summarize(verdicts: list[Verdict]) -> dict[str, dict]:
    aggregated = defaultdict(Counter)
    for verdict in verdicts:
        for category, counts in verdict.checks.items():
            aggregated[category].update(counts)
    return {
        key: dict(aggregated[key], failed=aggregated[key]["total"] - aggregated[key]["passed"])
        for key in GROUPS
    }


def normalized_allocations(row: dict) -> dict:
    placements = defaultdict(float)
    try:
        for allocation in json.loads(row["allocations_json"]):
            placements[metric_pair(allocation)] += float(allocation["allocation_usd"])
    except (KeyError, ValueError, TypeError, AttributeError):
        return {}
    return dict(placements)


def output_report(
    path: Path, verdicts: list[Verdict], issues: list[str], dataset: Path, source: Path,
    use_traces: bool, sample: tuple[int, int] | None,
) -> None:
    groups = summarize(verdicts)
    passed = sum(not verdict.failures for verdict in verdicts)
    lines = [
        "# Agent evaluation", "",
        f"Audited {len(verdicts)} requests against the SQLite records in {dataset} "
        f"and the parsed predictions in {source}. "
        f"{'Execution traces were checked.' if use_traces else 'Trace checks were skipped for this run.'}",
        "",
        f"**Case verdicts** — {passed} passed, {len(verdicts) - passed} failed.",
        "",
        "| Check group | Passed | Run | Pass rate | What was checked |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, description in GROUPS.items():
        counts = groups[name]
        total, successful = counts.get("total", 0), counts.get("passed", 0)
        percent = f"{100 * successful / total:.2f}%" if total else "—"
        lines.append(f"| {name} | {successful} | {total} | {percent} | {description} |")
    if issues:
        lines.extend(["", "## File-level errors", "", *(f"- {issue}" for issue in issues)])
    if sample:
        lines.extend(["", f"Sample allocation agreement with the worked plans was {sample[0]}/{sample[1]}. "
                       "This diagnostic allows alternative supported plans."])
    lines.extend([
        "", "The pass rate measures these automated assertions. The walkthrough leaves creative interpretation, "
        "case-specific decision quality, and all causal claims open to human review. It is a local report.",
        "", "## Per-request verdicts", "",
        "| Case | Verdict | Checks passed | Evidence and result |", "| --- | --- | ---: | --- |",
    ])
    for verdict in verdicts:
        total = sum(counts["total"] for counts in verdict.checks.values())
        successful = sum(counts["passed"] for counts in verdict.checks.values())
        labels = ", ".join(group.lower() for group in verdict.checks)
        details = " · ".join(verdict.failures + verdict.notes) if verdict.failures else f"Checked {labels}."
        details = details.replace("|", r"\|").replace("\n", " ")
        state = "PASS" if not verdict.failures else "FAIL"
        lines.append(f"| {verdict.case_id} | {state} | {successful}/{total} | {details} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def evaluation(
    dataset: Path, requests_path: Path, output: Path, traces_path: Path | None, worked: Path | None,
) -> tuple[list[Verdict], list[str], tuple[int, int] | None]:
    evidence = Evidence(dataset)
    _, requests = read_csv(requests_path)
    request_ids = [r["case_id"] for r in requests]
    header, predictions = read_csv(output)
    predictions_ids = [row.get("case_id", "") for row in predictions]
    rows = {row.get("case_id"): row for row in predictions}
    issues = []
    if header != HEADER:
        issues.append("Output header differs from the published column names or order.")
    if len(set(request_ids)) != len(request_ids):
        issues.append("Input requests contain duplicate case IDs.")
    if Counter(request_ids) != Counter(predictions_ids):
        extra = set(predictions_ids) - set(request_ids)
        missing = set(request_ids) - set(predictions_ids)
        duplicates = [row for row, count in Counter(predictions_ids).items() if count > 1]
        issues.append(f"Prediction coverage mismatch. Missing={sorted(missing)}, extra={sorted(extra)}, duplicates={duplicates}.")
    output_bytes = output.read_bytes()
    if b"\r" in output_bytes or not output_bytes.endswith(b"\n"):
        issues.append("Output CSV must use UTF-8 with LF line endings.")

    traces = {}
    if traces_path is not None:
        with traces_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    trace = strict_json(line)
                except ValueError:
                    issues.append(f"Trace line {line_number} is invalid JSON.")
                    continue
                if not isinstance(trace, dict) or not text(trace.get("case_id")):
                    issues.append(f"Trace line {line_number} has no case identifier.")
                    continue
                if trace["case_id"] in traces:
                    issues.append(f"Trace line {line_number} duplicates {trace['case_id']}.")
                traces[trace["case_id"]] = trace
        if set(traces) != set(request_ids):
            issues.append("Trace case coverage differs from the requested case IDs.")
    verdicts = [
        check_case(rows.get(r["case_id"], {}), r, evidence, traces.get(r["case_id"]), traces_path is not None)
        for r in requests
    ]
    agreement = None
    if worked is not None:
        _, expected = read_csv(worked)
        labels = {r["case_id"]: normalized_allocations(r) for r in expected if r["case_id"] in rows}
        agreement = sum(normalized_allocations(rows[key]) == label for key, label in labels.items()), len(labels)
        for verdict in verdicts:
            if verdict.case_id in labels and normalized_allocations(rows[verdict.case_id]) != labels[verdict.case_id]:
                verdict.notes.append("Allocation differs from the worked sample.")
    return verdicts, issues, agreement


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path, help="Defaults to dataset/marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--traces", type=Path, default=Path(__file__).with_name("scored_traces.jsonl"))
    parser.add_argument("--skip-traces", action="store_true", help="Audit worked plans without execution traces")
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("evaluation.md"))
    parser.add_argument("--worked-plans", type=Path, help="Optional sample allocation parity diagnostic")
    args = parser.parse_args()
    requests = args.requests or args.dataset / "marketing_requests.csv"
    traces_path = None if args.skip_traces else args.traces
    try:
        verdicts, issues, agreement = evaluation(args.dataset, requests, args.output, traces_path, args.worked_plans)
        output_report(args.report, verdicts, issues, args.dataset, args.output, traces_path is not None, agreement)
    except (OSError, ValueError, csv.Error, sqlite3.DatabaseError) as exc:
        parser.exit(2, f"Evaluation could not run. {exc}\n")
    failures = sum(bool(verdict.failures) for verdict in verdicts)
    print(f"{len(verdicts) - failures}/{len(verdicts)} case verdicts pass. {len(issues)} file-level errors. {args.report}")
    return int(bool(failures or issues))


if __name__ == "__main__":
    raise SystemExit(main())
