"""Additional arithmetic tools selected from the natural-language request."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from planning import Candidate, guard

Row = dict[str, Any]


def _selected(candidates: list[Candidate], plan: Row) -> list[Candidate]:
    keys = {(row["ad_variant_id"], row["scope"]["scope_id"]) for row in plan["allocations"]}
    return [c for c in candidates if c.key in keys]


def _funnel(request: Row, evidence: Row, candidates: list[Candidate], chosen: list[Candidate]) -> tuple[list[str], list[Row]]:
    latest: dict[tuple[str, str], Row] = {}
    for row in sorted(evidence["outcomes"], key=lambda row: row["reported_on"]):
        if row["stage"] == "funnel":
            latest[row["delivery_id"], row["event"]] = row
    notes, refs = [], []
    q = request["question"].lower()
    for candidate in chosen or [c for c in candidates if c.outcomes][:1]:
        ids = {d["delivery_id"] for d in candidate.deliveries}
        steps: dict[str, list[Row]] = defaultdict(list)
        for (delivery_id, event), row in latest.items():
            if delivery_id in ids and row["count"] is not None:
                steps[event].append(row)
        steps = {event: rows for event, rows in steps.items() if len(rows) == len(ids)}
        if not steps or candidate.primary_status != "confirmed":
            continue
        event = max(steps, key=lambda e: (
            sum(word in q for word in re.findall(r"[a-z]+", e) if len(word) > 3),
            sum(row["count"] for row in steps[e]),
        ))
        rows = steps[event]
        starts = sum(row["count"] for row in rows)
        cost = f", or {100 / candidate.cost_per_outcome:.2f} per $100" if candidate.cost_per_outcome else ""
        notes.append(
            f"{candidate.ad_id} in {candidate.region} recorded {starts} {event.replace('_', ' ')} "
            f"and {candidate.outcomes} qualifying outcomes{cost}."
        )
        if starts and candidate.outcomes is not None and candidate.outcomes <= starts and "share" in q:
            notes.append(f"The qualifying count equals {100 * candidate.outcomes / starts:.2f}% of that funnel count.")
        refs.extend({"source_id": row["report_id"], "detail": f"Observed {event} count for {row['delivery_id']}."}
                    for row in rows)
    return notes[:4], refs


def _threshold(request: Row, candidates: list[Candidate], chosen: list[Candidate]) -> list[str]:
    result = []
    limit = float(request["secondary_limit_pct"])
    metric = request["secondary_metric"].replace("_", " ")
    cap = request["secondary_operator"] in ("<=", "<")
    failing = sorted((c for c in candidates if c.scope["eligible"] and c.secondary_meets_limit is False
                      and c.outcomes is not None), key=lambda c: c.outcomes, reverse=True)
    for c in (chosen + failing[:1])[:3]:
        n, d = c.secondary_numerator, c.secondary_denominator
        if n is None or not d:
            continue
        observed = n / d * 100
        margin = limit - observed if cap else observed - limit
        moved = n + 1 if cap else n - 1
        after_change = (
            f" One {'more event' if cap else 'fewer success'} in the same cohort gives "
            f"{moved}/{d} ({moved / d:.2%}), which {'passes' if guard(request, moved, d) else 'fails'}."
        ) if 0 <= moved <= d else ""
        result.append(
            f"{c.ad_id} in {c.region}: {metric} {n}/{d} ({observed:.2f}%), "
            f"{abs(margin):.2f} percentage points {'inside' if margin >= 0 else 'outside'} "
            f"the {limit:g}% {'cap' if cap else 'floor'}.{after_change}"
        )
    return result


def _reporting(request: Row, candidates: list[Candidate], chosen: list[Candidate]) -> list[str]:
    result = []
    unresolved = [c for c in candidates if c.scope["eligible"] and c.available_cents != 0
                  and (c.primary_status != "confirmed" or c.secondary_status != "confirmed")]
    unresolved.sort(key=lambda c: (c.cost_per_outcome is None, c.cost_per_outcome or 0))
    for candidate in unresolved[:2]:
        pending = [row["settles_on"] for row in candidate.outcome_reports + candidate.secondary_reports
                   if row.get("settles_on")]
        deadline = request["decision_deadline"]
        timing = ""
        if pending:
            due = max(pending)
            timing = f" Its published estimate is {due}, {'after' if due > deadline else 'by'} the {deadline} decision deadline."
        same_scope = next((c for c in chosen if c.scope_id == candidate.scope_id), None)
        comparison = ""
        if candidate.cost_per_outcome and candidate.primary_status == "confirmed":
            comparison = f" Its observed cost is ${candidate.cost_per_outcome:.2f} per qualifying result"
            if same_scope and same_scope.cost_per_outcome:
                comparison += f" versus ${same_scope.cost_per_outcome:.2f} for {same_scope.ad_id}"
            comparison += "."
        result.append(f"{candidate.ad_id} in {candidate.region} has {candidate.primary_status} primary "
                      f"and {candidate.secondary_status} secondary evidence.{timing}{comparison}")
    return result


def _portfolio(request: Row, chosen: list[Candidate], plan: Row) -> list[str]:
    notes = []
    mature = [c for c in chosen if c.primary_status == "confirmed" and c.outcomes is not None]
    values = sum(c.outcomes for c in mature)
    spend = sum(c.spend_usd for c in mature)
    if len(mature) > 1 and spend > 0 and values > 0:
        notes.append(f"Across funded historical placements, {values} qualifying outcomes on "
                     f"${spend:g} equal ${spend / values:.2f} per qualifying outcome.")
        if all(c.secondary_numerator is not None and c.secondary_denominator for c in mature):
            windows = {row["window_days"] for c in mature for row in c.secondary_reports}
            if len(windows) == 1:
                n = sum(c.secondary_numerator for c in mature)
                d = sum(c.secondary_denominator for c in mature)
                notes.append(f"The matching review windows contain {n}/{d} ({n/d:.2%}) in total.")
    for c in chosen:
        spend_scope = sum(a["allocation_usd"] for a in plan["allocations"] if a["scope"]["scope_id"] == c.scope_id)
        allocated = next(a["allocation_usd"] for a in plan["allocations"]
                         if (a["ad_variant_id"], a["scope"]["scope_id"]) == c.key)
        caps = [cap for cap in (
            None if c.scope_cap is None else c.scope_cap - spend_scope,
            None if c.available_cents is None else c.available_cents / 100 - allocated,
        ) if cap is not None]
        if caps and min(caps) > 0:
            notes.append(f"{c.ad_id} in {c.region} has ${min(caps):.2f} remaining under its placement and market limits.")
    return notes[:4]


def diagnose(route: str, request: Row, evidence: Row, candidates: list[Candidate], plan: Row) -> Row:
    chosen = _selected(candidates, plan)
    route_notes: list[str] = []
    refs: list[Row] = []
    if route == "funnel":
        route_notes, refs = _funnel(request, evidence, candidates, chosen)
    if route == "threshold":
        route_notes = _threshold(request, candidates, chosen)
    if route == "reporting":
        route_notes = _reporting(request, candidates, chosen)
    if route == "portfolio":
        route_notes = _portfolio(request, chosen, plan)
    return {"route": route, "notes": route_notes, "evidence_refs": refs}
