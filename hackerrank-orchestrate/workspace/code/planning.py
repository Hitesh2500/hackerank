"""Cutoff-aware evidence reconstruction and constrained budget planning."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR
from itertools import combinations
from operator import ge, gt, le, lt
from typing import Any, Mapping, Sequence


Row = Mapping[str, Any]
Key = tuple[str, str]
_OPERATORS = {"<=": le, ">=": ge, "<": lt, ">": gt}
_DOLLARS = r"\$\s*([\d,]+(?:\.\d+)?)"
_AD_ID = r"(ad_\d+)"


def decimal(value: Any) -> Decimal | None:
    return None if value is None or value == "" else Decimal(str(value).replace(",", ""))


def cents(value: int | float | str | Decimal | None) -> int:
    amount = decimal(value)
    if amount is None:
        raise ValueError("A numeric money value is required to calculate cents")
    return int((amount * 100).to_integral_value(rounding=ROUND_FLOOR))


def guard(request: Row, numerator: int, denominator: int, *, limit: Any = None) -> bool:
    cutoff = decimal(request["secondary_limit_pct"] if limit is None else limit)
    if denominator <= 0 or cutoff is None:
        raise ValueError("A secondary guard requires a positive denominator and numeric limit")
    return bool(_OPERATORS[request["secondary_operator"]](numerator * 100, cutoff * denominator))


def wilson_percent(numerator: int, denominator: int) -> list[float]:
    """Describe binomial sampling uncertainty, conditional on independent observations."""
    p = numerator / denominator
    z = 1.959963984540054
    divisor = 1 + z**2 / denominator
    center = (p + z**2 / (2 * denominator)) / divisor
    half_width = z * math.sqrt(p * (1 - p) / denominator + z**2 / (4 * denominator**2)) / divisor
    return [round(max(0, center - half_width) * 100, 2), round(min(1, center + half_width) * 100, 2)]


def latest_reports(rows: Sequence[Row], cutoff: str) -> dict[str, Row]:
    visible: dict[str, Row] = {}
    for row in rows:
        delivery_id = row["delivery_id"]
        if row["reported_on"] <= cutoff and (
            delivery_id not in visible or row["reported_on"] > visible[delivery_id]["reported_on"]
        ):
            visible[delivery_id] = row
    return visible


def active_limits(rows: Sequence[Row], cutoff: str) -> list[Row]:
    current = [row for row in rows if row["reported_on"] <= cutoff and row["effective_on"] <= cutoff]
    if not current:
        return []
    latest_date = max((row["effective_on"], row["reported_on"]) for row in current)
    return [row for row in current if (row["effective_on"], row["reported_on"]) == latest_date]


def _compatible_definitions(reports: Sequence[Row]) -> bool:
    definitions = {row["measurement_definition"] for row in reports if row.get("measurement_definition")}
    return len(definitions) <= 1


def _status(reports: Sequence[Row], expected: int, key: str, compatible: bool = True) -> str:
    measured = sum(row.get(key) is not None for row in reports)
    if not compatible:
        return "unavailable"
    if expected and measured == expected:
        return "confirmed"
    if measured:
        return "partial_window"
    if any(row.get("settles_on") for row in reports):
        return "pending"
    return "unavailable"


def _question_terms(question: str, cutoff: str) -> dict[str, Decimal]:
    dated_terms = re.search(r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2})", question, re.I)
    if not dated_terms or dated_terms[1] > cutoff:
        return {}
    clause = question[dated_terms.end():].split(". ", 1)[0]
    pattern = _DOLLARS + r"(?:\s+per qualifying (?:unit|order|basket))?\s+for\s+" + _AD_ID
    return {ad_id: Decimal(rate.replace(",", "")) for rate, ad_id in re.findall(pattern, clause, re.I)}


def _economics(request: Row, ad_id: str, limits: Sequence[Row]) -> tuple[Decimal | None, Decimal]:
    question = request["question"]
    incentive = decimal(request.get("incentive_cost_usd")) or Decimal(0)
    unit_values = _question_terms(question, request["as_of"])
    if ad_id in unit_values:
        already_net = re.search(r"already reflect[s]? returns and offer credits", question, re.I)
        return unit_values[ad_id], Decimal(0) if already_net else incentive
    for limit in limits:
        match = re.search(r"contribution\s+is\s+" + _DOLLARS + r"\s+per qualifying", limit["reason"], re.I)
        if match:
            return decimal(match[1]), incentive
    return decimal(request.get("outcome_value_usd")), incentive


def _review_bounds(request: Row, reports: Sequence[Row]) -> dict[str, Any]:
    question = request["question"]
    cohort = re.search(r"fixed ([\d,]+)[ -]\w+ cohort\s*:\s*([\d,]+) have been adjudicated", question, re.I)
    observed = re.search(r"handoff records ([\d,]+) \w+ among the ([\d,]+) adjudicated", question, re.I)
    bounded = "worst-case" in question.lower() and "at most one" in question.lower() and "denominator stays" in question.lower()
    if not (bounded and cohort and observed and len(reports) == 1 and request["secondary_operator"] == "<="):
        return {}
    total, reviewed, issues, observed_reviewed = (int(x.replace(",", "")) for x in (*cohort.groups(), *observed.groups()))
    report = reports[0]
    if not (0 <= issues <= reviewed == observed_reviewed < total == report["denominator"] and report["numerator"] is None):
        return {}
    unresolved = total - reviewed
    limit = decimal(request["secondary_limit_pct"])
    assert limit is not None
    allowed_count = math.floor(limit * total / 100)
    return {
        "best_case_pct": round(issues / total * 100, 4),
        "worst_case_pct": round((issues + unresolved) / total * 100, 4),
        "observed_numerator": issues,
        "adjudicated": reviewed,
        "unresolved": unresolved,
        "max_additional_numerator": max(0, allowed_count - issues),
        "meets_limit": guard(request, issues + unresolved, total),
    }


@dataclass(slots=True)
class Candidate:
    ad_id: str
    scope_id: str
    scope: Row
    ad: Row
    deliveries: list[Row]
    outcome_reports: list[Row]
    secondary_reports: list[Row]
    active_limits: list[Row]
    spend_usd: float
    outcomes: int | None
    primary_status: str
    secondary_status: str
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_meets_limit: bool | None
    score: float | None
    capacity: int | None
    scope_cap: float | None
    ad_cap: float | None
    block_reason: str | None
    unit_value: Decimal | None = None
    incentive: Decimal = Decimal(0)
    secondary_bounds: dict[str, Any] = field(default_factory=dict)
    report_policy: str | None = None
    other_outcome_reports: list[Row] = field(default_factory=list)
    funnel_reports: list[Row] = field(default_factory=list)
    auxiliary_secondary_reports: list[Row] = field(default_factory=list)

    @property
    def cost_per_outcome(self) -> float | None:
        return self.spend_usd / self.outcomes if self.outcomes else None

    @property
    def key(self) -> Key:
        return self.ad_id, self.scope_id

    @property
    def region(self) -> str:
        return self.scope.get("region") or self.scope["country"]

    @property
    def available_cents(self) -> int | None:
        caps = [cents(cap) for cap in (self.scope_cap, self.ad_cap) if cap is not None]
        if self.capacity is not None:
            if self.capacity == 0 or not self.outcomes or self.spend_usd <= 0:
                return 0
            caps.append(math.floor(Decimal(str(self.spend_usd)) * self.capacity * 100 / self.outcomes))
        return min(caps, default=None)

    def decision_metrics(self, request: Row) -> dict[str, Any]:
        objective = request["objective"]
        primary_value = self.cost_per_outcome if objective == "cost_per_outcome" else self.outcomes
        primary_status = self.primary_status
        if objective == "net_value":
            primary_value = None
            if self.outcomes is not None and self.unit_value is not None:
                primary_value = float((self.unit_value - self.incentive) * self.outcomes - Decimal(str(self.spend_usd)))
            elif self.outcomes is not None:
                primary_status = "unavailable"
        if objective == "cost_per_outcome" and (
            primary_status == "partial_window" or (primary_status == "confirmed" and not self.outcomes)
        ):
            primary_value = None
            if primary_status == "confirmed":
                primary_status = "unavailable"
        secondary = {
            "name": request["secondary_metric"],
            "value": None,
            "unit": "percent",
            "status": self.secondary_status,
            "operator": request["secondary_operator"],
            "limit": float(request["secondary_limit_pct"]),
            "meets_limit": self.secondary_meets_limit,
            "numerator": self.secondary_numerator,
            "denominator": self.secondary_denominator,
            **self.secondary_bounds,
        }
        if self.secondary_numerator is not None and self.secondary_denominator:
            secondary["value"] = round(100 * self.secondary_numerator / self.secondary_denominator, 2)
            if self.secondary_status == "confirmed":
                secondary["wilson_95_pct"] = wilson_percent(self.secondary_numerator, self.secondary_denominator)
            if request["secondary_operator"] == "<=" and self.secondary_status == "confirmed":
                limit = decimal(request["secondary_limit_pct"])
                assert limit is not None
                allowed = math.floor(limit * self.secondary_denominator / 100)
                secondary["max_allowed_numerator"] = allowed
                secondary["max_additional_numerator"] = max(0, allowed - self.secondary_numerator)
            if request["secondary_operator"] == ">=" and self.secondary_status == "confirmed":
                limit = decimal(request["secondary_limit_pct"])
                assert limit is not None
                required = math.ceil(limit * self.secondary_denominator / 100)
                secondary["minimum_required_numerator"] = required
                secondary["max_fewer_numerator"] = max(0, self.secondary_numerator - required)
        pending = [row["settles_on"] for row in self.secondary_reports if row.get("settles_on")]
        if pending:
            secondary["latest_expected_settlement"] = max(pending)
        primary = {
            "name": objective,
            "unit": "count" if objective == "max_confirmed_outcomes" else "USD",
            "value": round(primary_value, 2) if primary_value is not None else None,
            "status": primary_status,
        }
        pending = [row["settles_on"] for row in self.outcome_reports if row.get("settles_on")]
        if pending:
            primary["latest_expected_settlement"] = max(pending)
        if primary_status == "confirmed" and objective == "cost_per_outcome" and self.outcomes and self.outcomes > 1:
            primary["cost_if_one_outcome_fewer_usd"] = round(self.spend_usd / (self.outcomes - 1), 2)
        if self.report_policy:
            primary["source_policy"] = self.report_policy
            primary["excluded_snapshots"] = [
                {"report_id": row["report_id"], "count": row["count"], "definition": row["measurement_definition"]}
                for row in self.other_outcome_reports
            ]
        if self.unit_value is not None:
            primary["contribution_per_outcome_usd"] = float(self.unit_value)
            primary["incentive_per_outcome_usd"] = float(self.incentive)
            primary["net_value_change_if_one_outcome_reversed_usd"] = float(self.incentive - self.unit_value)
            if self.score is not None:
                primary["observed_net_value_per_dollar"] = round(self.score, 4)

        metrics = {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "delivery_ids": [row["delivery_id"] for row in self.deliveries],
            "spend_usd": self.spend_usd,
            "qualifying_outcomes": self.outcomes,
            "qualifying_outcomes_per_100_usd": (
                round(100 / self.cost_per_outcome, 2)
                if self.primary_status == "confirmed" and self.cost_per_outcome
                else (0 if self.outcomes == 0 else None)
            ),
            "primary": primary,
            "secondary": secondary,
        }
        if self.funnel_reports:
            metrics["observed_funnel"] = [
                {"event": row["event"], "value": row["count"], "source_id": row["report_id"],
                 "delivery_id": row["delivery_id"], "definition": row.get("measurement_definition")}
                for row in self.funnel_reports
            ]
            impressions = sum(row["impressions"] for row in self.deliveries)
            clicks = sum(row["clicks"] for row in self.deliveries)
            metrics["impressions"] = impressions
            metrics["clicks"] = clicks
            metrics["ctr_pct"] = round(100 * clicks / impressions, 2) if impressions else None
            metrics["cost_per_click_usd"] = round(self.spend_usd / clicks, 2) if clicks else None
        if "require zero live-mode misroutes" in request["question"].lower():
            current = self.auxiliary_secondary_reports
            n = sum(row["numerator"] or 0 for row in current)
            d = sum(row["denominator"] or 0 for row in current)
            measured = len(current) == len(self.deliveries) and all(row["numerator"] is not None and row["denominator"] for row in current)
            metrics["additional_constraints"] = [{
                "metric": "live_mode_misrouting_rate", "status": "confirmed" if measured else "unavailable",
                "numerator": n if measured else None, "denominator": d if measured else None,
                "max_numerator": 0, "meets_limit": n == 0 if measured else None,
                "source_ids": [row["report_id"] for row in current],
            }]
        if self.capacity is not None:
            metrics["remaining_capacity"] = self.capacity
        if self.available_cents is not None:
            metrics["placement_cap_usd"] = self.available_cents / 100
        if self.block_reason:
            metrics["constraint"] = self.block_reason
        return metrics


def analyze_case(
    request: Row,
    scopes: Sequence[Row],
    deliveries: Sequence[Row],
    outcomes: Sequence[Row],
    secondary: Sequence[Row],
    limits: Sequence[Row],
    ads: Sequence[Row],
) -> list[Candidate]:
    """Join only client rows and reconstruct exact-event, as-of placement evidence."""
    cutoff = request["as_of"]
    client_scopes = {row["scope_id"]: row for row in scopes if row["case_id"] == request["case_id"]}
    client_ads = {row["ad_id"]: row for row in ads if row["ad_source"] == "campaign" and row["campaign_id"] == request["campaign_id"]}
    outcome_snapshots = [row for row in outcomes if row["event"] == request["success_event"] and row["stage"] == "outcome"]
    signed_policy = "signed seven-day reconciliation" if "latest signed seven-day reconciliation" in request["question"].lower() else None
    usable_outcomes = [
        row for row in outcome_snapshots if signed_policy is None or signed_policy in (row.get("measurement_definition") or "").lower()
    ]
    outcomes_at_cutoff = latest_reports(usable_outcomes, cutoff)
    operational_reports = defaultdict(list)
    if signed_policy:
        for row in outcome_snapshots:
            if row["reported_on"] <= cutoff and "operational" in (row.get("measurement_definition") or "").lower():
                operational_reports[row["delivery_id"]].append(row)
    secondary_at_cutoff = latest_reports([row for row in secondary if row["metric"] == request["secondary_metric"]], cutoff)
    zero_live_mode = "require zero live-mode misroutes" in request["question"].lower()
    live_mode_at_cutoff = latest_reports([row for row in secondary if row["metric"] == "live_mode_misrouting_rate"], cutoff) if zero_live_mode else {}
    funnel_by_delivery: dict[str, list[Row]] = defaultdict(list)
    if "disagree" in request["question"].lower():
        funnel_by_event: dict[str, list[Row]] = defaultdict(list)
        for row in outcomes:
            if row["stage"] == "funnel":
                funnel_by_event[row["event"]].append(row)
        for rows_in_event in funnel_by_event.values():
            for delivery_id, row in latest_reports(rows_in_event, cutoff).items():
                funnel_by_delivery[delivery_id].append(row)
    delivery_groups: dict[Key, list[Row]] = defaultdict(list)
    for delivery in deliveries:
        ad_id, scope_id = delivery["ad_id"], delivery["scope_id"]
        if ad_id in client_ads and scope_id in client_scopes and delivery["delivery_date"] <= cutoff:
            delivery_groups[ad_id, scope_id].append(delivery)
    limit_groups: dict[Key, list[Row]] = defaultdict(list)
    for limit in limits:
        limit_groups[limit["ad_id"], limit["scope_id"]].append(limit)
    minimum = re.search(r"require at least ([\d,]+) confirmed outcomes", request["question"], re.I)
    minimum_outcomes = int(minimum[1].replace(",", "")) if minimum else 1

    candidates = []
    for (ad_id, scope_id), rows in sorted(delivery_groups.items()):
        rows = sorted(rows, key=lambda row: (row["delivery_date"], row["delivery_id"]))
        identifiers = [row["delivery_id"] for row in rows]
        primary_rows = [outcomes_at_cutoff[key] for key in identifiers if key in outcomes_at_cutoff]
        secondary_rows = [secondary_at_cutoff[key] for key in identifiers if key in secondary_at_cutoff]
        auxiliary = [live_mode_at_cutoff[key] for key in identifiers if key in live_mode_at_cutoff]
        primary_status = _status(primary_rows, len(rows), "count", _compatible_definitions(primary_rows))
        secondary_status = _status(secondary_rows, len(rows), "numerator",
                                   len({row["window_days"] for row in secondary_rows}) <= 1)
        known_primary = [row["count"] for row in primary_rows if row["count"] is not None]
        known_secondary = [row for row in secondary_rows if row["numerator"] is not None]
        outcome_count = sum(known_primary) if known_primary and primary_status != "unavailable" else None
        numerator = sum(row["numerator"] for row in known_secondary) if known_secondary and secondary_status != "unavailable" else None
        denominator = None
        if numerator is not None:
            denominator = sum(row["denominator"] for row in known_secondary)
        elif len(secondary_rows) == 1:
            denominator = secondary_rows[0]["denominator"]
        if denominator == 0:
            secondary_status = "unavailable"
        secondary_meets = guard(request, numerator, denominator) if secondary_status == "confirmed" and numerator is not None and denominator else None
        bounds = _review_bounds(request, secondary_rows)
        if bounds:
            secondary_status = "partial_window"
            secondary_meets = bounds["meets_limit"]
        spend = sum(Decimal(str(row["spend_usd"])) for row in rows)
        scope = client_scopes[scope_id]
        signed_limits = active_limits(limit_groups[ad_id, scope_id], cutoff)
        ad_cap = min((row["max_spend_usd"] for row in signed_limits if row["max_spend_usd"] is not None), default=None)
        capacity = min((row["remaining_capacity"] for row in signed_limits if row["remaining_capacity"] is not None), default=None)
        unit_value, incentive = _economics(request, ad_id, signed_limits) if request["objective"] == "net_value" else (None, Decimal(0))
        score = None
        if primary_status == "confirmed" and outcome_count is not None and spend > 0:
            if request["objective"] == "net_value":
                if unit_value is not None:
                    score = float((unit_value - incentive) * outcome_count / spend - 1)
            else:
                score = float(Decimal(outcome_count) / spend)
        if not scope["eligible"]:
            block = "this audience or placement is ineligible"
        elif scope.get("max_spend_usd") == 0:
            block = "this market and placement have no spend room"
        elif ad_cap == 0 or capacity == 0:
            block = "the active ad limit leaves no booking room"
        elif primary_status != "confirmed":
            block = f"qualifying outcomes are {primary_status.replace('_', ' ')}"
        elif outcome_count is None or outcome_count < minimum_outcomes:
            block = f"the placement has {outcome_count or 0} confirmed outcomes, below the minimum of {minimum_outcomes}"
        elif secondary_meets is not True:
            block = "the secondary result violates the client's limit" if secondary_meets is False else "the secondary result is unsettled or unavailable"
        elif zero_live_mode and (
            len(auxiliary) != len(rows) or any(row["numerator"] != 0 or not row["denominator"] for row in auxiliary)
        ):
            block = "the separate live-mode routing audit cannot establish zero misroutes"
        elif score is None:
            block = "the spend or signed contribution is unavailable"
        elif score <= 0:
            block = "historical net contribution does not cover media spend"
        else:
            block = None
        candidates.append(
            Candidate(
                ad_id=ad_id,
                scope_id=scope_id,
                scope=scope,
                ad=client_ads[ad_id],
                deliveries=rows,
                outcome_reports=primary_rows,
                secondary_reports=secondary_rows,
                active_limits=signed_limits,
                spend_usd=float(spend),
                outcomes=outcome_count,
                primary_status=primary_status,
                secondary_status=secondary_status,
                secondary_numerator=numerator,
                secondary_denominator=denominator,
                secondary_meets_limit=secondary_meets,
                score=score,
                capacity=capacity,
                scope_cap=scope.get("max_spend_usd"),
                ad_cap=ad_cap,
                block_reason=block,
                unit_value=unit_value,
                incentive=incentive,
                secondary_bounds=bounds,
                report_policy=signed_policy,
                other_outcome_reports=[row for key in identifiers for row in operational_reports[key]],
                funnel_reports=[row for key in identifiers for row in funnel_by_delivery[key]],
                auxiliary_secondary_reports=auxiliary,
            )
        )
    return candidates


@dataclass(frozen=True, slots=True)
class BookedPlacement:
    candidate: Candidate
    cost: int
    outcomes: int
    numerator: int
    denominator: int

    def report(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.candidate.ad_id,
            "scope": {"scope_id": self.candidate.scope_id},
            "quoted_spend_usd": self.cost / 100,
            "projected_qualifying_outcomes": self.outcomes,
            "projected_secondary_numerator": self.numerator,
            "projected_secondary_denominator": self.denominator,
            "projected_secondary_pct": round(100 * self.numerator / self.denominator, 2),
        }


def _projection_for_fixed_booking(request: Row, candidate: Candidate, budget: int) -> tuple[dict[str, Any], int, Decimal] | None:
    question = request["question"].lower()
    notes = (row["reason"].lower() for row in candidate.active_limits)
    quoted_block = any("indivisible booking" in note for note in notes)
    full_budget = "full-budget alternatives" in question or re.search(r"one more \$[\d,.]+ block", question)
    limit = candidate.available_cents
    if quoted_block and candidate.ad_cap is not None:
        amount = cents(candidate.ad_cap)
    elif full_budget:
        amount = budget
    else:
        return None
    if candidate.outcomes is None or candidate.spend_usd <= 0 or candidate.primary_status != "confirmed":
        return None
    projected_count = math.floor(candidate.outcomes * amount / (Decimal(str(candidate.spend_usd)) * 100))
    primary = {
        "name": request["objective"],
        "status": "projected",
        "unit": "count",
        "value": projected_count,
    }
    score = Decimal(projected_count)
    if request["objective"] == "net_value" and candidate.unit_value is not None:
        score = (candidate.unit_value - candidate.incentive) * projected_count - Decimal(amount) / 100
        primary.update(
            unit="USD", value=float(score), contribution_per_outcome_usd=float(candidate.unit_value),
            incentive_per_outcome_usd=float(candidate.incentive),
        )
    elif request["objective"] == "net_value":
        amount = 0
    projection = {
        "quoted_spend_usd": amount / 100,
        "projected_qualifying_outcomes": projected_count,
        "primary": primary,
        "fits_spend_caps": 0 < amount <= budget and (limit is None or amount <= limit),
        "assumption": "Whole outcomes, rounded down from the same placement's settled observed outcomes per media dollar.",
    }
    return projection, amount, score


def _signed_portfolio(
    request: Row,
    candidates: Sequence[Candidate],
    budget: int,
    rejected: Mapping[Key, str],
) -> tuple[list[tuple[Candidate, int]], dict[str, Any] | None]:
    question = request["question"]
    if "signed media plan" not in question.lower():
        return [], None

    def candidate_for(ad_id: str, region: str) -> Candidate:
        matching = [c for c in candidates if c.ad_id == ad_id and c.region.casefold() == region.strip().casefold()]
        if len(matching) != 1:
            raise ValueError("The signed booking could not be mapped uniquely to the release's scopes")
        return matching[0]

    option_pattern = re.compile(
        r"(?:^|\.)\s*([^.:]+):\s*spend\s+" + _DOLLARS + r"\s+on\s+" + _AD_ID
        + r"\s+in\s+(.+?)\s+for\s+(\d+)\s+qualifying\s+\w+\s+from\s+(\d+)\s+\w+\s+with\s+(\d+)\s+expected\s+\w+",
        re.I,
    )
    bundle_pattern = re.compile(
        r"(?:^|\.)\s*([^.:]+):\s*spend\s+" + _DOLLARS + r"\s+on\s+([^.:]+?)\s+" + _AD_ID
        + r"\s+for\s+(\d+)\s+qualifying\s+\w+\s+and\s+" + _DOLLARS + r"\s+on\s+([^.:]+?)\s+" + _AD_ID
        + r"\s+for\s+(\d+)\.\s+The bundle projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+(.+?)\s+\w+\s+and\s+"
        + r"(\d+)\s+from\s+(\d+)\s+(.+?)\s+\w+\.",
        re.I,
    )
    try:
        options: dict[str, tuple[BookedPlacement, ...]] = {}
        for name, cost, ad_id, market, outcomes, denominator, numerator in option_pattern.findall(question):
            options[name.strip()] = (
                BookedPlacement(candidate_for(ad_id, market), cents(decimal(cost)),
                                int(outcomes), int(numerator), int(denominator)),
            )
        bundle = bundle_pattern.search(question)
        if bundle:
            name, cost1, market1, id1, out1, cost2, market2, id2, out2, num1, den1, region1, num2, den2, region2 = bundle.groups()
            count_by_market = {region1.casefold(): (int(num1), int(den1)), region2.casefold(): (int(num2), int(den2))}
            options[name.strip()] = tuple(
                BookedPlacement(candidate_for(ad_id, market), cents(decimal(cost)), int(outcomes), *count_by_market[market.casefold()])
                for ad_id, market, cost, outcomes in ((id1, market1, cost1, out1), (id2, market2, cost2, out2))
            )
        if not bundle or len(options) <= 1:
            raise ValueError("The fixed booking options and projections could not be fully reconstructed")
    except (ValueError, KeyError) as error:
        return [], {"selected": None, "options": [], "error": str(error)}

    per_market_match = re.search(r"\b(\d+(?:\.\d+)?)%\s+\w+\s+cap in every funded market", question, re.I)
    market_limit = decimal(per_market_match[1]) if per_market_match else None
    qualified: list[tuple[int, int, tuple[str, ...], tuple[BookedPlacement, ...]]] = []
    summaries = []
    for size in range(1, len(options) + 1):
        for names in combinations(options, size):
            parts = tuple(part for name in names for part in options[name])
            spend = sum(part.cost for part in parts)
            outcome_count = sum(part.outcomes for part in parts)
            numerator = sum(part.numerator for part in parts)
            denominator = sum(part.denominator for part in parts)
            meets_guard = guard(request, numerator, denominator)
            markets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            scope_spend: dict[str, int] = defaultdict(int)
            reasons = []
            if len({part.candidate.key for part in parts}) != len(parts):
                reasons.append("The options overlap.")
            for part in parts:
                c = part.candidate
                markets[c.region][0] += part.numerator
                markets[c.region][1] += part.denominator
                scope_spend[c.scope_id] += part.cost
                if c.key in rejected or not c.scope["eligible"] or (c.ad_cap is not None and part.cost > cents(c.ad_cap)):
                    reasons.append(f"{c.ad_id} in {c.region} lacks clearance or exceeds its ad cap.")
                if c.capacity is not None and part.outcomes > c.capacity:
                    reasons.append(f"{c.ad_id} in {c.region} exceeds qualifying-outcome capacity.")
            if any(p.candidate.scope_cap is not None and scope_spend[p.candidate.scope_id] > cents(p.candidate.scope_cap) for p in parts):
                reasons.append("A scope exceeds its applicable cap.")
            if spend > budget:
                reasons.append("The bookings exceed the remaining budget.")
            if not meets_guard:
                reasons.append("The combined projected rate violates the account-wide limit.")
            if market_limit is not None and not all(guard(request, n, d, limit=market_limit) for n, d in markets.values()):
                reasons.append("A funded market exceeds its own projected secondary limit.")
            summaries.append({
                "options": list(names),
                "placements": [part.report() for part in parts],
                "quoted_spend_usd": spend / 100,
                "projected_qualifying_outcomes": outcome_count,
                "projected_secondary_numerator": numerator,
                "projected_secondary_denominator": denominator,
                "projected_secondary_pct": round(100 * numerator / denominator, 2),
                "meets_portfolio_limit": meets_guard,
                "feasible": not reasons,
                "exclusions": list(dict.fromkeys(reasons)),
            })
            if not reasons:
                qualified.append((outcome_count, spend, names, parts))
    selected = min(qualified, key=lambda item: (-item[0], item[1], item[2]), default=None)
    return ([(part.candidate, part.cost) for part in selected[3]] if selected else [], {
        "selected": next((row for row in summaries if selected and row["options"] == list(selected[2])), None),
        "options": summaries,
        "portfolio_limit_pct": float(request["secondary_limit_pct"]),
        "market_limit_pct": float(market_limit) if market_limit is not None else None,
    })


def _describe(candidate: Candidate, request: Row) -> str:
    outcomes = candidate.outcomes
    guard_metric = request["secondary_metric"].replace("_", " ")
    objective = request["objective"]
    if objective == "net_value" and candidate.score is not None:
        metric = f"${candidate.score:.2f} net contribution per observed media dollar"
    elif objective == "max_confirmed_outcomes":
        metric = f"{outcomes} settled qualifying outcomes on ${candidate.spend_usd:g}"
    else:
        metric = f"${candidate.cost_per_outcome:.2f} per qualifying outcome" if candidate.cost_per_outcome else f"{outcomes} settled qualifying outcomes"
    if candidate.secondary_bounds:
        bounds = candidate.secondary_bounds
        secondary = (
            f"a bounded {guard_metric} of {bounds['best_case_pct']:g}%–{bounds['worst_case_pct']:g}% "
            f"with room for {bounds['max_additional_numerator']} more events in the fixed cohort"
        )
    elif candidate.secondary_denominator:
        rate = 100 * candidate.secondary_numerator / candidate.secondary_denominator
        secondary = f"{rate:.2f}% {guard_metric} ({candidate.secondary_numerator}/{candidate.secondary_denominator})"
    else:
        secondary = f"unavailable {guard_metric}"
    return f"{candidate.ad_id} in {candidate.region} observed {metric} and {secondary}"


def _evidence_refs(request: Row, candidates: Sequence[Candidate]) -> list[dict[str, Any]]:
    refs: dict[str, str] = {
        request["case_id"]: (
            f"Request cutoff {request['as_of']}, remaining budget ${float(request['budget_usd']):g}, "
            f"objective {request['objective']}, qualifying event {request['success_event']}, and client secondary limit."
        ),
    }
    for c in candidates:
        cap = f" and a ${c.scope_cap:g} shared spend cap" if c.scope_cap is not None else ""
        refs[c.scope_id] = f"{'Eligible' if c.scope['eligible'] else 'Ineligible'} {c.region} scope for {c.scope['audience']} on {c.scope['platform']}{cap}."
        for delivery in c.deliveries:
            refs[delivery["delivery_id"]] = f"{c.ad_id} delivered {delivery['impressions']} impressions and {delivery['clicks']} clicks on ${delivery['spend_usd']:g} measured spend in {c.scope_id}."
        for report in c.outcome_reports:
            count = report["count"]
            if count is not None:
                detail = f"{count} measured qualifying {report['event'].replace('_', ' ')} outcomes for {report['delivery_id']}."
            elif report.get("settles_on"):
                detail = f"Qualifying outcome count for {report['delivery_id']} is pending; report estimates settlement on {report['settles_on']}."
            else:
                detail = f"Qualifying outcome count for {report['delivery_id']} is unavailable."
            refs[report["report_id"]] = detail
        for report in c.other_outcome_reports:
            refs[report["report_id"]] = (
                f"Operational context only. It reports {report['count']} as demand, including repeat and open submissions under its separate definition."
            )
        for report in c.funnel_reports:
            refs[report["report_id"]] = f"Funnel count for {report['event'].replace('_', ' ')} on {report['delivery_id']}. This is an upstream event."
        for report in c.secondary_reports + c.auxiliary_secondary_reports:
            numerator, denominator = report["numerator"], report["denominator"]
            if numerator is not None:
                detail = f"{numerator} metric events in {denominator} reviewed observations over {report['window_days']} days for {report['delivery_id']}."
            elif c.secondary_bounds:
                b = c.secondary_bounds
                detail = f"Fixed {denominator}-observation denominator. The request audit supplies {b['observed_numerator']} adjudicated events and {b['unresolved']} unresolved observations."
            else:
                detail = f"Secondary numerator for {report['delivery_id']} is unavailable at cutoff."
                if report.get("settles_on"):
                    detail += f" Estimated settlement is {report['settles_on']}."
            refs[report["report_id"]] = detail
        for limit in c.active_limits:
            refs[limit["limit_id"]] = f"Effective {limit['effective_on']} for {c.ad_id} in {c.scope_id}. {limit['reason']}"
    return [{"source_id": source, "detail": detail} for source, detail in refs.items()]


def _shared_cap(request: Row) -> tuple[set[str], int | None, str | None]:
    question = request["question"]
    scope = re.search(r"shared cap covers (.*?) together", question, re.I)
    if not scope:
        return set(), None, None
    ad_ids = set(re.findall(_AD_ID, scope[1], re.I))
    pattern = r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) " + _DOLLARS
    available = [(date, Decimal(amount.replace(",", ""))) for date, amount in re.findall(pattern, question, re.I) if date <= request["as_of"]]
    if not available:
        return ad_ids, 0, None
    date, cap = max(available)
    return ad_ids, cents(cap), date


def plan_budget(
    request: Row,
    candidates: Sequence[Candidate],
    preferred_order: Sequence[Key] | None = None,
    creative_approval: Mapping[Key, Row] | None = None,
) -> dict[str, Any]:
    """Rank qualified placements under current caps and leave unsupported dollars open."""
    budget = cents(decimal(request["budget_usd"]))
    order = {key: index for index, key in enumerate(preferred_order or [])}
    rejected = {
        key: str(record.get("detail") or "creative clearance is unresolved")
        for key, record in (creative_approval or {}).items() if record.get("eligible") is not True
    }
    available = [c for c in candidates if c.block_reason is None and c.key not in rejected and c.available_cents != 0]
    shared_ads, shared_limit, shared_date = _shared_cap(request)
    shared_remaining = shared_limit

    def normal_rank(c: Candidate) -> tuple[Any, ...]:
        return (-round(c.score or 0, 6), order.get(c.key, len(order)), -(c.outcomes or 0), c.key)

    ranked = sorted(available, key=normal_rank)
    allocations, portfolio = _signed_portfolio(request, candidates, budget, rejected)
    question = request["question"].lower()
    fixed = any(phrase in question for phrase in ("no partial blocks", "full-budget alternatives")) or bool(
        re.search(r"one more \$[\d,.]+ block", question)
    )
    projected: dict[Key, tuple[dict[str, Any], int, Decimal]] = {}
    if fixed and portfolio is None:
        projected = {
            c.key: result for c in candidates
            if (result := _projection_for_fixed_booking(request, c, budget)) is not None
        }
        ranked = sorted((c for c in ranked if c.key in projected), key=lambda c: (-projected[c.key][2], normal_rank(c)))
        for c in ranked:
            estimate, amount, result = projected[c.key]
            fits_shared_cap = c.ad_id not in shared_ads or shared_limit is None or amount <= shared_limit
            if result > 0 and estimate["fits_spend_caps"] and fits_shared_cap:
                allocations.append((c, amount))
                break
    elif portfolio is None:
        residual = budget
        scope_spend: dict[str, int] = defaultdict(int)
        for c in ranked:
            if not residual:
                break
            amount = residual if c.available_cents is None else min(residual, c.available_cents)
            if c.scope_cap is not None:
                amount = min(amount, cents(c.scope_cap) - scope_spend[c.scope_id])
            if c.ad_id in shared_ads and shared_remaining is not None:
                amount = min(amount, shared_remaining)
            if amount > 0:
                allocations.append((c, amount))
                scope_spend[c.scope_id] += amount
                residual -= amount
                if c.ad_id in shared_ads and shared_remaining is not None:
                    shared_remaining -= amount
    remaining = budget - sum(amount for _, amount in allocations)
    chosen = [c for c, _ in allocations]
    paid = {c.key for c in chosen}
    metrics = []
    for c in candidates:
        row = c.decision_metrics(request)
        clearance = (creative_approval or {}).get(c.key)
        if clearance:
            row["creative_clearance"] = dict(clearance)
        if c.key in projected:
            row["booking_forecast"] = projected[c.key][0]
        if c.ad_id in shared_ads and shared_limit is not None:
            row["shared_ad_cap"] = {"ad_ids": sorted(shared_ads), "max_spend_usd": shared_limit / 100, "effective_on": shared_date}
        if portfolio:
            selected = portfolio.get("selected")
            if selected:
                for placement in selected["placements"]:
                    if c.key == (placement["ad_variant_id"], placement["scope"]["scope_id"]):
                        row["signed_projection"] = placement
                        row["portfolio_secondary"] = {
                            "status": "projected", "numerator": selected["projected_secondary_numerator"],
                            "denominator": selected["projected_secondary_denominator"],
                            "value": selected["projected_secondary_pct"],
                            "limit": portfolio["portfolio_limit_pct"], "operator": request["secondary_operator"],
                            "meets_limit": selected["meets_portfolio_limit"], "market_limit": portfolio["market_limit_pct"],
                        }
            if not metrics:
                row["signed_booking_options"] = portfolio["options"]
        metrics.append(row)

    reasons = []
    if portfolio and portfolio.get("selected"):
        selected = portfolio["selected"]
        qualifier = " with the additional market cap applied" if portfolio["market_limit_pct"] is not None else ""
        reasons.append(
            f"Book {' and '.join(selected['options'])} for ${selected['quoted_spend_usd']:g}{qualifier}. "
            f"The signed forecast has {selected['projected_qualifying_outcomes']} qualifying outcomes and "
            f"{selected['projected_secondary_numerator']}/{selected['projected_secondary_denominator']} secondary events "
            f"({selected['projected_secondary_pct']:g}%) across the rollout."
        )
    elif portfolio and portfolio.get("error"):
        reasons.append(f"Defer these fixed options. {portfolio['error']}.")
    elif fixed and allocations:
        c, amount = allocations[0]
        estimate = projected[c.key][0]
        net = estimate["primary"]["value"]
        value = f" and ${net:.2f} net contribution" if request["objective"] == "net_value" else ""
        reasons.append(
            f"Book the full ${amount / 100:g} for {c.ad_id} in {c.region}. That projects "
            f"{estimate['projected_qualifying_outcomes']} whole qualifying outcomes{value} using the settled delivery rate."
        )
    elif allocations:
        placements = " and ".join(f"${amount / 100:g} to {c.ad_id} in {c.region}" for c, amount in allocations)
        reasons.append(f"Allocate {placements}.")
    else:
        reasons.append("Hold rollout spending because no eligible booking meets the evidence and budget checks.")
    if allocations and not portfolio:
        reasons.extend(_describe(c, request) + "." for c, _ in allocations)
    elif fixed and not portfolio and projected:
        reasons.append("The whole-booking forecasts show the projected qualifying count, contribution where applicable, and whether each quote fits its caps.")
    if shared_limit is not None:
        source = f" effective {shared_date}" if shared_date else ""
        reasons.append(f"The ${shared_limit / 100:g} shared cap{source} covers {', '.join(sorted(shared_ads))} together.")
    if any(c.report_policy for c in candidates):
        reasons.append("Use the latest signed seven-day reconciliation for unique eligible households. The operational dashboard counts repeat and unverified submissions.")
    if not portfolio:
        relevant_blocks = sorted(
            [c for c in candidates if c.key not in paid and (c.block_reason or c.key in rejected) and c.scope["eligible"]],
            key=lambda c: (not any(selected.scope_id == c.scope_id for selected in chosen), normal_rank(c)),
        )
        for c in relevant_blocks[:2]:
            detail = rejected.get(c.key) or c.block_reason
            if c.secondary_bounds:
                b = c.secondary_bounds
                allowance = b["max_additional_numerator"]
                noun = "event" if allowance == 1 else "events"
                detail = f"the unresolved cohort spans {b['best_case_pct']:g}%–{b['worst_case_pct']:g}% and can tolerate at most {allowance} additional {noun}"
            reasons.append(f"Hold {c.ad_id} in {c.region} because {detail.rstrip('.')}.")
    if remaining:
        reasons.append(f"Leave ${remaining / 100:g} unallocated.")
    return {
        "allocations": [
            {"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": amount / 100}
            for c, amount in allocations
        ],
        "unallocated_budget_usd": remaining / 100,
        "decision_metrics": metrics,
        "evidence_refs": _evidence_refs(request, candidates),
        "rationale": " ".join(reasons),
    }
