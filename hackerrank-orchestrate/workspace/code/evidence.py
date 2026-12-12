"""Read-only campaign evidence, indexed by the identifiers in the release."""
from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

OUTPUT_FIELDS = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)
JSON_FIELDS = tuple(field for field in OUTPUT_FIELDS if field.endswith("_json"))
REQUEST_FIELDS = (
    "case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
    "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
    "secondary_metric", "secondary_operator", "secondary_limit_pct",
)
TABLES = (
    "case_scopes", "delivery_report", "ads", "ad_limits", "outcome_reports",
    "secondary_reports", "ab_tests", "video_segment_metrics",
)
Row = dict[str, Any]


def index_rows(rows: Iterable[Row], *fields: str) -> dict[Any, list[Row]]:
    groups: dict[Any, list[Row]] = defaultdict(list)
    for row in rows:
        key = row[fields[0]] if len(fields) == 1 else tuple(row[field] for field in fields)
        groups[key].append(row)
    return dict(groups)


def read_requests(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != REQUEST_FIELDS:
            raise ValueError(f"Unexpected request schema in {path}")
        rows = list(reader)
    if not rows or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty request file or duplicate case IDs in {path}")
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed row {row.get('case_id')} in {path}")
        date.fromisoformat(row["as_of"])
        date.fromisoformat(row["decision_deadline"])
    return rows


def read_table(dataset: Path, table: str) -> list[Row]:
    path = dataset / f"{table}.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute(f'SELECT * FROM "{table}"')]


@dataclass(frozen=True)
class Brief:
    path: Path
    text: str


class EvidenceStore:
    def __init__(self, dataset: Path):
        self.dataset = dataset.resolve()
        with (self.dataset / "output.csv").open(encoding="utf-8", newline="") as stream:
            if tuple(next(csv.reader(stream))) != OUTPUT_FIELDS:
                raise ValueError("Release template differs from published output contract")
        tables = {table: read_table(self.dataset, table) for table in TABLES}
        self.scopes = index_rows(tables["case_scopes"], "case_id")
        self.scope_lookup = {row["scope_id"]: row for row in tables["case_scopes"]}
        self.deliveries = index_rows(tables["delivery_report"], "scope_id")
        self.delivery_lookup = {row["delivery_id"]: row for row in tables["delivery_report"]}
        self.ads = index_rows(tables["ads"], "campaign_id")
        self.limits = index_rows(tables["ad_limits"], "scope_id")
        self.outcomes = index_rows(tables["outcome_reports"], "delivery_id")
        self.secondary = index_rows(tables["secondary_reports"], "delivery_id")
        self.segments = index_rows(tables["video_segment_metrics"], "delivery_id")
        self.comparisons = index_rows(tables["ab_tests"], "comparison_id")
        self.assignments = index_rows(tables["ab_tests"], "delivery_id")
        self.briefs = {
            match.group(1): Brief(path.relative_to(self.dataset).as_posix(), contents)
            for path in sorted((self.dataset / "campaign_briefs").glob("*.md"))
            if (match := re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`",
                                   contents := path.read_text(encoding="utf-8")))
        }
        if set(self.ads) - set(self.briefs):
            raise ValueError("Campaign in ad catalog has no matching brief")
        self.peer_by_ad = index_rows(
            (row for scope in self.scopes.get(None, [])
             for row in self.deliveries.get(scope["scope_id"], [])), "ad_id",
        )

    def get_client_brief(self, campaign_id: str) -> Brief:
        return self.briefs[campaign_id]

    def get_campaign_performance(self, request: Row) -> Row:
        case_id, campaign_id, as_of = (request[key] for key in ("case_id", "campaign_id", "as_of"))
        if case_id not in self.scopes:
            raise ValueError(f"No scopes found for {case_id}")
        scopes = self.scopes[case_id]
        ads = self.ads[campaign_id]
        campaign_ads = {row["ad_id"] for row in ads if row["ad_source"] == "campaign"}
        client_deliveries = [
            row for scope in scopes for row in self.deliveries.get(scope["scope_id"], [])
            if row["delivery_date"] <= as_of and row["ad_id"] in campaign_ads
        ]
        peer_deliveries = [
            row for ad in ads if ad["ad_source"] == "peer"
            for row in self.peer_by_ad.get(ad["ad_id"], [])
            if row["delivery_date"] <= as_of
        ]
        # Some reference extracts are peer deliveries inside a case scope.
        peer_ids = {row["ad_id"] for row in ads if row["ad_source"] == "peer"}
        peer_deliveries.extend(
            row for scope in scopes for row in self.deliveries.get(scope["scope_id"], [])
            if row["delivery_date"] <= as_of and row["ad_id"] in peer_ids
        )
        all_deliveries = {row["delivery_id"]: row for row in client_deliveries + peer_deliveries}
        comparison_ids = {
            assignment["comparison_id"] for delivery in client_deliveries
            for assignment in self.assignments.get(delivery["delivery_id"], [])
            if assignment["reported_on"] <= as_of
        }
        comparisons: list[Row] = []
        study_deliveries: list[Row] = []
        for comparison_id in sorted(comparison_ids):
            assignments = self.comparisons[comparison_id]
            if any(row["reported_on"] > as_of or row["delivery_id"] not in all_deliveries
                   for row in assignments):
                continue
            comparisons.extend(assignments)
            study_deliveries.extend(
                {**self.scope_lookup[all_deliveries[row["delivery_id"]]["scope_id"]],
                 **all_deliveries[row["delivery_id"]]}
                for row in assignments
            )
        return {
            "scopes": scopes,
            "ads": ads,
            "deliveries": client_deliveries,
            "peer_deliveries": peer_deliveries,
            "peer_scopes": [self.scope_lookup[key] for key in
                            sorted({row["scope_id"] for row in peer_deliveries})],
            "outcomes": self.visible(self.outcomes, all_deliveries, as_of),
            "secondary": self.visible(self.secondary, all_deliveries, as_of),
            "segments": self.visible(self.segments, all_deliveries, as_of),
            "limits": [row for scope in scopes for row in self.limits.get(scope["scope_id"], [])
                       if row["reported_on"] <= as_of and row["effective_on"] <= as_of],
            "comparisons": comparisons,
            "study_deliveries": study_deliveries,
        }

    @staticmethod
    def visible(index: dict[Any, list[Row]], keys: Iterable[Any], cutoff: str) -> list[Row]:
        return [
            row for key in keys for row in index.get(key, []) if row["reported_on"] <= cutoff
        ]


def source_ids(evidence: Row) -> list[str]:
    fields = {
        "scopes": "scope_id", "deliveries": "delivery_id", "peer_deliveries": "delivery_id",
        "outcomes": "report_id", "secondary": "report_id", "limits": "limit_id",
        "ads": "ad_id", "comparisons": "comparison_id", "segments": "segment_report_id",
    }
    return sorted({row[key] for group, key in fields.items() for row in evidence[group]})
