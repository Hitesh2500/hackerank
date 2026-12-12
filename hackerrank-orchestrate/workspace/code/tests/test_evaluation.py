"""Validate the supplied corpus and prove the evaluator catches corrupted plans."""

import csv
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.main import (  # noqa: E402
    HEADER, Evidence, check_case, evaluation, latest, read_csv, status_for, strict_json,
)

DATASET = Path(__file__).resolve().parents[2] / "dataset"


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = Evidence(DATASET)

    def test_scored_requests_and_briefs(self):
        _, requests = read_csv(DATASET / "marketing_requests.csv")
        self.assertEqual(500, len(requests))
        self.assertEqual(500, len({row["case_id"] for row in requests}))
        self.assertEqual(30, len({row["campaign_id"] for row in requests}))
        self.assertEqual({row["campaign_id"] for row in requests}, self.evidence.briefs.keys())
        self.assertTrue(all(row["as_of"] <= row["decision_deadline"] for row in requests))

    def test_delivery_and_report_foreign_keys(self):
        for delivery in self.evidence.deliveries.values():
            self.assertIn(delivery["scope_id"], self.evidence.scopes)
            self.assertIn(delivery["ad_id"], self.evidence.ads)
        for table in ("outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics"):
            for report in self.evidence.tables[table]:
                self.assertIn(report["delivery_id"], self.evidence.deliveries, table)
        for limit in self.evidence.tables["ad_limits"]:
            self.assertIn(limit["scope_id"], self.evidence.scopes)
            self.assertIn(limit["ad_id"], self.evidence.ads)

    def test_catalog_referenced_media_exists(self):
        media = {
            path.strip()
            for ad in self.evidence.ads.values()
            for path in (ad["media_path"] or "").splitlines()
            if path.strip()
        }
        self.assertTrue(any(name.endswith(".mp4") for name in media))
        self.assertTrue(any(name.endswith(".jpg") for name in media))
        for name in media:
            resolved = (DATASET / name).resolve()
            self.assertTrue(resolved.is_relative_to(DATASET.resolve()))
            self.assertTrue(resolved.is_file(), name)

    def test_worked_examples_pass_independent_assertions(self):
        verdicts, issues, _ = evaluation(
            DATASET, DATASET / "sample_marketing_requests.csv", DATASET / "sample_output.csv", None, None
        )
        self.assertEqual(37, len(verdicts))
        self.assertEqual([], issues)
        self.assertEqual([], [(v.case_id, v.failures) for v in verdicts if v.failures])


class EvaluatorMutationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = Evidence(DATASET)
        _, cases = read_csv(DATASET / "sample_marketing_requests.csv")
        cls.requests = {case["case_id"]: case for case in cases}
        _, cls.samples = read_csv(DATASET / "sample_output.csv")

    def evaluate_row(self, row):
        return check_case(row, self.requests[row["case_id"]], self.evidence, None, False)

    def funded_sample(self):
        return deepcopy(next(
            row for row in self.samples if json.loads(row["allocations_json"])
        ))

    def test_overallocation_and_invalid_placement_fail(self):
        row = self.funded_sample()
        plan = json.loads(row["allocations_json"])
        plan[0]["allocation_usd"] += float(self.requests[row["case_id"]]["budget_usd"])
        plan[0]["scope"]["scope_id"] = "nonexistent-scope"
        row["allocations_json"] = json.dumps(plan)
        verdict = self.evaluate_row(row)
        self.assertTrue(any("prohibited, peer, or unrelated" in f for f in verdict.failures))
        self.assertTrue(any("do not reconcile" in f for f in verdict.failures))

    def test_wrong_primary_value_fails(self):
        row = self.funded_sample()
        metrics = json.loads(row["decision_metrics_json"])
        metric = next(m for m in metrics if m["primary"]["status"] == "confirmed")
        metric["primary"]["value"] += 100.0
        row["decision_metrics_json"] = json.dumps(metrics)
        self.assertTrue(any("cost per outcome differs" in f for f in self.evaluate_row(row).failures))

    def test_unresolved_secondary_cannot_approve_rollout(self):
        row = self.funded_sample()
        selected = json.loads(row["allocations_json"])[0]
        metrics = json.loads(row["decision_metrics_json"])
        metric = next(m for m in metrics if m["scope"] == selected["scope"]
                      and m["ad_variant_id"] == selected["ad_variant_id"])
        metric["secondary"].update(value=0, status="pending", meets_limit=True)
        row["decision_metrics_json"] = json.dumps(metrics)
        failures = self.evaluate_row(row).failures
        self.assertTrue(any("unresolved secondary metric" in f for f in failures))
        self.assertTrue(any("no qualifying metric evidence" in f for f in failures))

    def test_future_outcome_citation_is_rejected(self):
        _, requests = read_csv(DATASET / "marketing_requests.csv")
        requests_by_id = {case["case_id"]: case for case in requests}
        for report in self.evidence.tables["outcome_reports"]:
            scope = self.evidence.scope_of("outcome_reports", report)
            case = requests_by_id.get(scope.get("case_id") if scope else None)
            if case and report["reported_on"] > case["as_of"]:
                self.assertIn("unavailable at the cutoff", self.evidence.source_problem(report["report_id"], case))
                return
        self.fail("No future snapshot available to exercise cutoff enforcement.")

    def test_extra_header_and_missing_coverage_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "output.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, lineterminator="\n").writerow([*HEADER, "unexpected_column"])
            verdicts, issues, _ = evaluation(
                DATASET, DATASET / "sample_marketing_requests.csv", path, None, None
            )
            self.assertEqual(37, len([v for v in verdicts if v.failures]))
            self.assertTrue(any("header" in issue for issue in issues))
            self.assertTrue(any("coverage" in issue for issue in issues))

    def test_test_cost_exceeds_balance_when_fee_is_included(self):
        for row in deepcopy(self.samples):
            plans = json.loads(row["comparisons_json"])
            proposal = next((p for p in plans if p.get("estimated_cost_usd") and not p.get("fits_budget")), None)
            if proposal:
                proposal["fits_budget"] = True
                row["comparisons_json"] = json.dumps(plans)
                self.assertTrue(any("budget verdict disagrees" in f for f in self.evaluate_row(row).failures))
                return
        self.fail("No priced infeasible experiment available to exercise the budget check.")


class MetricSnapshotTest(unittest.TestCase):
    def test_latest_snapshot_obeys_publication_and_effective_dates(self):
        rows = [
            {"limit_id": "limit_1", "reported_on": "2026-01-01", "effective_on": "2026-01-01"},
            {"limit_id": "limit_2", "reported_on": "2026-01-02", "effective_on": "2026-01-04"},
            {"limit_id": "limit_3", "reported_on": "2026-01-04", "effective_on": "2026-01-02"},
        ]
        self.assertEqual("limit_1", latest(rows, "2026-01-03", effective=True)["limit_id"])
        self.assertEqual("limit_2", latest(rows, "2026-01-04", effective=True)["limit_id"])

    def test_confirmed_zero_and_pending_are_distinct(self):
        now = {"count": 0, "settles_on": None}
        pending = {"count": None, "settles_on": "2026-01-05"}
        self.assertEqual("confirmed", status_for([now], ("count",), "2026-01-03"))
        self.assertEqual("pending", status_for([pending], ("count",), "2026-01-03"))
        self.assertEqual("partial_window", status_for([now, pending], ("count",), "2026-01-03"))

    def test_strict_json_rejects_nonfinite_values(self):
        with self.assertRaises(ValueError):
            strict_json('[{"value": NaN}]')


if __name__ == "__main__":
    unittest.main()
