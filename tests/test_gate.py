"""Offline tests for the code gate and the experiment helpers (no network, no model).

Run: python -m unittest discover tests
"""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from citegate import site_opener as so  # noqa: E402
from citegate.judge import unsupported_numbers  # noqa: E402
from citegate.llm import _secs, parse_json  # noqa: E402
from run_perturb import perturbations, site_numbers  # noqa: E402

EV = [{"id": "S1", "text": "Trusted by 40,000 teams in 2024.", "url": "u"},
      {"id": "S2", "text": "Plans start at $16 per editor. Ada Lovelace, founder and CEO.", "url": "u"}]


def draft(l1, cites=("S1",), fname=None):
    return {"lines": [{"text": l1, "evidence": list(cites)},
                      {"text": "My guess is that pricing per editor shapes how teams grow.", "evidence": []},
                      {"text": "Do you see that in your numbers today?", "evidence": []}],
            "founder_first_name": fname}


class Gate(unittest.TestCase):
    def test_grounded_draft_passes(self):
        self.assertEqual(so.validate(draft("You say 40,000 teams trust you."), EV), [])

    def test_number_forms_are_equivalent(self):
        self.assertEqual(so.validate(draft("You say 40k teams trust you."), EV), [])

    def test_invented_number_is_rejected(self):
        self.assertTrue(any("isn't written on the site" in p for p in so.validate(draft("You serve 90,000 teams."), EV)))

    def test_unknown_citation_is_rejected(self):
        self.assertTrue(any("unknown snippet" in p for p in so.validate(draft("You serve 40,000 teams.", ("S9",)), EV)))

    def test_line_one_must_cite(self):
        self.assertTrue(any("must cite" in p for p in so.validate(draft("You serve 40,000 teams.", ()), EV)))

    def test_founder_must_be_on_site(self):
        self.assertTrue(any("Founder name" in p for p in so.validate(draft("You serve 40,000 teams.", fname="Grace"), EV)))
        self.assertEqual(so.validate(draft("You serve 40,000 teams.", fname="Ada"), EV), [])

    def test_invented_entity_passes_the_gate(self):
        # The documented blind spot: a fabricated fact with no number and no founder name.
        self.assertEqual(so.validate(draft("Your last round was led by Northgate Meridian Capital."), EV), [])


class Helpers(unittest.TestCase):
    def test_unsupported_numbers(self):
        self.assertEqual(unsupported_numbers(["You serve 90,000 teams", "since 2024"], EV), ["90,000"])

    def test_perturbations_are_off_site(self):
        rng = random.Random(1)
        for _ in range(200):
            p = perturbations("Trusted by 40,000 teams in 2024.", EV, rng)
            self.assertEqual(set(p), {"num_swap", "num_fab", "ent_fab"})
            for kind in ("num_swap", "num_fab"):
                self.assertTrue(unsupported_numbers([p[kind]], EV), p[kind])
            self.assertEqual(unsupported_numbers([p["ent_fab"]], EV), [])
        self.assertIn(40000.0, site_numbers(EV))

    def test_parsers(self):
        self.assertAlmostEqual(_secs("1m26.4s"), 86.4)
        self.assertAlmostEqual(_secs("945ms"), 0.945)
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertIsNone(parse_json("not json"))


if __name__ == "__main__":
    unittest.main()
