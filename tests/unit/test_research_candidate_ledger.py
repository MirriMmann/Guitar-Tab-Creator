import copy
import random
import unittest

from tab_refiner.research_candidate_ledger import rank_candidates

T = [64, 59, 55, 50, 45, 40]


def event(pitch, time):
    return {"onset_us": time, "midi": pitch}


def solve(bp=(), dsp=(), vis=None, **kw):
    return rank_candidates(bp, dsp, 100000, tuning=T, fret_count=20, video=vis, **kw)


def keys(r):
    return {(c["midi"], c["string"], c["fret"]) for c in r["candidates"]}


def top(r):
    assert r["candidates"], "expected at least one ranked playable candidate"
    return r["candidates"][0]


class LedgerTests(unittest.TestCase):
    def test_primary_model_preserves_classical_only(self):
        r = solve([event(64, 150000)], [event(67, 100000)])
        self.assertEqual(top(r)["midi"], 64)
        self.assertIn(67, {c[0] for c in keys(r)})
        self.assertTrue(r["review_required"])
        self.assertEqual(top(r)["sources"], ["basic_pitch"])

    def test_classical_fallback_and_no_video_only(self):
        self.assertEqual(top(solve([], [event(60, 100000)]))["midi"], 60)
        r = solve([], [], {"min_fret": 4, "max_fret": 9, "weight": 0.5})
        self.assertEqual(r["candidates"], [])
        self.assertTrue(r["review_required"])
        self.assertEqual(r["status"], "unresolved")

    def test_same_pitch_time_agreement_and_disagreement(self):
        m = [event(64, 90000), event(64, 190000)]
        d = [event(64, 150000), event(64, 95000)]
        x = top(solve(m, d))
        self.assertTrue(x["corroborated"])
        self.assertEqual(x["sources"], ["basic_pitch", "classical"])
        self.assertEqual(len(x["witnesses"]), 4)
        x = top(solve([event(64, 10000)], [event(64, 190000)]))
        self.assertFalse(x["corroborated"])

    def test_video_reranks_only_instrument_playable_pairs(self):
        m = [event(67, 100000)]
        base = solve(m)
        r = solve(m, [], {"min_fret": 12, "max_fret": 15, "weight": 0.5})
        self.assertEqual(keys(base), keys(r))
        self.assertNotEqual(top(base)["string"], top(r)["string"])
        self.assertTrue(r["review_required"])
        self.assertTrue(all(T[k[1] - 1] + k[2] == k[0] for k in keys(r)))

    def test_weak_and_invalid_video_abstain(self):
        m = [event(67, 100000)]
        a = solve(m)
        for v in [
            {"min_fret": 12, "max_fret": 15, "weight": 0},
            {"min_fret": 15, "max_fret": 12, "weight": 0.5},
            {"min_fret": -1, "max_fret": 2, "weight": 0.5},
            {"min_fret": 0, "max_fret": 20, "weight": float("nan")},
        ]:
            self.assertEqual(a["candidates"], solve(m, [], v)["candidates"])

    def test_open_string_is_not_penalized_by_hand_range(self):
        a = solve([event(64, 100000)])
        r = solve([event(64, 100000)], [], {"min_fret": 10, "max_fret": 14, "weight": 0.5})

        def open_pair(x):
            choices = [c for c in x["candidates"] if c["string"] == 1 and c["fret"] == 0]
            assert choices, "open string candidate must be present"
            return choices[0]

        self.assertEqual(open_pair(a)["cost"], open_pair(r)["cost"])

    def test_bounds_and_determinism(self):
        m = [event(100, 100000), event(40, 210001), event(55, 100000), event(55, 95000)]
        d = [event(60, 100000)]
        original = copy.deepcopy((m, d))
        r = solve(m, d)
        self.assertEqual(original, (m, d))
        self.assertEqual(r, solve(m, d))
        self.assertEqual({c[0] for c in keys(r)}, {55, 60})

    def test_review_ledger_exposes_unplayable_and_conflicting_evidence(self):
        r = solve([event(64, 100000), event(100, 100000)], [event(67, 100000)])
        self.assertIn("multiple_pitch_hypotheses", r.get("review_reasons", []))
        self.assertIn("multiple_fingerings", r.get("review_reasons", []))
        self.assertIn("unconfirmed_acoustic_hypotheses", r.get("review_reasons", []))
        self.assertEqual(r["excluded"][0]["reason"], "unplayable_pitch")
        self.assertEqual(r["excluded"][0]["midi"], 100)
        self.assertTrue(all("strong" not in x for x in r["candidates"]))
        unknown = solve([], [{"onset_us": 100000, "midi": None}])
        self.assertIn("no_playable_acoustic_candidate", unknown["review_reasons"])
        self.assertEqual(unknown["excluded"][0]["reason"], "unknown_pitch")

    def test_random_candidate_coverage(self):
        rng = random.Random(20261223)
        for _ in range(100):
            m = [event(rng.randint(35, 90), rng.randint(0, 200000)) for _ in range(5)]
            d = [event(rng.randint(35, 90), rng.randint(0, 200000)) for _ in range(5)]
            pitches = {x["midi"] for x in m + d}
            expected = {(p, s + 1, p - o) for p in pitches for s, o in enumerate(T) if 0 <= p - o <= 20}
            r = solve(m, d, {"min_fret": 5, "max_fret": 9, "weight": 0.5})
            self.assertEqual(keys(r), expected)
            self.assertEqual(len(keys(r)), len(r["candidates"]))


if __name__ == "__main__":
    unittest.main()
