"""Reward rules at launch, at an evaluation boundary and on exact resume."""
from copy import deepcopy
import unittest
from common import *
from training.matchups import MatchupWeights
from training.reward_stability import protocol_digest, select_weights

IDS=("M3","R15","Other")
CALIBRATED=dict(M3=-.2,R15=.1,Other=.3)
CURRENT=dict(M3=.4,R15=-.2,Other=.1)


def protocol(arm):
    weights=MatchupWeights.from_scores(IDS,CALIBRATED,TAU)
    settings=dict(arm=arm,start_game=START,temperature=TAU,pool=list(IDS),initial_scores=CALIBRATED,
                  initial_weights=weights.by_id,unseen=weights.unseen)
    return dict(settings=settings,sha256=protocol_digest(settings))


class Weights(unittest.TestCase):
    def test_both_initial_vectors_match_on_resume(self):
        observed=[select_weights(protocol(arm),IDS,CURRENT,START,TAU) for arm in ARMS]
        self.assertEqual(observed,[MatchupWeights.from_scores(IDS,CALIBRATED,TAU)]*2)
        self.assertEqual(observed[0].by_id["M3"],.5)
        self.assertAlmostEqual(observed[0].by_id["R15"],.5*__import__("math").exp(-.3/.2))

    def test_boundary_switches_only_adaptive(self):
        for boundary in range(START+400,END+1,400):
            self.assertEqual(select_weights(protocol("frozen"),IDS,CURRENT,boundary,TAU),
                             MatchupWeights.from_scores(IDS,CALIBRATED,TAU))
            self.assertEqual(select_weights(protocol("adaptive"),IDS,CURRENT,boundary,TAU),
                             MatchupWeights.from_scores(IDS,CURRENT,TAU))

    def test_equal_current_scores_are_uniform(self):
        uniform=select_weights(protocol("adaptive"),IDS,dict.fromkeys(IDS,.2),START+400,TAU)
        self.assertEqual(list(uniform.by_id.values()),[.5,.5,.5])

    def test_duplicate_rivals_with_opposite_outcomes_cancel(self):
        w=select_weights(protocol("frozen"),IDS,{},START,TAU)
        self.assertAlmostEqual(w.reward([("M3",1),("R15",-1),("M3",-1)]),-w.by_id["R15"])

    def test_wrong_roster_or_temperature_rejected(self):
        for pool,tau in ((IDS[::-1],TAU),(IDS,.1)):
            with self.assertRaises(ValueError):select_weights(protocol("frozen"),pool,CURRENT,START,tau)

    def test_recovery_detects_tampered_weights(self):
        p=deepcopy(protocol("adaptive"))
        p["settings"]["initial_weights"]["M3"]=.1
        with self.assertRaises(ValueError):select_weights(p,IDS,CURRENT,START,TAU)
        p["sha256"]=protocol_digest(p["settings"])
        with self.assertRaises(ValueError):select_weights(p,IDS,CURRENT,START,TAU)


if __name__=="__main__":
    unittest.main(verbosity=2)
