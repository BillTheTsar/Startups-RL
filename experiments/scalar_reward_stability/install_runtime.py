"""Reproduce the small private trainer change over the verified scalar runtime."""
from common import *
import shutil


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Unexpected scalar source around {old[:60]!r}")
    return text.replace(old,new)


def install():
    if (BASE/"launch.json").exists():
        raise RuntimeError("The runtime is sealed after launch")
    hashes=load(SCALAR/"inputs.json")["runtime_hashes"]
    if not RUNTIME.exists():
        RUNTIME.mkdir(parents=True)
        for rel in hashes:
            (RUNTIME/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SCALAR/"runtime"/rel,RUNTIME/rel)
        shutil.copyfile(ROOT/"heldout_evaluation.py",RUNTIME/"heldout_evaluation.py")
    for rel,expected in hashes.items():
        assert digest(SCALAR/"runtime"/rel)==expected
        if rel.replace("\\","/") not in ("heldout_evaluation.py","training/train.py"):
            assert digest(RUNTIME/rel)==expected
    filename="training/train.py"
    text=(SCALAR/"runtime"/filename).read_text(encoding="utf8")
    text=replace_once(text,'            if "comparison_id" in state:', '            if "reward_stability" in state:\n                expected.add("reward_stability")\n            if "comparison_id" in state:')
    text=replace_once(text,"    def _set_training_weights(self):","    def _set_training_weights(self, *, evaluation_game=None):")
    text=replace_once(text,'        self._weights = None\n        if self.config.reward_mode_training == "softmin":',
        '''        self._weights = None
        if "reward_stability" in self.state:
            from .reward_stability import select_weights
            if self.config.reward_mode_training != "softmin":
                raise ValueError("matched reward experiment requires softmin rewards")
            self._weights = select_weights(
                self.state["reward_stability"], [opponent_id(spec) for spec in self.opponents],
                self._latest_scores, self.state["last_evaluation_game"] if evaluation_game is None else evaluation_game,
                self.config.training_softmin_temperature)
            return
        if self.config.reward_mode_training == "softmin":''')
    text=replace_once(text,'            self._latest_scores.update(summary["matchups"]["scores"])\n            self._set_training_weights()',
                      '            self._latest_scores.update(summary["matchups"]["scores"])\n            self._set_training_weights(evaluation_game=block_id)')
    text=replace_once(text,'            "reward": reward, "outright_win": result.outcome.outright_win,',
        '            "reward": reward, "outright_win": result.outcome.outright_win,\n'
        '            **({"reward_outcomes": [list(pair) for pair in result.opponent_outcomes]}\n'
        '               if "reward_stability" in self.state and not result.capped else {}),')
    (RUNTIME/filename).write_text(text,encoding="utf8")
    shutil.copyfile(Path(__file__).with_name("reward_stability.py"),RUNTIME/"training/reward_stability.py")
    save(BASE/"runtime.json",dict(parent=str(SCALAR/"runtime"),verified_base_files=len(hashes),
         changed={k:digest(RUNTIME/k) for k in (filename,"training/reward_stability.py","heldout_evaluation.py")},
         reason="Use calibrated starts and a frozen-vector mode; retain the current variable-size heldout evaluator."))


if __name__=="__main__":
    install()
