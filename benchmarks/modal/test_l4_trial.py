"""Exercise the L4 entry point and cancellation path with no provider calls."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import l4_launch as launch
from trial_worker import convert


def method(result=None):
    return SimpleNamespace(aio=AsyncMock(return_value=result))


class TrialTests(unittest.TestCase):
    def test_review_matches_cli(self):
        saved=json.loads((launch.HERE/"l4-preflight.json").read_bytes())
        if not (launch.PRIVATE/"payload.zip").exists():
            self.skipTest("private frozen payload absent")
        result=subprocess.run([sys.executable,"-B",launch.__file__,"preflight"],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout),saved)

    def test_invalid_approval_and_budget_cannot_launch(self):
        import hashlib
        plan={"launcher_sha256":launch.sha(Path(launch.__file__)),
              "preparation_sha256":launch.sha(launch.HERE/"l4_trial.py")}
        accepted=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
        for sha,prior in [("wrong","0"),(accepted,"18"),(accepted,"NaN")]:
            with patch.object(sys,"argv",["test","launch","--accepted",sha,"--prior-trial-usd",prior]), \
                 patch.object(launch,"spec",return_value=plan.copy()),patch.object(launch,"launch") as paid:
                with self.assertRaises(ValueError):
                    launch.main()
                paid.assert_not_called()

    def test_posix_relocation_from_saved_windows_control(self):
        from pathlib import PurePosixPath
        path="D:/Startups/private/control/archive.sqlite3"
        rows=[{"model_id":("neural_" if i<21 else "rule_")+str(i),"kind":"neural" if i<21 else "rule",
               "config":{"artifact_path":f"D:/pool/neural_{i}"}} for i in range(51)]
        state={"opponents":rows,"archive_path":path,"admissions":[],"promoted_blocks":[],
               "refreshes":[{"archive_snapshot":{"archive_path":path}}],"evaluations":[]}
        base=PurePosixPath("/tmp/bundle")
        convert(state,base/"archive",base/"weights",base/"admitted")
        self.assertEqual(state["refreshes"][0]["archive_snapshot"]["archive_path"],"/tmp/bundle/archive")
        self.assertEqual(rows[0]["config"]["artifact_path"],"/tmp/bundle/weights/neural_0")

    def test_timeout_kills_and_requests_independent_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch,"OUTPUT",Path(tmp)/"one"), \
             patch.dict(launch.os.environ,{"MODAL_TOKEN_ID":"","MODAL_TOKEN_SECRET":"","MODAL_SERVER_URL":""}):
            def interrupted(cmd,**kwargs):
                if "_child" in cmd:
                    (launch.OUTPUT/"app.json").write_text('{"app_id":"ap-test"}')
                    raise subprocess.TimeoutExpired(cmd,900)
                self.assertEqual(cmd[-1],"reconcile")
                self.assertEqual(kwargs["timeout"],60)
            with patch.object(subprocess,"run",side_effect=interrupted) as call:
                with self.assertRaises(subprocess.TimeoutExpired):
                    launch.launch(sys.executable,"test",0,launch.time.monotonic())
                self.assertEqual(call.call_count,2)
                with self.assertRaises(FileExistsError):
                    launch.launch(sys.executable,"test",0,launch.time.monotonic())

    def test_termination_requires_terminal_status(self):
        sb=SimpleNamespace(terminate=method(),poll=method())
        with self.assertRaisesRegex(ValueError,"unverified"):
            asyncio.run(launch.stop(sb))
        sb.poll=method(137)
        asyncio.run(launch.stop(sb))
        sb.terminate.aio.assert_awaited_with(wait=True)

    def test_workspace_mismatch_precedes_any_resource_creation(self):
        w=SimpleNamespace(name="other",hydrate=method())
        fake=SimpleNamespace(Workspace=SimpleNamespace(from_context=lambda:w),App=Mock())
        with patch.dict(sys.modules,{"modal":fake}), self.assertRaisesRegex(ValueError,"workspace differs"):
            asyncio.run(launch.transact({},sys.executable,0))
        fake.App.assert_not_called()

    def test_partial_checkpoint_transfer_is_rejected(self):
        proc=SimpleNamespace(stdout=SimpleNamespace(read=method(b"short")),wait=method(0))
        with self.assertRaisesRegex(ValueError,"incomplete result"):
            asyncio.run(launch.retrieve(SimpleNamespace(exec=method(proc)),10))


if __name__=="__main__":
    unittest.main()
