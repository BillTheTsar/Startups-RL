"""Offline coverage of the one-use reservation, cost gate and corrupt staging."""
from contextlib import redirect_stdout
from decimal import Decimal
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import l4_retry as retry


class RetryTests(unittest.TestCase):
    def test_readback_requires_exact_expanded_hash_and_length(self):
        payload = b"known input"
        plan = dict(payload_sha256=hashlib.sha256(payload).hexdigest(), payload_bytes=len(payload))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transport.gz"
            path.write_bytes(gzip.compress(payload))
            retry.verify_envelope(path, plan)
            for field, wrong in [("payload_sha256", "a" * 64), ("payload_bytes", 1)]:
                with self.assertRaisesRegex(ValueError, "staged payload mismatch"):
                    retry.verify_envelope(path, dict(plan, **{field: wrong}))
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(EOFError):
                retry.verify_envelope(path, plan)

    def test_rate_cap_includes_storage_and_headroom(self):
        rates = {key: Decimal(value) for key, value in retry.RATES.items()}
        self.assertLess(retry.estimate(rates), retry.RESERVATION)
        for key in rates:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "rate"):
                retry.estimate(dict(rates, **{key: rates[key] + Decimal(".00001")}))

    def test_one_use_even_if_staging_fails(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(retry, "OUT", Path(tmp)/"attempt-v2"), \
             patch.object(retry, "local_checks"), patch.object(sys, "argv", ["test", "launch"]), \
             patch.dict(retry.os.environ, {"MODAL_TOKEN_ID":"", "MODAL_TOKEN_SECRET":"", "MODAL_SERVER_URL":""}), \
             patch.object(retry.subprocess, "run", side_effect=[RuntimeError("staging failed"), None]) as run, \
             redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "staging failed"):
                retry.main()
            self.assertEqual(run.call_args_list[1].args[0][-1], "cleanup")
            with self.assertRaises(FileExistsError):
                retry.main()
            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
