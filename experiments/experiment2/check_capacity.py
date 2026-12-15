"""Size-only CPU fixture. Never use the substituted FIFO for a training update."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from training import experiment2 as ex
from training.history.calibration import require
from training.history.continuation import checksum, read_parent, relabel
from training.history.traces import Replay


async def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--calibration-sha256",required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--fifo-parent",type=Path,required=True)
    args = parser.parse_args()
    pool,old = ex.inputs("cpu")
    sha = args.calibration_sha256
    weights = ex.rewards(args.calibration,sha,pool,True)
    job = "transformer_double_dqn"
    with TemporaryDirectory(prefix="experiment2-capacity-") as tmp:
        folder = Path(tmp)
        run = ex.fresh(job,old,weights,sha,"cpu",args.archive,smoke=True)
        await ex.advance(run,pool,folder,1)
        # Stress serialization with an actual complete ordinary buffer. No parent
        # parameters, optimizer state or demonstrations are substituted.
        ordinary = read_parent(args.fifo_parent,"double_dqn_full")["non_demo"]
        require(len(ordinary["rows"]) == ordinary["capacity"] == 40000, "full FIFO required")
        run.non_demo = Replay.unpack(ordinary,old)
        relabel(run.non_demo,weights)
        run.save(folder)
        before = run.summary()
        del run, ordinary
        path = folder/"latest.pt"
        zipped = folder/"transport.zip"
        with ZipFile(zipped,"x",compression=ZIP_DEFLATED,compresslevel=1) as z:
            z.write(path,"latest.pt")
        digest = checksum(path)
        path.unlink()
        with ZipFile(zipped) as z:
            z.extract("latest.pt",folder)
        require(checksum(path) == digest, "round-trip bytes differ")
        clone = ex.recover(path,job,old,weights,sha,"cpu",smoke=True)
        require(clone.summary() == before, "recovered metrics differ")
        print(json.dumps(dict(fixture="size only",job=job,smoke=True,raw_bytes=path.stat().st_size,
                              zip_level_1_bytes=zipped.stat().st_size,raw_sha256=digest,
                              demo=len(clone.demo.rows),fifo=len(clone.non_demo.rows),
                              updates_after_fifo_substitution=0,restored=True)))


if __name__ == "__main__":
    asyncio.run(main())
