"""Recreate the held-out summaries from the accompanying compact records."""
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

from analyze import select, confirm
from analyze_replica import main as replica


def main():
    here=Path(__file__).resolve().parent
    checks=json.loads((here/'sha256.json').read_text())
    for filename,expected in checks.items():
        if hashlib.sha256((here/filename).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Checksum mismatch: {filename}')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with tarfile.open(here/'records.tar.gz') as archive:
            for member in archive:
                relative=Path(member.name)
                if not member.isfile() or relative.is_absolute() or '..' in relative.parts or relative.suffix!='.json':
                    raise ValueError(f'Unexpected member: {relative}')
                out=root/relative;out.parent.mkdir(exist_ok=True,parents=True)
                out.write_bytes(archive.extractfile(member).read())
        packet=root/'packet.json';data=json.loads(packet.read_text());results=root/'results'
        select(data,results)
        print('OLMo primary',json.dumps(confirm(data,results)['heldout'],indent=1))
        for phase,family in [('qwen','qwen'),('component-olmo','olmo'),('component-qwen','qwen')]:
            out=replica(results,packet,root/'qwen-parity.json' if family=='qwen' else None,
                        phase,root/'component-sites.json' if phase.startswith('component-') else None)
            failed=[label for label,v in out['parity'].items() if not v['pass']]
            print(phase, "checkpoints outside the preset replay tolerance:", failed,
                  json.dumps(out['heldout'],indent=1))

if __name__=='__main__':main()
