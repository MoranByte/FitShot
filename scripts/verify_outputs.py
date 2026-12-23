"""Check complete token coverage and segment boundaries before analysis."""
from pathlib import Path
import argparse, math
from fitshot.run_fitshot import rows

def verify(path):
    count=outputs=tokens=overflows=empty=0
    seen=set()
    for row in rows(path):
        count+=1
        key=(row['sample_id'],row.get('method'))
        if key in seen:raise ValueError("Duplicate sample")
        seen.add(key)
        if not row['run']['revision'] or not row['sampling'] or not row['generation_backend']:
            raise ValueError('Missing run metadata')
        for trial in row['trials']:
            for t in [trial]+([trial['probe']] if 'probe' in trial else []):
                outputs+=1
                ids=t['generated_token_ids']
                tokens+=len(ids)
                probs=t['generated_token_logprobs']
                empty+=int(t['empty_output'])
                overflows+=int(t['finish_reason']=='context_overflow')
                if len(ids)!=len(probs) or any(v is None or not math.isfinite(v) or v>1e-4 for v in probs):
                    raise ValueError('Missing or invalid probability')
                if not t['prompt_sha256'] or not t['finish_reason']:raise ValueError("Missing prompt or stop reason")
                start=0
                for segment in t['segments']:
                    if start!=segment['start'] or segment['end']<start:raise ValueError("Bad segment boundary")
                    start=segment['end']
                if start!=len(ids):raise ValueError('Unrecorded token segment')
                for pos in t['body_positions']:
                    if not 0<=pos<len(ids):raise ValueError('Bad mask')
    if not count:raise ValueError('Empty output')
    print(dict(rows=count,outputs=outputs,tokens=tokens,overflows=overflows,empty=empty))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('path',type=Path)
    verify(a.parse_args().path)
