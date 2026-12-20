"""Count identity and shared YouTube source overlap in the existing split."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=Path('/home/mjy/CMPC-main/experiments/cmpc/manifest_repair_20261116/full_repair_v1/manifest.repaired.csv')


def main():
    videos=defaultdict(set); identities=defaultdict(set);rows=[]
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            key=Path(r['source_video']).parent.name
            videos[r['split']].add(key);identities[r['split']].add(r['identity_id'])
            rows.append((r['split'],key,r['identity_id']))
    shared=videos['dev']&videos['test']
    result=dict(source_manifest=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        identities={k:len(v) for k,v in identities.items()},
        identity_overlap=sorted(identities['dev']&identities['test']),
        source_videos={k:len(v) for k,v in videos.items()},shared_youtube_ids=sorted(shared),
        rows_in_shared_sources=dict(Counter(a for a,b,c in rows if b in shared)),
        test_identities_in_shared_sources=sorted({c for a,b,c in rows if a=='test' and b in shared}),
        interpretation='Shared original recording IDs, not proof of identical frames or identical speech. Identity-disjoint does not imply source-video-disjoint.')
    (HERE/'source_split_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('SOURCE_SPLIT',len(shared),result['rows_in_shared_sources'],flush=True)


if __name__=='__main__':
    main()
