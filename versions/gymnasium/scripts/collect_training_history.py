#!/usr/bin/env python3
"""Copy all available OMX version training logs and verify the v6 parent checkpoint."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ktj/omx_train_ws/policies/latest')
DEST = ROOT/'data/training_history'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    records, runs = [], []

    def copy(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_hash = sha(source)
        if destination.exists():
            if sha(destination) != source_hash:
                raise FileExistsError(destination)
        else:
            shutil.copy2(source, destination)
        assert destination.stat().st_size == source.stat().st_size and sha(destination) == source_hash
        records.append(dict(source=str(source), destination=str(destination.relative_to(ROOT)),
                            source_bytes=source.stat().st_size, destination_bytes=destination.stat().st_size,
                            source_sha256=source_hash, destination_sha256=sha(destination), verified=True))

    for meta in sorted(SOURCE.glob('omx_turtlebot3*/20*/metadata.json')):
        source = meta.parent
        data = json.loads(meta.read_text())
        destination = DEST/source.relative_to(SOURCE)
        files = sorted(set(p for pattern in ('metadata.json', 'status.json', 'config.yaml', 'training.log',
                                             'launcher.json', '*.monitor.csv', 'metrics/*')
                           for p in source.glob(pattern) if p.is_file()))
        for p in files:
            copy(p, destination/p.relative_to(source))
        with (destination/'metrics/progress.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(float(r['time/total_timesteps'])) for r in rows if r.get('time/total_timesteps')]
        if steps != sorted(set(steps)):
            raise ValueError(f'Non-monotonic or duplicate progress steps: {source}')
        runs.append(dict(version=data['name'], run_id=source.name, directory=str(destination.relative_to(ROOT)),
                         status=data['status'], fresh_weights=data.get('fresh_weights'),
                         parent_checkpoint=data.get('parent_checkpoint'), actual_timesteps=data.get('actual_timesteps'),
                         last_logged_steps=max(steps), progress_rows=len(rows),
                         observation_size=data.get('observation_size'), action_size=data.get('action_size'),
                         n_envs=data['n_envs']))
    v6 = next(r for r in runs if r['version'] == 'omx_turtlebot3_v6')
    metadata = json.loads((ROOT/v6['directory']/'metadata.json').read_text())
    parent = Path(metadata['parent_checkpoint'])
    checkpoint = DEST/'checkpoints'/parent.name
    copy(parent, checkpoint)
    assert sha(checkpoint) == metadata['parent_checkpoint_sha256']
    with zipfile.ZipFile(checkpoint) as archive:
        model = json.loads(archive.read('data'))
    parent_steps = int(model['num_timesteps'])
    assert parent_steps == metadata['parent_checkpoint_steps'] == 400000
    index = dict(created_utc=datetime.now(timezone.utc).isoformat(), runs=runs,
                 lineage=dict(parent_version='omx_turtlebot3_v5', parent_run_id=parent.parent.name,
                              parent_checkpoint=str(checkpoint.relative_to(ROOT)), parent_sha256=sha(checkpoint),
                              parent_steps=parent_steps, adaptation_version=v6['version'], adaptation_run_id=v6['run_id'],
                              adaptation_steps=metadata['actual_timesteps'],
                              lineage_steps=parent_steps+metadata['actual_timesteps']))
    (ROOT/'reports/training_history_index.json').write_text(json.dumps(index, indent=2)+'\n')
    report = dict(created_utc=index['created_utc'], verification='source_destination_file_list_bytes_sha256_match',
                  files=len(records), bytes=sum(r['destination_bytes'] for r in records), records=records)
    (DEST/'transfer_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(runs=len(runs), copied_files=len(records), bytes=report['bytes'], lineage=index['lineage']), indent=2))


if __name__ == '__main__':
    main()
