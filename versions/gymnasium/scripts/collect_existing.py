#!/usr/bin/env python3
"""Copy project evidence locally, then verify every copied file against its source."""
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path('/home/ktj/omx_train_ws')
ROBOT = Path('/home/ktj/omx_turtle_ws')
RUN = TRAIN/'policies/latest/omx_turtlebot3_v6/20261120_212042_442649'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    for name in ('ppt', 'video', 'image', 'data', 'source', 'reports', 'reference'):
        (ROOT/name).mkdir(exist_ok=True)
    jobs = []

    def add(source, destination):
        if source.is_dir():
            jobs.extend((p, ROOT/destination/p.relative_to(source))
                        for p in sorted(source.rglob('*')) if p.is_file()
                        and '__pycache__' not in p.parts and '.git' not in p.parts)
        elif source.is_file():
            jobs.append((source, ROOT/destination))
        else:
            raise FileNotFoundError(source)

    add(Path('/home/ktj/Documents/카카오톡 받은 파일/Project.pdf'), 'reference/Project.pdf')
    add(Path('/tmp/codex-clipboard-eSws8j.png'), 'reference/course_assignment.png')
    add(RUN, 'data/existing/v6_training')
    add(TRAIN/'logs/omx_turtlebot3_v6_preflight', 'data/existing/v6_preflight')
    add(TRAIN/'ros_export/omx_turtlebot3_v6', 'data/existing/v6_export')
    add(ROBOT/'logs/lift_pick_place_verified_20261123_0320_verified', 'data/existing/robot_lift_verified')
    add(ROBOT/'artifacts/success_lift_pick_place_20261123_0320', 'data/existing/robot_success_artifacts')
    for name in ('mp_vs_rl_50', 'gazebo_mp_vs_rl_50'):
        add(ROBOT/'src/docs/results'/name, 'data/existing/v2_reference'/Path(name))
    for file in sorted((ROBOT/'src/docs/assets/final_robot_20261124').iterdir()):
        if file.suffix == '.mp4':
            add(file, Path('video')/file.name)
        elif file.suffix == '.jpg':
            add(file, Path('image/robot')/file.name)
        else:
            add(file, Path('data/existing/final_robot_20261124')/file.name)
    for directory in ('omx_turtlebot3_v5', 'omx_turtlebot3_v4', 'omx_turtlebot3_v2', 'omx_turtlebot3_v1'):
        add(TRAIN/'docs/images'/directory, Path('image/existing_simulation')/directory)
    add(TRAIN/'assets/mjcf/omx_turtlebot3_v6', 'source/omx_train_ws/assets/mjcf/omx_turtlebot3_v6')
    for file in sorted((TRAIN/'envs').glob('*.py')):
        add(file, Path('source/omx_train_ws/envs')/file.name)
    add(TRAIN/'envs/__init__.py', 'source/omx_train_ws/envs/__init__.py')
    metadata = json.loads((RUN/'metadata.json').read_text())
    for relative in metadata['source_sha256']:
        add(TRAIN/relative, Path('source/omx_train_ws')/relative)
    for name in ('pyproject.toml', 'uv.lock', 'README.md'):
        add(TRAIN/name, Path('source/omx_train_ws')/name)
    for name in ('omx_turtlebot3_policy', 'omx_turtlebot3_runtime', 'omx_turtlebot3_control_cpp', 'mp_control'):
        add(ROBOT/'src'/name, Path('source/robot_packages')/name)
    for file in (TRAIN/'docs').glob('*v[56]*.md'):
        add(file, Path('reports/source_notes')/file.name)
    add(ROBOT/'src/README.md', 'reports/source_notes/robot_README.md')
    for base in (Path('/home/ktj/Documents'), Path('/home/ktj/Downloads')):
        if base.is_dir():
            for name in ('KakaoTalk_20261124_053926695.mp4', 'KakaoTalk_20261124_102736920.mp4'):
                for file in base.glob('*/'+name):
                    add(file, Path('video/original')/file.name)

    # Some metadata files also belong to the directory copies above.
    unique = {}
    for src, dst in jobs:
        if dst in unique and unique[dst] != src:
            raise ValueError(f'Ambiguous destination: {dst}')
        unique[dst] = src
    records = []
    for dst, src in sorted(unique.items()):
        src_size, src_hash = src.stat().st_size, sha256(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.stat().st_size != src_size or sha256(dst) != src_hash:
                raise FileExistsError(f'Refusing to replace a different file: {dst}')
        else:
            shutil.copy2(src, dst)
        dst_size, dst_hash = dst.stat().st_size, sha256(dst)
        assert src_size == dst_size and src_hash == dst_hash, dst
        records.append(dict(source=str(src), destination=str(dst.relative_to(ROOT)),
                            source_bytes=src_size, destination_bytes=dst_size,
                            source_sha256=src_hash, destination_sha256=dst_hash, verified=True))
    expected = set(unique)
    assert expected == {ROOT/r['destination'] for r in records}
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  verification='explicit_file_list_size_sha256_match', files=len(records),
                  bytes=sum(r['destination_bytes'] for r in records), records=records)
    (ROOT/'data/transfer_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
