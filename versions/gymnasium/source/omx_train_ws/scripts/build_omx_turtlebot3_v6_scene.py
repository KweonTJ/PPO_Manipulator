#!/usr/bin/env python3
"""Clone fixed-base v5 geometry unchanged for the v6 speed-profile experiment."""
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def build():
    source, output = ROOT/'assets/mjcf/omx_turtlebot3_v5', ROOT/'assets/mjcf/omx_turtlebot3_v6'
    if any((ROOT/'policies/latest/omx_turtlebot3_v6').glob('*/metadata.json')):
        raise FileExistsError('A training run references v6; create a new version before rebuilding')
    shutil.copytree(source, output, dirs_exist_ok=True)
    root = ET.parse(source/'scene.xml').getroot()
    root.set('model', 'omx_turtlebot3_v6')
    ET.indent(root, space='  ')
    file = output/'scene.xml'
    file.write_text(ET.tostring(root, encoding='unicode')+'\n')
    manifest = json.loads((output/'manifest.json').read_text())
    manifest.update(model='omx_turtlebot3_v6', parent_scene_sha256=hashlib.sha256((source/'scene.xml').read_bytes()).hexdigest(),
                    geometry_changed=False, speed_profile='travel +20%; precision and settling unchanged')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(file)


if __name__ == '__main__':
    build()
