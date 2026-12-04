"""Independently validate released tables, seed pairing, model archives and embedded demonstration files."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import posixpath
import re
import statistics
import subprocess
from zipfile import ZipFile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(run, presentation):
    plan = json.loads((run / "plan.json").read_text())
    d = json.loads((run / "analysis/summary.json").read_text())
    receipt = run / "analysis/delivery_validation.json"
    original = json.loads((ROOT / "data/existing/v6_training/metadata.json").read_text())
    sources = original["source_sha256"]
    assert all(sha(ROOT / "source/omx_train_ws" / name) == digest for name, digest in sources.items())
    run_manifest = json.loads((run / "run.json").read_text())
    for name, field in (
        ("run_ppo_sweep.py", "script_sha256"),
        ("ppo_training_checkpoint.py", "checkpoint_code_sha256"),
    ):
        assert (
            sha(run / "experiment_source" / name) == sha(ROOT / "scripts" / name) == run_manifest[field]
        )
    physical = json.loads((ROOT / "video/comparison/physical_comparison.json").read_text())
    for entry in physical["sources"]:
        path = ROOT / entry["file"]
        assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
    data = rows(run / "analysis/all_evaluations.csv")
    training = rows(run / "analysis/training_rollouts.csv")
    assert len(training) == 12 * 98
    raw = []
    sim = ROOT / "data/runs" / d["scale_run_id"]
    scale = rows(sim / "episodes.csv")
    parent = rows(run / "parent_reference/evaluation.csv")
    layout = defaultdict(set)
    main = defaultdict(dict)
    for t in plan["training_seeds"]:
        start = None
        for c in plan["conditions"]:
            part = run / c / str(t)
            z = part / "policy.zip"
            md = json.loads((part / "training.json").read_text())
            assert sha(z) == md["policy_zip_sha256"]
            assert md["effective_ppo"] == plan["common_ppo"] | plan["conditions"][c]["override"]
            assert md["steps"] == plan["timesteps_per_model"]
            assert len(rows(part / "metrics/progress.csv")) == 98
            updates = [
                row for row in training if row["condition"] == c and int(row["training_seed"]) == t
            ]
            assert [int(row["time/total_timesteps"]) for row in updates] == list(
                range(2048, 200705, 2048)
            )
            initial = md["optimizer_updates_at_start"]
            assert [int(float(row["train/n_updates"])) for row in updates] == [
                initial + 5 * i for i in range(1, 99)
            ]
            assert float(updates[-1]["train/std"]) == md["last_update_metrics"]["train/std"]
            with ZipFile(z) as modelzip:
                assert all(
                    n in modelzip.namelist() for n in ["data", "policy.pth", "policy.optimizer.pth"]
                )
                assert modelzip.testzip() is None
            init = json.loads((part / "initial_training_layouts.json").read_text())
            assert start is None or start == init
            start = init
            eps = rows(part / "evaluation.csv")
            assert len(eps) == 50
            for r in eps:
                layout[int(r["eval_seed"])].add(r["initial_condition_sha256"])
                raw.append(r)
                main[c][(t, int(r["eval_seed"]))] = r
    assert len(data) == 600 and sorted(str(sorted(r.items())) for r in data) == sorted(
        str(sorted(r.items())) for r in raw
    )
    for r in scale:
        layout[int(r["seed"])].add(r["initial_condition_sha256"])
    for r in parent:
        layout[int(r["eval_seed"])].add(r["initial_condition_sha256"])
    assert (
        len(parent) == 50
        and len(scale) == 150
        and len(layout) == 50
        and all(len(v) == 1 for v in layout.values())
    )
    common = set(plan["evaluation_seeds"]).intersection(
        *(
            set(k[1] for k, r in main[c].items() if k[0] == seed and r["success"] == "1")
            for c in main
            for seed in plan["training_seeds"]
        )
    )
    assert common == set(d["common_layouts_all_models"])
    for c, bykey in main.items():
        v = d["stats"][c]
        values = list(bykey.values())
        assert len(bykey) == 150 and sum(int(r["success"]) for r in values) == v["successes"]
        assert abs(statistics.mean(float(r["episode_return"]) for r in values) - v["return_all"]) < 1e-8
        assert dict(Counter(r["failure_reason"] or "success" for r in values)) == v["outcomes"]
        assert (
            abs(
                statistics.mean(float(r["seconds"]) for r in values if int(r["eval_seed"]) in common)
                - v["common_success_seconds"]
            )
            < 1e-10
        )
        assert (
            sum(int(r["success"]) - int(main["base"][i]["success"]) > 0 for i, r in bykey.items())
            == v["paired"]["gained"]
        )
        assert (
            sum(int(r["success"]) - int(main["base"][i]["success"]) < 0 for i, r in bykey.items())
            == v["paired"]["lost"]
        )
    parsed = json.loads((sim / "summary.json").read_text())
    for q in parsed["conditions"]:
        sub = [r for r in scale if float(r["residual_scale"]) == q["residual_scale"]]
        assert len(sub) == 50 and sum(r["cycle_success"] == "True" for r in sub) == q["successes"]
        assert (
            abs(
                statistics.mean(
                    float(r["cycle_time_s"])
                    for r in sub
                    if int(r["seed"]) in parsed["common_success_seeds"]
                )
                - q["common_success_mean_time_s"]
            )
            < 1e-8
        )
    figure_dir = ROOT / "image/parameter_study" / run.name
    figures = sorted(p.stem for p in figure_dir.glob("*.png"))
    assert set(figures) == {
        "model_success",
        "paired_differences",
        "layout_outcomes",
        "training_curves",
        "ppo_loss_curves",
        "frozen_residual_scale",
        "case_observation_age",
    }
    for name in figures:
        assert (figure_dir / (name + ".png")).read_bytes().startswith(b"\x89PNG")
        ET.parse(figure_dir / (name + ".svg"))
    videospec = json.loads((run / "presentation_build/media.json").read_text())
    embedded = {}
    with ZipFile(presentation) as archive:
        assert archive.testzip() is None
        slides = sorted(n for n in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml", n))
        assert len(slides) == 16
        for v in videospec:
            nr = v["slide"]
            sp = ET.fromstring(archive.read(f"ppt/slides/slide{nr}.xml"))
            media = sp.find(f".//{{{P14}}}media")
            video = sp.find(f".//{{{A}}}videoFile")
            assert media is not None and video is not None
            rels = ET.fromstring(archive.read(f"ppt/slides/_rels/slide{nr}.xml.rels"))
            relmap = {rel.attrib["Id"]: rel.attrib for rel in rels}
            t = [
                relmap[r]["Target"]
                for r in (media.attrib["{" + R + "}embed"], video.attrib["{" + R + "}link"])
            ]
            assert t[0] == t[1]
            button = sp.find(f".//{{{A}}}hlinkClick")
            assert button is not None and button.get("action") == "ppaction://media"
            picture_properties = sp.find(f".//{{{P}}}pic/{{{P}}}nvPicPr/{{{P}}}cNvPr")
            assert list(picture_properties)[0] is button
            link = relmap[button.attrib["{" + R + "}id"]]
            assert link["Type"].endswith("/hyperlink") and link["Target"] == t[0]
            movie = ROOT / v["path"]
            stored = posixpath.normpath(posixpath.join("ppt/slides", t[0]))
            source_hash = sha(movie)
            assert hashlib.sha256(archive.read(stored)).hexdigest() == source_hash
            timeline = sp.find(".//{" + P + "}timing")
            assert timeline is not None
            target = timeline.find(f".//{{{P}}}video/{{{P}}}cMediaNode/{{{P}}}tgtEl/{{{P}}}spTgt")
            assert target is not None and target.get("spid") == picture_properties.get("id")
            pv = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_name,width,height,nb_frames:format=duration",
                        "-of",
                        "json",
                        str(movie),
                    ]
                )
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-i",
                    str(movie),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            embedded[nr] = dict(
                source=str(movie.relative_to(ROOT)),
                sha256=source_hash,
                probe=pv,
                full_decode_passed=True,
            )
        assert set(embedded) == {11, 13, 16}
        nativecharts = [n for n in archive.namelist() if re.search(r"/charts/chart\d+\.xml$", n)]
        assert len(nativecharts) == 3
        books = [
            n for n in archive.namelist() if n.startswith("ppt/embeddings/") and n.endswith(".xlsx")
        ]
        assert len(books) == 3
    links_checked = 0
    for f in (
        ROOT / "README.md",
        ROOT / "reports/PPO_PARAMETER_ANALYSIS.md",
        ROOT / "ppt/발표_구성.md",
        ROOT / "video/comparison/README.md",
    ):
        for t in re.findall(r"\]\(([^)]+)\)", f.read_text()):
            if t.startswith(("http:", "https:", "#")):
                continue
            target = (f.parent / t.split("#")[0].strip("<>")).resolve()
            assert target == receipt or target.exists(), (str(f), t)
            links_checked += 1
    out = dict(
        run_id=run.name,
        verified_original_training_source_files=len(sources),
        verified_hardware_source_videos=len(physical["sources"]),
        completed_models=len(d["models"]),
        training_steps=d["total_training_steps"],
        training_rollouts=len(training),
        retrained_eval_rows=len(data),
        archive_scale_eval_rows=len(scale),
        parent_eval_rows=len(parent),
        unique_layouts=len(layout),
        common_success_layouts=len(common),
        figure_pairs=figures,
        slide_count=len(slides),
        native_chart_count=len(nativecharts),
        editable_chart_workbooks=len(books),
        embedded_movies=embedded,
        local_links_checked=links_checked,
        checksums={
            "pptx": sha(presentation),
            "model_results": sha(run / "analysis/model_results.csv"),
            "all_evaluations": sha(run / "analysis/all_evaluations.csv"),
        },
    )
    receipt.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    assert json.loads(receipt.read_text())["checksums"]["pptx"] == sha(presentation)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("presentation", type=Path)
    args = p.parse_args()
    verify(args.run.resolve(), args.presentation.resolve())
