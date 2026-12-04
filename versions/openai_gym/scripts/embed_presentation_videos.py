"""Attach actual H.264 files to existing poster pictures in an editable PowerPoint deck."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from lxml import etree as ET

ROOT = Path(__file__).resolve().parents[1]
NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
}


def tag(name):
    prefix, local = name.split(":")
    return "{" + NS[prefix] + "}" + local


def child(node, name, **attrs):
    return ET.SubElement(node, tag(name), {tag(k) if ":" in k else k: v for k, v in attrs.items()})


def encoded(doc):
    return ET.tostring(doc, encoding="UTF-8", xml_declaration=True, standalone=True)


def embed(source, dest, spec):
    with ZipFile(source) as original, ZipFile(dest, "w", compression=ZIP_DEFLATED) as out:
        changed = {}
        media = {}
        ct = ET.fromstring(original.read("[Content_Types].xml"))
        if not ct.xpath('./ct:Default[@Extension="mp4"]', namespaces=NS):
            child(ct, "ct:Default", Extension="mp4", ContentType="video/mp4")
        changed["[Content_Types].xml"] = encoded(ct)
        for clip in spec:
            number = clip["slide"]
            name = f"ppt/slides/slide{number}.xml"
            relname = f"ppt/slides/_rels/slide{number}.xml.rels"
            slide = ET.fromstring(original.read(name))
            rels = ET.fromstring(original.read(relname))
            targets = slide.xpath("//p:pic", namespaces=NS)
            assert len(targets) == 1, f"Expected exactly one poster image on slide {number}"
            nv = targets[0].find("p:nvPicPr", NS)
            cpr = nv.find("p:cNvPr", NS)
            prop = nv.find("p:nvPr", NS)
            assert cpr.find("a:hlinkClick", NS) is None and slide.find("p:timing", NS) is None
            used = {r.get("Id") for r in rels}
            ids = []
            for rtype in (
                NS["r"] + "/video",
                "http://schemas.microsoft.com/office/2007/relationships/media",
                NS["r"] + "/hyperlink",
            ):
                k = 1
                while f"rId{k}" in used:
                    k += 1
                rid = f"rId{k}"
                used.add(rid)
                ids.append(rid)
                child(rels, "rel:Relationship", Id=rid, Type=rtype, Target="../media/" + clip["name"])
            # MS-OI29500 2.1.1395 defines ppaction://media on the parent shape. Its hyperlink
            # also resolves to that same local movie for package-aware readers.
            click = ET.Element(tag("a:hlinkClick"), {tag("r:id"): ids[2], "action": "ppaction://media"})
            # CT_NonVisualDrawingProps orders the click action before its drawing extensions.
            cpr.insert(0, click)
            ext = prop.find("p:extLst", NS)
            vid = ET.Element(tag("a:videoFile"), {tag("r:link"): ids[0]})
            if ext is None:
                prop.append(vid)
                ext = child(prop, "p:extLst")
            else:
                prop.insert(prop.index(ext), vid)
            media_ext = child(ext, "p:ext", uri="{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}")
            child(media_ext, "p14:media", **{"r:embed": ids[1]})
            timing = ET.Element(tag("p:timing"))
            last = slide.find("p:extLst", NS)
            if last is None:
                slide.append(timing)
            else:
                slide.insert(slide.index(last), timing)
            par = child(child(timing, "p:tnLst"), "p:par")
            root_time = child(
                par, "p:cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot"
            )
            node = child(
                child(child(root_time, "p:childTnLst"), "p:video"), "p:cMediaNode", vol="80000"
            )
            clock = child(node, "p:cTn", id="2", fill="hold", display="0")
            child(child(clock, "p:stCondLst"), "p:cond", delay="indefinite")
            child(child(node, "p:tgtEl"), "p:spTgt", spid=cpr.get("id"))
            changed[name] = encoded(slide)
            changed[relname] = encoded(rels)
            media["ppt/media/" + clip["name"]] = ROOT / clip["path"]
        for name in original.namelist():
            out.writestr(name, changed.get(name) if name in changed else original.read(name))
        for name, path in media.items():
            out.write(path, name, compress_type=ZIP_STORED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    embed(args.source, args.dest, json.loads(args.spec.read_text()))
