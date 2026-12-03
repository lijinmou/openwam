"""Validate display-only duplicate removal on an EXISTING SVG; never overwrite it."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from profiler_metrics_20261012.postprocess import RectDeduplicator


def compact(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Source must be preserved; choose a fresh destination')
    tree = ET.parse(source)
    dedup = RectDeduplicator()
    count = 0
    for parent in tree.iter():
        retained = []
        # Restrict to direct opaque, untransformed timeline bars; never labels,
        # legends, transparent overlays or unknown SVG styling.
        for e in list(parent):
            a = e.attrib
            if not e.tag.endswith('rect') or not any(c.tag.endswith('title') for c in e):
                retained.append(e)
                continue
            count += 1
            if set(a) - {'x', 'y', 'width', 'height', 'rx', 'fill'}:
                # Do not dedup across an unknown paint operation in this lane.
                dedup.layers.pop((a.get('y'), a.get('height')), None)
                retained.append(e)
                continue
            lane = (a.get('y'), a.get('height'))
            geometry = tuple(a.get(k, '') for k in ('x', 'y', 'width', 'height', 'rx'))
            if dedup.keep(lane, a.get('fill'), geometry):
                retained.append(e)
        # Replace once: repeated parent.remove is quadratic on huge SVGs.
        parent[:] = retained
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        tree.write(stream, encoding='utf-8', xml_declaration=False)
    result = dict(source=str(source), destination=str(destination),
                  before_bytes=source.stat().st_size, after_bytes=destination.stat().st_size,
                  original_timeline_rectangles=count, **dedup.report())
    destination.with_suffix('.render.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source'); p.add_argument('destination')
    a = p.parse_args()
    print(json.dumps(compact(a.source, a.destination), ensure_ascii=False, indent=2))
