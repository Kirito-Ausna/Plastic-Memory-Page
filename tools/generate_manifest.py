import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def list_files(base: Path, exts):
    items = []
    if not base.exists():
        return items
    for p in sorted(base.rglob('*')):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        items.append({
            'name': p.name,
            'path': rel,
        })
    return items


def main():
    figures_dir = ROOT / 'figures'
    videos_dir = ROOT / 'Video-Demo'
    paper_dir = ROOT / 'paper'

    manifest = {
        'paper': {
            'path': 'paper/PlasticMem_ICML26_v4.pdf',
        },
        'figures': list_files(figures_dir, {'.pdf'}),
        'videos': {
            'consistent_video_cases': list_files(videos_dir / 'consistent_video_cases', {'.mp4'}),
            'general_long_vIdeos': list_files(videos_dir / 'general_long_vIdeos', {'.mp4'}),
        },
    }

    out_path = ROOT / 'manifest.json'
    out_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
