from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class PathMatcher:
    role: str
    regex: re.Pattern[str]


def _parse_matchers(config: dict[str, Any]) -> list[PathMatcher]:
    matchers = []
    for item in config["matchers"]:
        matchers.append(PathMatcher(role=item["role"], regex=re.compile(item["regex"])))
    return matchers


def _scene_from_rel(rel_path: str, fallback_scene: str = "unknown") -> str:
    parts = rel_path.split("/")
    if len(parts) > 1:
        return parts[0]
    return fallback_scene


def build_manifest(config: dict[str, Any]) -> pd.DataFrame:
    root = Path(config["dataset_root"]).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    exts = {e.lower() for e in config.get("extensions", [".exr", ".hdr"])}
    matchers = _parse_matchers(config)

    noisy: dict[tuple[str, str, int], str] = {}
    target: dict[tuple[str, str], str] = {}
    aux: dict[str, dict[tuple[str, str, int | None], str]] = {"albedo": {}, "normal": {}}

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in exts:
            continue
        rel = path.relative_to(root).as_posix()

        for matcher in matchers:
            m = matcher.regex.search(rel)
            if not m:
                continue

            gd = m.groupdict()
            scene = gd.get("scene") or _scene_from_rel(rel)
            frame = gd.get("frame") or Path(rel).stem
            spp = gd.get("spp")
            spp_int = int(spp) if spp is not None else None

            if matcher.role == "noisy":
                if spp_int is None:
                    raise ValueError(f"No spp in noisy matcher for {rel}")
                noisy[(scene, frame, spp_int)] = rel
            elif matcher.role == "target":
                target[(scene, frame)] = rel
            elif matcher.role in aux:
                aux[matcher.role][(scene, frame, spp_int)] = rel
                aux[matcher.role].setdefault((scene, frame, None), rel)
            else:
                raise ValueError(f"Unknown matcher role: {matcher.role}")
            break

    allowed_spp = set(config.get("train_spp_values", [])) or None

    records: list[dict[str, Any]] = []
    for (scene, frame, spp), noisy_path in sorted(noisy.items()):
        if allowed_spp is not None and spp not in allowed_spp:
            continue
        target_path = target.get((scene, frame))
        if target_path is None:
            continue

        row = {
            "scene": scene,
            "frame": frame,
            "spp": spp,
            "noisy": noisy_path,
            "target": target_path,
            "albedo": aux["albedo"].get((scene, frame, spp), aux["albedo"].get((scene, frame, None))),
            "normal": aux["normal"].get((scene, frame, spp), aux["normal"].get((scene, frame, None))),
        }
        records.append(row)

    if not records:
        raise RuntimeError(
            "Manifest is empty. Check matcher regex patterns against dataset naming."
        )

    df = pd.DataFrame.from_records(records)
    return df


def export_manifest(df: pd.DataFrame, output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
        return

    if out.suffix.lower() == ".jsonl":
        with out.open("w", encoding="utf-8") as f:
            for row in df.to_dict(orient="records"):
                f.write(json.dumps(row) + "\n")
        return

    raise ValueError(f"Unsupported manifest extension: {out.suffix}")


def read_manifest(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    if p.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return pd.DataFrame.from_records(records)
    raise ValueError(f"Unsupported manifest extension: {p.suffix}")
