#!/usr/bin/env python3
"""
Compress Astrosoft dataset artifacts and upload them to a private Cloudflare R2 bucket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from dotenv import dotenv_values
import zstandard as zstd


DEFAULT_ENV_FILE = ".env"
DEFAULT_HTML_SHARD_SIZE_GIB = 2.0
DEFAULT_ZSTD_LEVEL = 9


@dataclass(frozen=True)
class PreparedArtifact:
    category: str
    source_path: str
    local_path: str
    object_key: str
    size_bytes: int
    sha256: str
    extra: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", default=DEFAULT_ENV_FILE, help="Path to the local .env file")
    parser.add_argument("--final-jsonl", default="data/astro_databank.jsonl", help="Merged final JSONL file")
    parser.add_argument(
        "--intermediate-dir",
        default="data/adb_pages",
        help="Directory containing intermediate per-page JSONL files",
    )
    parser.add_argument(
        "--html-dir",
        default="data/adb_html",
        help="Directory containing saved raw article HTML files",
    )
    parser.add_argument(
        "--staging-dir",
        default="build/r2_export",
        help="Local staging directory for compressed artifacts",
    )
    parser.add_argument(
        "--snapshot",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        help="Snapshot identifier used in object keys and local staging paths",
    )
    parser.add_argument(
        "--html-shard-size-gib",
        type=float,
        default=DEFAULT_HTML_SHARD_SIZE_GIB,
        help="Approximate uncompressed HTML bytes per tar shard before compression",
    )
    parser.add_argument(
        "--zstd-level",
        type=int,
        default=DEFAULT_ZSTD_LEVEL,
        help="zstd compression level for JSONL and tar archives",
    )
    parser.add_argument("--skip-final", action="store_true", help="Do not package the merged final JSONL")
    parser.add_argument(
        "--skip-intermediate",
        action="store_true",
        help="Do not package intermediate per-page JSONL files",
    )
    parser.add_argument("--skip-html", action="store_true", help="Do not package raw HTML files")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create local compressed artifacts and manifest without uploading to R2",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the upload plan without contacting R2",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_r2_config(Path(args.env_file))
    snapshot_root = Path(args.staging_dir) / args.snapshot
    snapshot_root.mkdir(parents=True, exist_ok=True)

    artifacts = prepare_artifacts(
        final_jsonl=Path(args.final_jsonl),
        intermediate_dir=Path(args.intermediate_dir),
        html_dir=Path(args.html_dir),
        snapshot_root=snapshot_root,
        prefix=config["prefix"],
        snapshot=args.snapshot,
        zstd_level=args.zstd_level,
        html_shard_size_gib=args.html_shard_size_gib,
        include_final=not args.skip_final,
        include_intermediate=not args.skip_intermediate,
        include_html=not args.skip_html,
    )

    manifest_path = write_manifest(snapshot_root, config["bucket"], config["prefix"], args.snapshot, artifacts)
    checksum_path = write_checksums(snapshot_root, artifacts, manifest_path)
    latest_manifest_path = write_latest_pointer(snapshot_root, config["bucket"], config["prefix"], args.snapshot, manifest_path)

    upload_targets = artifacts + [
        prepared_from_existing("manifest", manifest_path, object_key_for(config["prefix"], args.snapshot, "manifest.json")),
        prepared_from_existing("checksums", checksum_path, object_key_for(config["prefix"], args.snapshot, "sha256sums.txt")),
        prepared_from_existing("latest", latest_manifest_path, f"{config['prefix'].rstrip('/')}/latest.json"),
    ]

    print(f"[done] prepared {len(artifacts)} artifact files under {snapshot_root}")
    print(f"[done] manifest -> {manifest_path}")
    print(f"[done] checksums -> {checksum_path}")
    if args.prepare_only:
        print("[done] prepare-only mode enabled; no upload attempted")
        return

    if args.dry_run:
        print("[done] dry-run mode enabled; upload plan:")
        for target in upload_targets:
            print(f"  - {target.local_path} -> s3://{config['bucket']}/{target.object_key}")
        return

    upload_artifacts(config, upload_targets)
    print(f"[done] uploaded {len(upload_targets)} files to R2 bucket {config['bucket']}")


def load_r2_config(env_file: Path) -> dict[str, str]:
    if not env_file.exists():
        raise SystemExit(
            f"[error] Missing env file {env_file}. Copy .env.example to {env_file} and fill in your R2 credentials."
        )

    values = {key: (value or "").strip() for key, value in dotenv_values(env_file).items()}
    required = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
    missing = [name for name in required if not values.get(name)]
    if missing:
        raise SystemExit(f"[error] Missing required env values: {', '.join(missing)}")

    endpoint = values.get("R2_ENDPOINT") or f"https://{values['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    prefix = values.get("R2_PREFIX") or "astrosoft-dataset"
    region = values.get("R2_REGION") or "auto"

    return {
        "account_id": values["R2_ACCOUNT_ID"],
        "access_key_id": values["R2_ACCESS_KEY_ID"],
        "secret_access_key": values["R2_SECRET_ACCESS_KEY"],
        "bucket": values["R2_BUCKET"],
        "endpoint": endpoint,
        "prefix": prefix.strip("/"),
        "region": region,
    }


def prepare_artifacts(
    *,
    final_jsonl: Path,
    intermediate_dir: Path,
    html_dir: Path,
    snapshot_root: Path,
    prefix: str,
    snapshot: str,
    zstd_level: int,
    html_shard_size_gib: float,
    include_final: bool,
    include_intermediate: bool,
    include_html: bool,
) -> list[PreparedArtifact]:
    artifacts: list[PreparedArtifact] = []

    if include_final:
        if not final_jsonl.exists():
            raise SystemExit(f"[error] Final JSONL file not found: {final_jsonl}")
        dest = snapshot_root / "final" / f"{final_jsonl.name}.zst"
        print(f"[pack] final JSONL -> {dest}")
        compress_zstd_file(final_jsonl, dest, zstd_level)
        artifacts.append(
            prepared_from_existing(
                "final",
                dest,
                object_key_for(prefix, snapshot, f"final/{dest.name}"),
                source_path=str(final_jsonl),
            )
        )

    if include_intermediate:
        if not intermediate_dir.exists():
            raise SystemExit(f"[error] Intermediate JSONL directory not found: {intermediate_dir}")
        print(f"[pack] intermediate JSONL files from {intermediate_dir}")
        for src in sorted(intermediate_dir.glob("*.jsonl")):
            dest = snapshot_root / "intermediate" / intermediate_dir.name / f"{src.name}.zst"
            compress_zstd_file(src, dest, zstd_level)
            artifacts.append(
                prepared_from_existing(
                    "intermediate",
                    dest,
                    object_key_for(prefix, snapshot, f"intermediate/{intermediate_dir.name}/{dest.name}"),
                    source_path=str(src),
                )
            )

    if include_html:
        if not html_dir.exists():
            raise SystemExit(f"[error] HTML directory not found: {html_dir}")
        print(f"[pack] raw HTML tar shards from {html_dir}")
        target_bytes = max(1, int(html_shard_size_gib * 1024**3))
        html_files = sorted(path for path in html_dir.rglob("*") if path.is_file())
        for index, shard in enumerate(group_files_by_size(html_files, target_bytes), start=1):
            dest = snapshot_root / "html" / f"html-{index:04d}.tar.zst"
            create_tar_zstd_archive(shard, html_dir, dest, zstd_level)
            artifacts.append(
                prepared_from_existing(
                    "html",
                    dest,
                    object_key_for(prefix, snapshot, f"html/{dest.name}"),
                    source_path=str(html_dir),
                    extra={
                        "file_count": len(shard),
                        "uncompressed_source_bytes": sum(path.stat().st_size for path in shard),
                    },
                )
            )

    return artifacts


def compress_zstd_file(src: Path, dest: Path, level: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(level=level, threads=-1)
    with src.open("rb") as in_handle, dest.open("wb") as out_handle:
        with compressor.stream_writer(out_handle) as writer:
            while chunk := in_handle.read(1024 * 1024):
                writer.write(chunk)


def create_tar_zstd_archive(files: list[Path], root_dir: Path, dest: Path, level: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(level=level, threads=-1)
    with dest.open("wb") as out_handle:
        with compressor.stream_writer(out_handle) as writer:
            with tarfile.open(fileobj=writer, mode="w|") as archive:
                for path in files:
                    arcname = Path(root_dir.name) / path.relative_to(root_dir)
                    archive.add(path, arcname=str(arcname), recursive=False)


def group_files_by_size(files: list[Path], target_bytes: int) -> Iterable[list[Path]]:
    shard: list[Path] = []
    total = 0
    for path in files:
        size = path.stat().st_size
        if shard and total + size > target_bytes:
            yield shard
            shard = []
            total = 0
        shard.append(path)
        total += size
    if shard:
        yield shard


def prepared_from_existing(
    category: str,
    path: Path,
    object_key: str,
    *,
    source_path: str | None = None,
    extra: dict[str, object] | None = None,
) -> PreparedArtifact:
    return PreparedArtifact(
        category=category,
        source_path=source_path or str(path),
        local_path=str(path),
        object_key=object_key,
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        extra=extra or {},
    )


def write_manifest(
    snapshot_root: Path,
    bucket: str,
    prefix: str,
    snapshot: str,
    artifacts: list[PreparedArtifact],
) -> Path:
    manifest_path = snapshot_root / "manifest.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot": snapshot,
        "bucket": bucket,
        "prefix": prefix,
        "git_commit": git_commit(),
        "artifacts": [asdict(item) for item in artifacts],
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def write_latest_pointer(
    snapshot_root: Path,
    bucket: str,
    prefix: str,
    snapshot: str,
    manifest_path: Path,
) -> Path:
    latest_path = snapshot_root / "latest.json"
    payload = {
        "bucket": bucket,
        "prefix": prefix,
        "snapshot": snapshot,
        "manifest_key": object_key_for(prefix, snapshot, "manifest.json"),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256_file(manifest_path),
    }
    latest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return latest_path


def write_checksums(snapshot_root: Path, artifacts: list[PreparedArtifact], manifest_path: Path) -> Path:
    checksum_path = snapshot_root / "sha256sums.txt"
    lines = [f"{item.sha256}  {Path(item.local_path).relative_to(snapshot_root)}" for item in artifacts]
    lines.append(f"{sha256_file(manifest_path)}  {manifest_path.relative_to(snapshot_root)}")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def object_key_for(prefix: str, snapshot: str, suffix: str) -> str:
    return f"{prefix.rstrip('/')}/snapshots/{snapshot}/{suffix}"


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def upload_artifacts(config: dict[str, str], artifacts: list[PreparedArtifact]) -> None:
    client = boto3.client(
        "s3",
        endpoint_url=config["endpoint"],
        aws_access_key_id=config["access_key_id"],
        aws_secret_access_key=config["secret_access_key"],
        region_name=config["region"],
        config=Config(signature_version="s3v4"),
    )
    transfer_config = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=max(2, os.cpu_count() or 2),
        use_threads=True,
    )

    for artifact in artifacts:
        print(f"[upload] {artifact.local_path} -> s3://{config['bucket']}/{artifact.object_key}")
        client.upload_file(
            artifact.local_path,
            config["bucket"],
            artifact.object_key,
            Config=transfer_config,
        )


if __name__ == "__main__":
    main()
