"""Download or pack an Inkling-2-Mini Vision shard (``.strata``) from Hugging Face or local safetensors.

End-to-end builder for Inkling-2-Mini vision shards consumable by Strata (``strata-inkling --vision``)
and Junie Local:

    # Default: fetch and verify the official Inkling-2-Mini-Vision-v2.strata shard
    python tools/junie/package_inkling_vision_hf.py --out-dir dist

    # Pack from an Inkling-2-Mini Hugging Face safetensors repository (downloads only visual shards)
    python tools/junie/package_inkling_vision_hf.py \\
        --hf https://huggingface.co/thinkingmachines/Inkling-2-Mini \\
        --out-dir dist

    # Pack from a local Hugging Face safetensors directory
    python tools/junie/package_inkling_vision_hf.py \\
        --local-dir path/to/Inkling-2-Mini \\
        --out-dir dist

    # Verify an existing .strata vision shard
    python tools/junie/package_inkling_vision_hf.py --verify dist/Inkling-2-Mini-Vision-v2.strata

Requires only Python 3.10+ and ``zstandard`` (CPU-only; no PyTorch, safetensors, numpy, GPU, or
compiled Strata binaries needed).
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_HF_REPO = "strata-engine/Inkling-2-Mini-Strata"
DEFAULT_HF_REVISION = "5623ceb47d7a01db827460ce1c23e7818a75661b"
DEFAULT_VISION_FILENAME = "Inkling-2-Mini-Vision-v2.strata"
PREFERRED_VISION_STRATA_FILES: tuple[str, ...] = (
    "Inkling-2-Mini-Vision-v2.strata",
    "Inkling-2-Mini-Vision.strata",
)
PINNED_VISION_FILES: dict[str, tuple[int, str]] = {
    "Inkling-2-Mini-Vision-v2.strata": (
        636_551_168,
        "34a176505276729b58744fc9ee40a5005bbff9a590d8e1f7dbe82baf33ef07d5",
    ),
    "Inkling-2-Mini-Vision.strata": (
        636_526_592,
        "6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677",
    ),
}

HF_BASE_URL = "https://huggingface.co"
HF_API_BASE = "https://huggingface.co/api/models"
DOWNLOAD_CHUNK_BYTES = 1 << 22  # 4 MiB
PROGRESS_STEP_BYTES = 64 * 1024 * 1024  # Log every 64 MiB
SHA256_CHUNK_BYTES = 1 << 23  # 8 MiB

STRATA_MAGIC = b"STRATA\x00\x01"
STRATA_PAGE_4K = 4096
STRATA_PAGE_16K = 16384
STRATA_TABLE_OFFSET_4K = 0x10
STRATA_TABLE_OFFSET_16K = 0x20
STRATA_NUM_SECTIONS = 6
STRATA_PROFILE_VISION_SHARD = 3
STRATA_SECTION_FMT = "<QQ32sIIQ"
STRATA_SECTION_SIZE = struct.calcsize(STRATA_SECTION_FMT)
assert STRATA_SECTION_SIZE == 64

LAYOUT_CHOICES: tuple[str, ...] = ("16k", "4k")
DEFAULT_LAYOUT = "16k"

VISION_TENSOR_PREFIX = "model.visual."
REQUIRED_VISION_TENSORS: tuple[str, ...] = (
    "model.visual.backbone.embeddings.patch_embedding.weight",
    "model.visual.backbone.embeddings.position_embedding",
    "model.visual.backbone.embeddings.class_embedding",
    "model.visual.backbone.embeddings.cls_position_embedding",
    "model.visual.backbone.ln_pre.weight",
    "model.visual.proj_in.weight",
    "model.visual.proj_out.weight",
)
SUPPORTED_VISION_DTYPES: dict[str, str] = {
    "BF16": "BF16",
    "bfloat16": "BF16",
    "F16": "F16",
    "float16": "F16",
    "F32": "F32",
    "float32": "F32",
}

PREFERRED_LICENSE_NAMES: tuple[str, ...] = (
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
)

_HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/"
    r"(?P<owner>[^/?#]+)/(?P<repo>[^/?#]+)"
    r"(?:/(?:tree|blob|resolve)/(?P<revision>[^/?#]+)(?:/(?P<subpath>[^?#]*))?)?"
    r"/?$",
    re.IGNORECASE,
)


class PackageError(ValueError):
    """User-facing input, download, packing, verification, or packaging error."""


@dataclasses.dataclass(frozen=True)
class HFSpec:
    repo_id: str
    revision: str
    subpath: str | None
    explicit_file: str | None = None


@dataclasses.dataclass(frozen=True)
class HFFile:
    path: str
    size: int | None
    sha256: str | None

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def download_url(self, repo_id: str, revision: str) -> str:
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in self.path.split("/"))
        encoded_rev = urllib.parse.quote(revision, safe="")
        return f"{HF_BASE_URL}/{repo_id}/resolve/{encoded_rev}/{encoded_path}?download=true"


@dataclasses.dataclass(frozen=True)
class StrataSectionEntry:
    file_offset: int
    byte_length: int
    sha256: bytes
    section_id: int
    flags: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        assert len(self.sha256) == 32
        return struct.pack(
            STRATA_SECTION_FMT,
            self.file_offset,
            self.byte_length,
            self.sha256,
            self.section_id,
            self.flags,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "StrataSectionEntry":
        fo, bl, h, sid, fl, res = struct.unpack(STRATA_SECTION_FMT, buf)
        return cls(fo, bl, h, sid, fl, res)


@dataclasses.dataclass(frozen=True)
class ResolvedHFVisionInputs:
    spec: HFSpec
    mode: str  # "strata" | "safetensors"
    vision_strata: HFFile | None
    config: HFFile | None
    index_json: HFFile | None
    safetensors_files: tuple[HFFile, ...]
    license_file: HFFile | None
    output_name: str


@dataclasses.dataclass(frozen=True)
class VerifiedVisionShardInfo:
    layout: str  # "16k" | "4k"
    profile: int
    arch: str
    file_size: int
    tensor_count: int
    layers: int
    hidden: int
    out_hidden: int
    patch: int
    merge: int
    dtypes: frozenset[str]


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown size"
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _align(n: int, page: int) -> int:
    return ((n + page - 1) // page) * page


def parse_hf_spec(hf: str, *, revision: str | None = None) -> HFSpec:
    """Parse a Hugging Face repo ID, repo/subpath, or full tree/blob/resolve URL into an ``HFSpec``."""
    raw = hf.strip()
    if not raw:
        raise PackageError("--hf must not be empty")

    url_match = _HF_URL_RE.match(raw)
    if url_match:
        repo_id = f"{url_match.group('owner')}/{url_match.group('repo')}"
        url_rev = url_match.group("revision")
        url_sub = (url_match.group("subpath") or "").strip("/") or None
        explicit_file = None
        if url_sub and url_sub.lower().endswith((".strata", ".safetensors", ".json")):
            explicit_file = url_sub
            url_sub = url_sub.rsplit("/", 1)[0] if "/" in url_sub else None
        effective_rev = revision or url_rev or (
            DEFAULT_HF_REVISION if repo_id.lower() == DEFAULT_HF_REPO.lower() else "main"
        )
        return HFSpec(
            repo_id=repo_id,
            revision=effective_rev,
            subpath=url_sub,
            explicit_file=explicit_file,
        )

    if raw.startswith(("http://", "https://")):
        raise PackageError(f"Unrecognized Hugging Face URL: {raw!r}")

    parts = [p for p in raw.strip("/").split("/") if p]
    if len(parts) < 2:
        raise PackageError(
            f"Expected Hugging Face repo ID 'owner/repo' (or full huggingface.co URL), got: {raw!r}"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    inline_sub = "/".join(parts[2:]) if len(parts) > 2 else None
    explicit_file = None
    if inline_sub and inline_sub.lower().endswith((".strata", ".safetensors", ".json")):
        explicit_file = inline_sub
        inline_sub = inline_sub.rsplit("/", 1)[0] if "/" in inline_sub else None
    effective_rev = revision or (
        DEFAULT_HF_REVISION if repo_id.lower() == DEFAULT_HF_REPO.lower() else "main"
    )
    return HFSpec(
        repo_id=repo_id,
        revision=effective_rev,
        subpath=inline_sub,
        explicit_file=explicit_file,
    )


def hf_auth_headers(token: str | None = None) -> dict[str, str]:
    """Build optional Authorization headers from explicit token or standard HF env vars."""
    tok = (
        token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()
    headers = {"User-Agent": "strata-package-inkling-vision-hf/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def fetch_hf_tree(
    repo_id: str,
    revision: str,
    subpath: str | None = None,
    *,
    token: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """List files and subdirectories in a Hugging Face model repo path via the REST API."""
    encoded_rev = urllib.parse.quote(revision, safe="")
    url = f"{HF_API_BASE}/{repo_id}/tree/{encoded_rev}"
    if subpath:
        encoded_sub = "/".join(urllib.parse.quote(p, safe="") for p in subpath.strip("/").split("/"))
        url = f"{url}/{encoded_sub}"
    request = urllib.request.Request(url, headers=hf_auth_headers(token))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise PackageError(
            f"Hugging Face API request failed (HTTP {exc.code}) for {url}"
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise PackageError(f"Failed to query Hugging Face API {url}: {exc}") from exc
    if not isinstance(data, list):
        raise PackageError(f"Unexpected Hugging Face API response for {url}: expected JSON list")
    return data


def _to_hf_file(entry: dict[str, Any]) -> HFFile:
    lfs = entry.get("lfs")
    sha = None
    size = entry.get("size")
    if isinstance(lfs, dict):
        oid = lfs.get("oid")
        if isinstance(oid, str) and len(oid) == 64:
            sha = oid.lower()
        if type(lfs.get("size")) is int:
            size = lfs["size"]
    return HFFile(
        path=str(entry["path"]),
        size=int(size) if type(size) is int else None,
        sha256=sha,
    )


def _find_in_tree(entries: list[dict[str, Any]], rel_path: str) -> HFFile | None:
    target = rel_path.strip("/").lower()
    for entry in entries:
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path", "")).strip("/")
        if p.lower() == target or p.rsplit("/", 1)[-1].lower() == target:
            return _to_hf_file(entry)
    return None


def _resolve_explicit_repo_file(
    spec: HFSpec,
    rel_path: str,
    sub_entries: list[dict[str, Any]],
    root_entries: list[dict[str, Any]],
    tree_fetcher: Callable[..., list[dict[str, Any]]],
    *,
    token: str | None,
    label: str,
) -> HFFile:
    cleaned = rel_path.strip("/")
    found = _find_in_tree(sub_entries, cleaned) or _find_in_tree(root_entries, cleaned)
    if found is not None:
        return found
    if "/" in cleaned:
        parent = cleaned.rsplit("/", 1)[0]
        parent_entries = tree_fetcher(spec.repo_id, spec.revision, parent, token=token)
        found = _find_in_tree(parent_entries, cleaned)
        if found is not None:
            return found
    raise PackageError(f"{label} {rel_path!r} was not found in {spec.repo_id}@{spec.revision}")


def _normalize_output_name(name: str | None, default_name: str) -> str:
    if not name or not name.strip():
        return default_name
    cleaned = name.strip()
    if cleaned.lower().endswith(".strata"):
        return cleaned
    return f"{cleaned}.strata"


def resolve_hf_inputs(
    spec: HFSpec,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    vision_file: str | None = None,
    config_file: str | None = None,
    name: str | None = None,
    token: str | None = None,
) -> ResolvedHFVisionInputs:
    """Resolve either a prebuilt ``.strata`` vision shard or HF safetensors inputs from Hugging Face."""
    root_entries = tree_fetcher(spec.repo_id, spec.revision, None, token=token)
    if spec.subpath:
        sub_entries = tree_fetcher(spec.repo_id, spec.revision, spec.subpath, token=token)
    else:
        sub_entries = root_entries

    sub_files = [_to_hf_file(e) for e in sub_entries if e.get("type") == "file"]

    license_file: HFFile | None = None
    for lic_name in PREFERRED_LICENSE_NAMES:
        cand = _find_in_tree(sub_entries, lic_name) or _find_in_tree(root_entries, lic_name)
        if cand is not None:
            license_file = cand
            break

    requested_vision = vision_file or (
        spec.explicit_file if spec.explicit_file and spec.explicit_file.lower().endswith(".strata") else None
    )

    # 1. Prebuilt .strata vision shard mode
    if requested_vision:
        strata_hf = _resolve_explicit_repo_file(
            spec, requested_vision, sub_entries, root_entries, tree_fetcher,
            token=token, label="--vision-file",
        )
        return ResolvedHFVisionInputs(
            spec=spec,
            mode="strata",
            vision_strata=strata_hf,
            config=None,
            index_json=None,
            safetensors_files=(),
            license_file=license_file,
            output_name=_normalize_output_name(name, strata_hf.name),
        )

    for preferred in PREFERRED_VISION_STRATA_FILES:
        found = _find_in_tree(sub_entries, preferred)
        if found is not None:
            return ResolvedHFVisionInputs(
                spec=spec,
                mode="strata",
                vision_strata=found,
                config=None,
                index_json=None,
                safetensors_files=(),
                license_file=license_file,
                output_name=_normalize_output_name(name, found.name),
            )

    vision_strata_cands = [
        f for f in sub_files if f.name.lower().endswith(".strata") and "vision" in f.name.lower()
    ]
    if len(vision_strata_cands) == 1:
        found = vision_strata_cands[0]
        return ResolvedHFVisionInputs(
            spec=spec,
            mode="strata",
            vision_strata=found,
            config=None,
            index_json=None,
            safetensors_files=(),
            license_file=license_file,
            output_name=_normalize_output_name(name, found.name),
        )

    # 2. Hugging Face safetensors packing mode (e.g. thinkingmachines/Inkling-2-Mini)
    if config_file:
        config = _resolve_explicit_repo_file(
            spec, config_file, sub_entries, root_entries, tree_fetcher,
            token=token, label="--config-file",
        )
    else:
        config = _find_in_tree(sub_entries, "config.json") or _find_in_tree(root_entries, "config.json")
        if config is None:
            raise PackageError(
                f"Neither an Inkling Vision .strata shard nor 'config.json' was found in "
                f"{spec.repo_id}/{spec.subpath or ''}."
            )

    index_json = _find_in_tree(sub_entries, "model.safetensors.index.json")
    st_files = tuple(
        f for f in sorted(sub_files, key=lambda x: x.path)
        if f.name.lower().endswith(".safetensors") and f.name.lower() not in ("mtp.safetensors", "dflash2.safetensors")
    )
    if index_json is None and not st_files:
        raise PackageError(
            f"No '*.safetensors' files or 'model.safetensors.index.json' found in "
            f"{spec.repo_id}/{spec.subpath or ''}."
        )

    return ResolvedHFVisionInputs(
        spec=spec,
        mode="safetensors",
        vision_strata=None,
        config=config,
        index_json=index_json,
        safetensors_files=st_files,
        license_file=license_file,
        output_name=_normalize_output_name(name, DEFAULT_VISION_FILENAME),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Path, *, out=None) -> tuple[Path, str]:
    stdout = sys.stdout if out is None else out
    print(f"[package_inkling_vision_hf] Computing SHA-256 of {path.name}...", file=stdout, flush=True)
    digest = sha256_file(path)
    sha_path = path.with_name(path.name + ".sha256")
    sha_path.write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    print(f"[package_inkling_vision_hf] SHA-256: {digest} ({sha_path.name})", file=stdout, flush=True)
    return sha_path, digest


def download_hf_file(
    repo_id: str,
    revision: str,
    hf_file: HFFile,
    destination: Path,
    *,
    token: str | None = None,
    verify_sha256: bool = True,
    out=None,
) -> Path:
    """Download a file from Hugging Face with resume support and optional LFS SHA-256 verification."""
    stdout = sys.stdout if out is None else out
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        size_ok = hf_file.size is None or destination.stat().st_size == hf_file.size
        if size_ok:
            if verify_sha256 and hf_file.sha256:
                actual = sha256_file(destination)
                if actual == hf_file.sha256:
                    print(
                        f"[package_inkling_vision_hf] Reusing verified download: {destination}",
                        file=stdout, flush=True,
                    )
                    return destination
                print(
                    f"[package_inkling_vision_hf] Cached file SHA-256 mismatch, re-downloading: {destination}",
                    file=stdout, flush=True,
                )
            else:
                print(
                    f"[package_inkling_vision_hf] Reusing cached download: {destination}",
                    file=stdout, flush=True,
                )
                return destination

    url = hf_file.download_url(repo_id, revision)
    partial = destination.with_name(destination.name + ".part")

    for attempt in range(2):
        prev = partial.stat().st_size if partial.is_file() else 0
        headers = hf_auth_headers(token)
        if prev > 0 and (hf_file.size is None or prev < hf_file.size):
            headers["Range"] = f"bytes={prev}-"
        else:
            prev = 0

        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60.0) as response:
                status = getattr(response, "status", 200)
                if prev > 0 and status != 206:
                    prev = 0
                total_len: int | None = hf_file.size
                if total_len is None:
                    cl = response.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        total_len = prev + int(cl)

                action = "Resuming" if prev > 0 else "Downloading"
                print(
                    f"[package_inkling_vision_hf] {action} {hf_file.path} ({_format_bytes(total_len)})...",
                    file=stdout, flush=True,
                )
                mode = "ab" if prev > 0 else "wb"
                written = prev
                next_log = ((written // PROGRESS_STEP_BYTES) + 1) * PROGRESS_STEP_BYTES
                started = time.monotonic()
                with partial.open(mode) as fh:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                        if written >= next_log:
                            elapsed = max(time.monotonic() - started, 1e-6)
                            rate = (written - prev) / elapsed / (1024**2)
                            pct = f" ({100.0 * written / total_len:.1f}%)" if total_len else ""
                            print(
                                f"[package_inkling_vision_hf]   {hf_file.name}: "
                                f"{_format_bytes(written)}/{_format_bytes(total_len)}{pct} at {rate:.1f} MiB/s",
                                file=stdout, flush=True,
                            )
                            next_log = ((written // PROGRESS_STEP_BYTES) + 1) * PROGRESS_STEP_BYTES
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and prev > 0 and attempt == 0:
                partial.unlink(missing_ok=True)
                continue
            raise PackageError(
                f"Download failed (HTTP {exc.code}) for {hf_file.path} from {repo_id}@{revision}"
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise PackageError(f"Download failed for {hf_file.path}: {exc}") from exc

        if hf_file.size is not None and partial.stat().st_size != hf_file.size:
            raise PackageError(
                f"Incomplete download for {hf_file.path}: got {partial.stat().st_size} bytes, "
                f"expected {hf_file.size} bytes."
            )
        if verify_sha256 and hf_file.sha256:
            actual = sha256_file(partial)
            if actual != hf_file.sha256:
                partial.unlink(missing_ok=True)
                raise PackageError(
                    f"SHA-256 mismatch for {hf_file.path}: expected {hf_file.sha256}, got {actual}"
                )
        partial.replace(destination)
        return destination

    raise PackageError(f"Failed to download {hf_file.path} after retry")


def check_dependencies() -> None:
    if importlib.util.find_spec("zstandard") is None:
        raise PackageError(
            "Missing required Python package: zstandard. "
            "Install it (e.g. `pip install zstandard`) or run via `uv run --with zstandard`."
        )


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read a ``.safetensors`` header using pure Python stdlib."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise PackageError(f"Truncated safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > (100 << 20):
            raise PackageError(f"Invalid safetensors header length ({hdr_len}) in {path}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise PackageError(f"Truncated safetensors header in {path}")
    try:
        header = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackageError(f"Invalid JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise PackageError(f"Expected JSON object in safetensors header of {path}")
    return header, 8 + hdr_len


def build_strata_header_frame(
    *,
    profile: int,
    sections: Sequence[StrataSectionEntry],
    layout: str = DEFAULT_LAYOUT,
    flags: int = 0,
    tile_layout_id: int = 0,
) -> bytes:
    if len(sections) != STRATA_NUM_SECTIONS:
        raise ValueError(f"Expected {STRATA_NUM_SECTIONS} sections, got {len(sections)}")
    layout_16k = layout == "16k"
    frame = bytearray(STRATA_PAGE_4K)
    frame[0:8] = STRATA_MAGIC
    struct.pack_into("<IHH", frame, 8, flags, profile, STRATA_NUM_SECTIONS)
    pos = STRATA_TABLE_OFFSET_16K if layout_16k else STRATA_TABLE_OFFSET_4K
    if layout_16k:
        struct.pack_into("<H", frame, 0x10, tile_layout_id)
    for sec in sections:
        frame[pos : pos + STRATA_SECTION_SIZE] = sec.pack()
        pos += STRATA_SECTION_SIZE
    return bytes(frame)


def _probe_strata_table(
    frame: bytes, base: int, page: int, file_size: int
) -> tuple[list[StrataSectionEntry], bool, str]:
    secs = [
        StrataSectionEntry.unpack(
            frame[base + i * STRATA_SECTION_SIZE : base + (i + 1) * STRATA_SECTION_SIZE]
        )
        for i in range(STRATA_NUM_SECTIONS)
    ]
    why = ""
    aligned = True
    ids = True
    ranges = True
    live: list[tuple[int, int, int]] = []
    for i, s in enumerate(secs):
        if s.section_id != i:
            ids = False
            why = why or f"entry {i} has section_id {s.section_id}"
        if s.byte_length == 0:
            continue
        if s.file_offset % page != 0:
            aligned = False
            why = why or f"Section {i} is not {page // 1024} KiB aligned (offset {s.file_offset})"
        if s.file_offset < STRATA_PAGE_4K or (file_size and s.file_offset + s.byte_length > file_size):
            ranges = False
            why = why or f"Section {i} out of file bounds (offset {s.file_offset}, len {s.byte_length})"
        live.append((s.file_offset, s.file_offset + s.byte_length, i))
    live.sort()
    for (lo0, hi0, id0), (lo1, _, id1) in zip(live, live[1:]):
        if lo1 < hi0:
            ranges = False
            why = why or f"Sections {id0} and {id1} overlap"
            break
    strict = bool(live) and ids and aligned and ranges
    return secs, strict, why


def verify_vision_strata(path: Path, *, verify_hashes: bool = True) -> VerifiedVisionShardInfo:
    """Verify an Inkling-2-Mini ``.strata`` Vision shard (header, zstd manifest, tensors, SHA-256s)."""
    if not path.is_file():
        raise PackageError(f"Vision shard file not found: {path}")
    file_size = path.stat().st_size
    if file_size < STRATA_PAGE_4K:
        raise PackageError(f"Truncated .strata file ({file_size} bytes): {path}")

    with path.open("rb") as fh:
        frame = fh.read(STRATA_PAGE_4K)
        if frame[:8] != STRATA_MAGIC:
            raise PackageError(
                f"Invalid .strata magic in {path}: expected {STRATA_MAGIC!r}, got {frame[:8]!r}"
            )
        _flags, profile, num_sec = struct.unpack_from("<IHH", frame, 8)
        if num_sec != STRATA_NUM_SECTIONS:
            raise PackageError(f"Unexpected .strata num_sections={num_sec} in {path}")

        secs_4k, ok_4k, why_4k = _probe_strata_table(frame, STRATA_TABLE_OFFSET_4K, STRATA_PAGE_4K, file_size)
        secs_16k, ok_16k, why_16k = _probe_strata_table(frame, STRATA_TABLE_OFFSET_16K, STRATA_PAGE_16K, file_size)
        if ok_4k and ok_16k:
            raise PackageError(f"Ambiguous .strata header in {path}: valid as both 4 KiB and 16 KiB layout")
        if ok_16k:
            layout = "16k"
            sections = secs_16k
        elif ok_4k:
            layout = "4k"
            sections = secs_4k
        else:
            raise PackageError(
                f"Invalid .strata header in {path}: neither 4 KiB ({why_4k or 'no sections'}) "
                f"nor 16 KiB ({why_16k or 'no sections'})"
            )

        sec0 = sections[0]
        sec1 = sections[1]
        if sec0.byte_length == 0:
            raise PackageError(f"Missing Section 0 manifest in {path}")
        if sec1.byte_length == 0:
            raise PackageError(f"Missing Section 1 tensor arena in {path}")

        fh.seek(sec0.file_offset)
        sec0_raw = fh.read(sec0.byte_length)
        if len(sec0_raw) != sec0.byte_length:
            raise PackageError(f"Truncated Section 0 in {path}")
        if verify_hashes and hashlib.sha256(sec0_raw).digest() != sec0.sha256:
            raise PackageError(f"Section 0 SHA-256 mismatch in {path}")

        check_dependencies()
        import zstandard as zstd

        try:
            manifest_bytes = zstd.ZstdDecompressor().decompress(sec0_raw)
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except Exception as exc:
            raise PackageError(f"Failed to decode Section 0 manifest in {path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise PackageError(f"Section 0 manifest in {path} is not a JSON object")

        arch = str(manifest.get("arch") or "")
        if profile != STRATA_PROFILE_VISION_SHARD and arch != "inkling2_vision":
            raise PackageError(
                f"{path} is not an Inkling Vision shard (profile={profile}, arch={arch!r})"
            )

        tensors = manifest.get("tensors")
        if not isinstance(tensors, list) or not tensors:
            raise PackageError(f"Vision manifest in {path} has no tensors")

        tensor_names: set[str] = set()
        dtypes: set[str] = set()
        for entry in tensors:
            if not isinstance(entry, dict):
                raise PackageError(f"Malformed tensor entry in {path}")
            tname = str(entry.get("name") or "")
            dt = str(entry.get("dtype") or "")
            if dt not in SUPPORTED_VISION_DTYPES:
                raise PackageError(f"Unsupported vision tensor dtype {dt!r} for {tname!r} in {path}")
            off = int(entry.get("offset", -1))
            nbytes = int(entry.get("bytes", -1))
            if off < 0 or nbytes <= 0 or off + nbytes > sec1.byte_length:
                raise PackageError(
                    f"Tensor {tname!r} out of Section 1 bounds (offset={off}, bytes={nbytes}, "
                    f"sec1={sec1.byte_length}) in {path}"
                )
            tensor_names.add(tname)
            dtypes.add(SUPPORTED_VISION_DTYPES[dt])

        missing = [k for k in REQUIRED_VISION_TENSORS if k not in tensor_names]
        if missing:
            raise PackageError(f"Vision shard {path} is missing required tensor(s): {', '.join(missing)}")

        if verify_hashes:
            h1 = hashlib.sha256()
            fh.seek(sec1.file_offset)
            remaining = sec1.byte_length
            while remaining > 0:
                chunk = fh.read(min(SHA256_CHUNK_BYTES, remaining))
                if not chunk:
                    raise PackageError(f"Truncated Section 1 in {path}")
                h1.update(chunk)
                remaining -= len(chunk)
            if h1.digest() != sec1.sha256:
                raise PackageError(f"Section 1 SHA-256 mismatch in {path}")

    vc = manifest.get("vision_config") if isinstance(manifest.get("vision_config"), dict) else {}
    return VerifiedVisionShardInfo(
        layout=layout,
        profile=profile,
        arch=arch or "inkling2_vision",
        file_size=file_size,
        tensor_count=len(tensors),
        layers=int(vc.get("num_hidden_layers", 23)),
        hidden=int(vc.get("hidden_size", 1024)),
        out_hidden=int(vc.get("text_hidden_size", 2304)),
        patch=int(vc.get("native_patch_size", vc.get("patch_size", 20))),
        merge=int(vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2))),
        dtypes=frozenset(dtypes),
    )


def pack_vision_strata_from_safetensors(
    shard_paths: Sequence[Path],
    config_path: Path,
    out_path: Path,
    *,
    layout: str = DEFAULT_LAYOUT,
    out=None,
) -> VerifiedVisionShardInfo:
    """Pack all ``model.visual.*`` tensors from Hugging Face safetensors into a verified ``.strata`` Vision shard."""
    check_dependencies()
    import zstandard as zstd

    stdout = sys.stdout if out is None else out
    if layout not in LAYOUT_CHOICES:
        raise PackageError(f"Unsupported layout {layout!r}; expected one of: {', '.join(LAYOUT_CHOICES)}")

    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError(f"Failed to read config JSON {config_path}: {exc}") from exc
    vision_config = cfg.get("vision_config")
    if not isinstance(vision_config, dict):
        raise PackageError(f"{config_path} does not contain a 'vision_config' object")

    # Collect visual tensor metadata across shards in deterministic sorted order.
    plan: list[tuple[str, Path, int, str, list[int], int, int]] = []
    seen_names: set[str] = set()
    for shard in sorted(shard_paths):
        header, data_start = read_safetensors_header(shard)
        for name in sorted(header.keys()):
            if name == "__metadata__" or not name.startswith(VISION_TENSOR_PREFIX):
                continue
            if name in seen_names:
                raise PackageError(f"Duplicate visual tensor {name!r} across safetensors shards")
            meta = header[name]
            raw_dtype = str(meta.get("dtype") or "")
            norm_dtype = SUPPORTED_VISION_DTYPES.get(raw_dtype)
            if norm_dtype is None:
                raise PackageError(
                    f"Unsupported dtype {raw_dtype!r} for visual tensor {name!r} in {shard}; "
                    f"expected BF16, F16, or F32."
                )
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise PackageError(f"Invalid data_offsets for {name!r} in {shard}")
            begin, end = int(offsets[0]), int(offsets[1])
            if begin < 0 or end <= begin:
                raise PackageError(f"Invalid byte range [{begin}, {end}) for {name!r} in {shard}")
            shape = [int(d) for d in meta.get("shape", [])]
            plan.append((name, shard, data_start, norm_dtype, shape, begin, end - begin))
            seen_names.add(name)

    if not plan:
        raise PackageError(
            f"No '{VISION_TENSOR_PREFIX}*' tensors found in: {', '.join(str(p) for p in shard_paths)}"
        )
    missing = [k for k in REQUIRED_VISION_TENSORS if k not in seen_names]
    if missing:
        raise PackageError(f"Safetensors inputs are missing required vision tensor(s): {', '.join(missing)}")

    # Compute 64-byte aligned offsets within Section 1 and build Section 0 manifest first.
    tensor_entries: list[dict[str, Any]] = []
    sec1_cursor = 0
    for name, _shard, _ds, norm_dtype, shape, _begin, nbytes in plan:
        rem = sec1_cursor % 64
        if rem:
            sec1_cursor += 64 - rem
        tensor_entries.append({
            "name": name,
            "dtype": norm_dtype,
            "shape": shape,
            "offset": sec1_cursor,
            "bytes": nbytes,
        })
        sec1_cursor += nbytes

    manifest = {
        "format": "strata-v1.1-vision",
        "arch": "inkling2_vision",
        "vision_config": vision_config,
        "tensors": tensor_entries,
    }
    sec0_bytes = zstd.ZstdCompressor(level=3).compress(
        json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    )
    sec0_sha = hashlib.sha256(sec0_bytes).digest()

    page = STRATA_PAGE_16K if layout == "16k" else STRATA_PAGE_4K
    sec0_offset = page
    sec1_offset = _align(sec0_offset + len(sec0_bytes), page)

    print(
        f"[package_inkling_vision_hf] Packing {len(plan)} visual tensors "
        f"({_format_bytes(sec1_cursor)}, {layout} layout) -> {out_path.name}",
        file=stdout, flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sec1_hasher = hashlib.sha256()
    with out_path.open("wb") as out_fh:
        # Reserve header + padding up to Section 0
        out_fh.write(b"\x00" * sec0_offset)
        out_fh.write(sec0_bytes)
        if sec1_offset > out_fh.tell():
            out_fh.write(b"\x00" * (sec1_offset - out_fh.tell()))

        # Stream each visual tensor from its safetensors shard into Section 1
        open_shard: Path | None = None
        shard_fh = None
        written = 0
        try:
            for (name, shard, data_start, _dt, _shape, begin, nbytes), entry in zip(plan, tensor_entries):
                if open_shard != shard:
                    if shard_fh is not None:
                        shard_fh.close()
                    shard_fh = shard.open("rb")
                    open_shard = shard
                pad = entry["offset"] - written
                if pad > 0:
                    zeros = b"\x00" * pad
                    out_fh.write(zeros)
                    sec1_hasher.update(zeros)
                    written += pad
                assert shard_fh is not None
                shard_fh.seek(data_start + begin)
                left = nbytes
                while left > 0:
                    chunk = shard_fh.read(min(SHA256_CHUNK_BYTES, left))
                    if not chunk:
                        raise PackageError(f"Unexpected EOF reading {name!r} from {shard}")
                    out_fh.write(chunk)
                    sec1_hasher.update(chunk)
                    left -= len(chunk)
                    written += len(chunk)
        finally:
            if shard_fh is not None:
                shard_fh.close()

        assert written == sec1_cursor
        end_aligned = _align(sec1_offset + written, page)
        if end_aligned > out_fh.tell():
            out_fh.write(b"\x00" * (end_aligned - out_fh.tell()))

        sections = [
            StrataSectionEntry(sec0_offset, len(sec0_bytes), sec0_sha, section_id=0),
            StrataSectionEntry(sec1_offset, written, sec1_hasher.digest(), section_id=1),
            StrataSectionEntry(0, 0, b"\x00" * 32, section_id=2),
            StrataSectionEntry(0, 0, b"\x00" * 32, section_id=3),
            StrataSectionEntry(0, 0, b"\x00" * 32, section_id=4),
            StrataSectionEntry(0, 0, b"\x00" * 32, section_id=5),
        ]
        header_frame = build_strata_header_frame(
            profile=STRATA_PROFILE_VISION_SHARD,
            sections=sections,
            layout=layout,
        )
        out_fh.seek(0)
        out_fh.write(header_frame)

    return verify_vision_strata(out_path, verify_hashes=True)


def create_vision_zip(
    strata_path: Path,
    zip_path: Path,
    *,
    license_path: Path | None = None,
    zip_root: str = "",
    compress: bool = False,
    write_sha256: bool = True,
    out=None,
) -> Path:
    """Package the verified ``.strata`` vision shard (and optional LICENSE) into a ``.zip`` archive."""
    stdout = sys.stdout if out is None else out
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_name(zip_path.name + ".part")
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    prefix = zip_root.strip("/\\")

    def _arc(filename: str) -> str:
        return f"{prefix}/{filename}" if prefix else filename

    print(
        f"[package_inkling_vision_hf] Writing ZIP archive: {zip_path} "
        f"(compression={'deflated' if compress else 'stored'})",
        file=stdout, flush=True,
    )
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=compression, allowZip64=True) as zf:
            zf.write(strata_path, arcname=_arc(strata_path.name))
            if license_path is not None and license_path.is_file():
                zf.write(license_path, arcname=_arc(license_path.name))
        tmp_zip.replace(zip_path)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise

    print(
        f"[package_inkling_vision_hf] Wrote {zip_path} ({_format_bytes(zip_path.stat().st_size)})",
        file=stdout, flush=True,
    )
    if write_sha256:
        write_sha256_sidecar(zip_path, out=stdout)
    return zip_path


def _resolve_local_inputs(
    local_dir: Path,
    *,
    vision_file: str | None,
    config_file: str | None,
    name: str | None,
) -> tuple[str, Path | None, Path | None, list[Path], Path | None, str]:
    if not local_dir.is_dir():
        raise PackageError(f"--local-dir does not exist or is not a directory: {local_dir}")

    lic_path: Path | None = None
    for lic_name in PREFERRED_LICENSE_NAMES:
        cand = local_dir / lic_name
        if cand.is_file():
            lic_path = cand.resolve()
            break

    # Prebuilt .strata in local dir
    if vision_file:
        vp = (local_dir / vision_file).resolve()
        if not vp.is_file():
            raise PackageError(f"Vision shard file not found: {vp}")
        return "strata", vp, None, [], lic_path, _normalize_output_name(name, vp.name)

    for preferred in PREFERRED_VISION_STRATA_FILES:
        cand = local_dir / preferred
        if cand.is_file():
            return "strata", cand.resolve(), None, [], lic_path, _normalize_output_name(name, cand.name)

    # Otherwise pack from HF safetensors in local dir
    cfg_path = (local_dir / (config_file or "config.json")).resolve()
    if not cfg_path.is_file():
        raise PackageError(
            f"Neither an Inkling Vision .strata shard nor config.json was found in {local_dir}"
        )

    idx_path = local_dir / "model.safetensors.index.json"
    shards: list[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wm, dict):
            raise PackageError(f"Invalid weight_map in {idx_path}")
        shard_names = sorted({
            str(shard_name)
            for tensor_name, shard_name in wm.items()
            if str(tensor_name).startswith(VISION_TENSOR_PREFIX)
        })
        if not shard_names:
            raise PackageError(f"No '{VISION_TENSOR_PREFIX}*' entries found in {idx_path}")
        for sn in shard_names:
            sp = (local_dir / sn).resolve()
            if not sp.is_file():
                raise PackageError(f"Referenced visual safetensors shard not found: {sp}")
            shards.append(sp)
    else:
        shards = sorted(
            p.resolve()
            for p in local_dir.glob("*.safetensors")
            if p.name.lower() not in ("mtp.safetensors", "dflash2.safetensors")
        )
        if not shards:
            raise PackageError(f"No '*.safetensors' files found in {local_dir}")

    return "safetensors", None, cfg_path, shards, lic_path, _normalize_output_name(name, DEFAULT_VISION_FILENAME)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="package_inkling_vision_hf.py",
        description=(
            "Download the verified Inkling-2-Mini Vision .strata shard from Hugging Face, "
            "or pack one directly from Inkling-2-Mini Hugging Face safetensors."
        ),
    )
    src = ap.add_mutually_exclusive_group()
    src.add_argument(
        "--hf",
        "--model",
        dest="hf",
        default=DEFAULT_HF_REPO,
        metavar="URL_OR_REPO",
        help=(
            f"Hugging Face repo ID or URL (default: {DEFAULT_HF_REPO}@{DEFAULT_HF_REVISION}). "
            "Accepts either a Strata repo with a prebuilt Vision .strata shard or a safetensors repo "
            "such as thinkingmachines/Inkling-2-Mini."
        ),
    )
    src.add_argument(
        "--local-dir",
        default=None,
        metavar="DIR",
        help="Use a local directory containing either Vision .strata or HF safetensors + config.json.",
    )
    src.add_argument(
        "--verify",
        default=None,
        metavar="STRATA_PATH",
        help="Verify an existing Inkling Vision .strata shard and exit.",
    )
    ap.add_argument(
        "--revision",
        default=None,
        metavar="REV",
        help=(
            f"Hugging Face branch, tag, or commit (default: {DEFAULT_HF_REVISION} for "
            f"{DEFAULT_HF_REPO}, else 'main')."
        ),
    )
    ap.add_argument(
        "--vision-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to a prebuilt Vision .strata file.",
    )
    ap.add_argument(
        "--config-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to config.json when packing from safetensors.",
    )
    ap.add_argument(
        "--layout",
        choices=LAYOUT_CHOICES,
        default=DEFAULT_LAYOUT,
        help=f".strata header/section alignment when packing from safetensors (default: {DEFAULT_LAYOUT}).",
    )
    ap.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="Explicit output .strata (or .zip) path (default: <out-dir>/<filename>).",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="Output directory for the prepared .strata + .sha256 (default: ./dist).",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="Persistent directory for resumable Hugging Face downloads.",
    )
    ap.add_argument(
        "--name",
        "--model-name",
        dest="name",
        default=None,
        metavar="NAME",
        help=f"Override output filename (default: {DEFAULT_VISION_FILENAME}).",
    )
    ap.add_argument(
        "--zip",
        action="store_true",
        help="Also package the verified .strata shard (and LICENSE if present) into a .zip + .zip.sha256.",
    )
    ap.add_argument(
        "--keep-work",
        "--keep-strata",
        dest="keep_strata",
        action="store_true",
        help="When writing a .zip archive, keep the unpacked .strata file beside it.",
    )
    ap.add_argument(
        "--zip-root",
        default="",
        metavar="DIRNAME",
        help="Optional top-level folder name inside the ZIP when --zip is used (default: flat root).",
    )
    ap.add_argument(
        "--compress",
        action="store_true",
        help="Use ZIP_DEFLATED instead of ZIP_STORED when creating a ZIP archive.",
    )
    ap.add_argument(
        "--sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify HF LFS SHA-256 downloads, check pinned digests, and write <output>.sha256 (default: on).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve inputs and print the plan without downloading or writing files.",
    )
    ap.add_argument(
        "--token",
        default=None,
        metavar="TOKEN",
        help="Optional Hugging Face access token (defaults to HF_TOKEN / HUGGING_FACE_HUB_TOKEN).",
    )
    return ap


def run_package(
    args: argparse.Namespace,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    downloader: Callable[..., Path] = download_hf_file,
    check_deps: bool = True,
    out=None,
) -> int:
    stdout = sys.stdout if out is None else out

    if args.verify:
        if check_deps:
            check_dependencies()
        shard_path = Path(args.verify).resolve()
        info = verify_vision_strata(shard_path, verify_hashes=bool(args.sha256))
        print(
            f"[package_inkling_vision_hf] Verified {info.arch} ({info.layout} layout, profile={info.profile}): "
            f"{shard_path} ({info.tensor_count} tensors, {_format_bytes(info.file_size)}, "
            f"layers={info.layers}, hidden={info.hidden}, out_hidden={info.out_hidden}, "
            f"patch={info.patch}, merge={info.merge}, dtypes={','.join(sorted(info.dtypes))})",
            file=stdout, flush=True,
        )
        return 0

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "dist").resolve()
    explicit_out = Path(args.out).resolve() if args.out else None
    want_zip = bool(args.zip) or (explicit_out is not None and explicit_out.suffix.lower() == ".zip")

    resolved_hf: ResolvedHFVisionInputs | None = None
    local_mode: str | None = None
    local_strata: Path | None = None
    local_cfg: Path | None = None
    local_shards: list[Path] = []
    local_lic: Path | None = None

    if args.local_dir:
        local_mode, local_strata, local_cfg, local_shards, local_lic, output_name = _resolve_local_inputs(
            Path(args.local_dir).resolve(),
            vision_file=args.vision_file,
            config_file=args.config_file,
            name=args.name,
        )
        mode = local_mode
    else:
        spec = parse_hf_spec(args.hf, revision=args.revision)
        resolved_hf = resolve_hf_inputs(
            spec,
            tree_fetcher=tree_fetcher,
            vision_file=args.vision_file,
            config_file=args.config_file,
            name=args.name,
            token=args.token,
        )
        mode = resolved_hf.mode
        output_name = resolved_hf.output_name

    output_stem = output_name[:-7] if output_name.lower().endswith(".strata") else output_name
    if want_zip:
        out_zip = explicit_out if (explicit_out and explicit_out.suffix.lower() == ".zip") else (
            out_dir / f"{output_stem}.zip"
        ).resolve()
        out_strata = (
            explicit_out.with_name(output_name)
            if explicit_out and explicit_out.suffix.lower() == ".zip"
            else (explicit_out or (out_dir / output_name).resolve())
        )
        primary_output = out_zip
    else:
        out_zip = None
        out_strata = explicit_out if explicit_out is not None else (out_dir / output_name).resolve()
        primary_output = out_strata

    if not args.dry_run and not args.force:
        if primary_output.exists():
            raise PackageError(f"Output already exists: {primary_output}. Pass --force to overwrite.")
        if want_zip and args.keep_strata and out_strata.exists():
            raise PackageError(f"Output shard already exists: {out_strata}. Pass --force to overwrite.")

    if args.dry_run:
        if resolved_hf is not None:
            spec = resolved_hf.spec
            src = f"{spec.repo_id}@{spec.revision}" + (f"/{spec.subpath}" if spec.subpath else "")
            print(f"Hugging Face source: {src}", file=stdout)
            print(f"Source mode:         {resolved_hf.mode}", file=stdout)
            if resolved_hf.mode == "strata" and resolved_hf.vision_strata is not None:
                print(
                    f"Vision shard:        {resolved_hf.vision_strata.path} "
                    f"({_format_bytes(resolved_hf.vision_strata.size)})",
                    file=stdout,
                )
            else:
                if resolved_hf.config is not None:
                    print(
                        f"Config JSON:         {resolved_hf.config.path} "
                        f"({_format_bytes(resolved_hf.config.size)})",
                        file=stdout,
                    )
                if resolved_hf.index_json is not None:
                    print(f"Safetensors index:   {resolved_hf.index_json.path}", file=stdout)
                print(f"Safetensors files:   {len(resolved_hf.safetensors_files)}", file=stdout)
                print(f"Pack layout:         {args.layout}", file=stdout)
            print(
                f"License file:        {resolved_hf.license_file.path if resolved_hf.license_file else 'none'}",
                file=stdout,
            )
        else:
            print(f"Local source dir:    {Path(args.local_dir).resolve()}", file=stdout)
            print(f"Source mode:         {mode}", file=stdout)
            if local_strata is not None:
                print(f"Vision shard:        {local_strata}", file=stdout)
            else:
                print(f"Config JSON:         {local_cfg}", file=stdout)
                print(f"Visual shards:       {len(local_shards)}", file=stdout)
                print(f"Pack layout:         {args.layout}", file=stdout)
            print(f"License file:        {local_lic if local_lic else 'none'}", file=stdout)
        if want_zip:
            assert out_zip is not None
            print(f"Output ZIP:          {out_zip} (compress={bool(args.compress)})", file=stdout)
            if args.keep_strata:
                print(f"Kept vision shard:   {out_strata}", file=stdout)
        else:
            print(f"Output vision shard: {out_strata}", file=stdout)
        return 0

    if check_deps:
        check_dependencies()

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="strata-inkling-vision-hf-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        if want_zip and not args.keep_strata:
            strata_target = tmp_root / output_name
        else:
            strata_target = out_strata
            strata_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_strata = strata_target.with_name(strata_target.name + ".part")

        lic_local: Path | None = local_lic
        try:
            if resolved_hf is not None:
                spec = resolved_hf.spec
                cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (tmp_root / "downloads")
                dl_root = cache_dir / spec.repo_id.replace("/", "__") / spec.revision

                if want_zip and resolved_hf.license_file is not None:
                    lic_local = downloader(
                        spec.repo_id, spec.revision, resolved_hf.license_file,
                        dl_root / resolved_hf.license_file.path,
                        token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                    )

                if resolved_hf.mode == "strata":
                    assert resolved_hf.vision_strata is not None
                    hf_file = resolved_hf.vision_strata
                    if (
                        args.sha256
                        and spec.repo_id.lower() == DEFAULT_HF_REPO.lower()
                        and spec.revision == DEFAULT_HF_REVISION
                        and hf_file.name in PINNED_VISION_FILES
                    ):
                        pin_size, pin_sha = PINNED_VISION_FILES[hf_file.name]
                        hf_file = HFFile(path=hf_file.path, size=pin_size, sha256=pin_sha)
                    downloaded = downloader(
                        spec.repo_id, spec.revision, hf_file, dl_root / hf_file.path,
                        token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                    )
                    info = verify_vision_strata(downloaded, verify_hashes=bool(args.sha256))
                    shutil.copy2(downloaded, tmp_strata)
                    tmp_strata.replace(strata_target)
                else:
                    assert resolved_hf.config is not None
                    cfg_local = downloader(
                        spec.repo_id, spec.revision, resolved_hf.config,
                        dl_root / resolved_hf.config.path,
                        token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                    )
                    by_name = {f.name: f for f in resolved_hf.safetensors_files}
                    by_path = {f.path: f for f in resolved_hf.safetensors_files}
                    shards_to_fetch: list[HFFile] = []
                    if resolved_hf.index_json is not None:
                        idx_local = downloader(
                            spec.repo_id, spec.revision, resolved_hf.index_json,
                            dl_root / resolved_hf.index_json.path,
                            token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                        )
                        idx = json.loads(idx_local.read_text(encoding="utf-8"))
                        wm = idx.get("weight_map") if isinstance(idx, dict) else None
                        if not isinstance(wm, dict):
                            raise PackageError(f"Invalid weight_map in {idx_local}")
                        needed = sorted({
                            str(sn) for tn, sn in wm.items() if str(tn).startswith(VISION_TENSOR_PREFIX)
                        })
                        if not needed:
                            raise PackageError(
                                f"No '{VISION_TENSOR_PREFIX}*' entries found in {resolved_hf.index_json.path}"
                            )
                        for sn in needed:
                            cand = by_path.get(sn) or by_name.get(sn.rsplit("/", 1)[-1])
                            if cand is None:
                                raise PackageError(
                                    f"Visual shard {sn!r} listed in index was not found in {spec.repo_id}@{spec.revision}"
                                )
                            shards_to_fetch.append(cand)
                    else:
                        shards_to_fetch = list(resolved_hf.safetensors_files)

                    shard_locals = [
                        downloader(
                            spec.repo_id, spec.revision, sf, dl_root / sf.path,
                            token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                        )
                        for sf in shards_to_fetch
                    ]
                    info = pack_vision_strata_from_safetensors(
                        shard_locals, cfg_local, tmp_strata, layout=str(args.layout), out=stdout,
                    )
                    tmp_strata.replace(strata_target)
            else:
                if local_mode == "strata":
                    assert local_strata is not None
                    info = verify_vision_strata(local_strata, verify_hashes=bool(args.sha256))
                    if local_strata.resolve() != strata_target.resolve():
                        shutil.copy2(local_strata, tmp_strata)
                        tmp_strata.replace(strata_target)
                else:
                    assert local_cfg is not None
                    info = pack_vision_strata_from_safetensors(
                        local_shards, local_cfg, tmp_strata, layout=str(args.layout), out=stdout,
                    )
                    tmp_strata.replace(strata_target)
        except BaseException:
            tmp_strata.unlink(missing_ok=True)
            raise

        elapsed = time.monotonic() - started
        print(
            f"[package_inkling_vision_hf] Verified {info.arch} ({info.layout} layout): {strata_target} "
            f"({info.tensor_count} tensors, {_format_bytes(info.file_size)} in {elapsed:.1f}s)",
            file=stdout, flush=True,
        )

        if want_zip:
            assert out_zip is not None
            create_vision_zip(
                strata_target,
                out_zip,
                license_path=lic_local,
                zip_root=str(args.zip_root or ""),
                compress=bool(args.compress),
                write_sha256=bool(args.sha256),
                out=stdout,
            )
            if args.keep_strata and args.sha256:
                write_sha256_sidecar(strata_target, out=stdout)
        else:
            if args.sha256:
                write_sha256_sidecar(strata_target, out=stdout)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        return run_package(args)
    except PackageError as exc:
        print(f"[package_inkling_vision_hf] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
