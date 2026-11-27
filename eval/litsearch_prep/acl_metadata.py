"""Pinned ACL Anthology XML metadata; standard library only, no model calls."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

REPOSITORY = "https://github.com/acl-org/acl-anthology"
LICENSE_POLICY = "https://aclanthology.org/faq/copyright/"
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
MAX_XML_BYTES = 32 * 1024 * 1024


class ACLMetadataError(ValueError):
    """A source snapshot or exact identifier mapping is not trustworthy."""


def _revision(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ACLMetadataError("ACL revision must be a full Git commit SHA")
    return value


def normalize_acl_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ACLMetadataError("ACL ID is missing")
    value = value.strip()
    if "://" in value:
        url = urlsplit(value)
        if url.scheme not in ("http", "https") or url.hostname not in (
            "aclanthology.org",
            "www.aclanthology.org",
            "aclweb.org",
            "www.aclweb.org",
        ):
            raise ACLMetadataError("Not an ACL Anthology identifier URL")
        value = unquote(url.path).strip("/")
        if value.startswith("anthology/"):
            value = value[len("anthology/") :]
        value = re.sub(r"\.(?:pdf|bib|xml|html)$", "", value)
    if re.fullmatch(r"[A-Za-z]\d{2}-\d{4}", value):
        return value[:3].upper() + value[3:]
    if re.fullmatch(r"\d{4}\.[a-z0-9]+-[a-z0-9][a-z0-9-]*\.\d+", value):
        return value
    raise ACLMetadataError("Unsupported ACL paper identifier")


def acl_collection(acl_id):
    return normalize_acl_id(acl_id).split("-", 1)[0]


def _xml_id(collection, volume, number):
    if not re.fullmatch(r"\d+", number):
        raise ACLMetadataError("Expected a numeric ACL paper number")
    if re.fullmatch(r"[A-Z]\d{2}", collection):
        if not re.fullmatch(r"\d+", volume):
            raise ACLMetadataError("Expected a numeric legacy volume")
        wide_volume = (
            collection.startswith("W")
            or collection == "C69"
            or (collection == "D19" and 50 <= int(volume) <= 66)
        )
        volume_width = 2 if wide_volume else 1
        paper_width = 4 - volume_width
        if int(volume) >= 10**volume_width or int(number) >= 10**paper_width:
            raise ACLMetadataError("Legacy ACL volume/paper number exceeds its width")
        return f"{collection}-{int(volume):0{volume_width}d}{int(number):0{paper_width}d}"
    return normalize_acl_id(f"{collection}-{volume}.{int(number)}")


def _text(node):
    if node is None:
        return ""

    def raw_text(element):
        pieces = [element.text or ""]
        for child in element:
            if isinstance(child.tag, str):
                pieces.append(" " if child.tag in ("par", "br") else raw_text(child))
            pieces.append(child.tail or "")
        return "".join(pieces)

    return " ".join(unicodedata.normalize("NFC", raw_text(node)).split())


def collection_records(body, expected_collection):
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        raise ACLMetadataError("DTD/entity declarations are not accepted in ACL metadata")
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.fromstring(body, parser=parser)
    except ET.ParseError as exc:
        raise ACLMetadataError("Malformed ACL XML") from exc
    if root.tag != "collection" or root.get("id") != expected_collection:
        raise ACLMetadataError("ACL XML collection differs from its source filename")
    for volume in root.findall("volume"):
        volume_id = volume.get("id", "")
        for paper in volume:
            if paper.tag not in ("paper", "frontmatter"):
                continue
            number = "0" if paper.tag == "frontmatter" else paper.get("id", "")
            acl_id = _xml_id(expected_collection, volume_id, number)
            for child in paper:
                if child.tag is ET.Comment:
                    match = re.fullmatch(
                        r"\s*https://aclanthology\.org/([^/]+)/?\s*", child.text or ""
                    )
                    if match and normalize_acl_id(match[1]) != acl_id:
                        raise ACLMetadataError("ACL canonical URL comment conflicts with XML IDs")
            element = "paper/title"
            title = _text(paper.find("title"))
            if paper.tag == "frontmatter":
                title = _text(volume.find("meta/booktitle"))
                element = "volume/meta/booktitle_for_frontmatter"
            yield {
                "acl_id": acl_id,
                "title": title,
                "doi": _text(paper.find("doi")) or None,
                "source_element": element,
            }


def fetch_acl_snapshot(revision, *, raw_root="data/raw/acl_anthology", opener=urlopen):
    revision = _revision(revision)
    directory = Path(raw_root).resolve() / revision
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "source.tar.gz"
    manifest_path = directory / "snapshot.json"
    url = f"https://codeload.github.com/acl-org/acl-anthology/tar.gz/{revision}"
    if archive.exists() or manifest_path.exists():
        manifest = load_acl_snapshot(directory)
        return {**manifest, "directory": str(directory), "reused": True}
    temporary = directory / "source.tar.gz.part"
    if temporary.exists():
        raise ACLMetadataError("An incomplete source download exists; inspect it before restarting")
    digest, size = hashlib.sha256(), 0
    request = Request(url, headers={"User-Agent": "CiteLode-course-project/0.1"})
    try:
        with opener(request, timeout=45) as response, temporary.open("xb") as stream:
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > MAX_ARCHIVE_BYTES:
                raise ACLMetadataError("ACL source archive exceeds the 200 MiB download budget")
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > MAX_ARCHIVE_BYTES:
                    raise ACLMetadataError("ACL source archive exceeds the 200 MiB download budget")
                digest.update(block)
                stream.write(block)
        temporary.rename(archive)
    except BaseException:
        # Only remove this function's own partial file inside the resolved snapshot.
        if temporary.resolve().parent == directory.resolve() and temporary.is_file():
            temporary.unlink()
        raise
    manifest = {
        "schema_version": "1.0",
        "repository": REPOSITORY,
        "revision": revision,
        "archive_url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_bytes": size,
        "archive_sha256": digest.hexdigest(),
        "archive_mtime_ns": archive.stat().st_mtime_ns,
        "license_policy_url": LICENSE_POLICY,
        "verification": "archive SHA256 computed during download; no per-XML rehash",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {**manifest, "directory": str(directory), "reused": False}


def load_acl_snapshot(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ACLMetadataError("Unsupported ACL source snapshot manifest")
    revision = _revision(manifest.get("revision"))
    archive = directory / "source.tar.gz"
    stat = archive.stat()
    if manifest.get("repository") != REPOSITORY or (stat.st_size, stat.st_mtime_ns) != (
        manifest.get("archive_bytes"),
        manifest.get("archive_mtime_ns"),
    ):
        raise ACLMetadataError("ACL cached snapshot size/mtime or repository differs")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("archive_sha256", "")):
        raise ACLMetadataError("ACL snapshot has no recorded archive fingerprint")
    if (
        manifest.get("archive_url")
        != f"https://codeload.github.com/acl-org/acl-anthology/tar.gz/{revision}"
    ):
        raise ACLMetadataError("ACL snapshot URL is not bound to its revision")
    return manifest


def index_acl_targets(directory, targets):
    """Stream the archive, parsing only collections needed by exact ACL IDs."""
    directory = Path(directory).resolve()
    manifest = load_acl_snapshot(directory)
    wanted = set(targets)
    collections = {acl_collection(value) for value in wanted}
    records, visited, ambiguous = {}, set(), set()
    expanded_bytes = 0
    prefix = f"acl-anthology-{manifest['revision']}"
    with tarfile.open(directory / "source.tar.gz", "r|gz") as archive:
        for member in archive:
            expanded_bytes += member.size
            if expanded_bytes > 2 * 1024**3:
                raise ACLMetadataError("ACL archive exceeds the 2 GiB expanded-size budget")
            parts = PurePosixPath(member.name).parts
            if (
                len(parts) != 4
                or parts[:3] != (prefix, "data", "xml")
                or not parts[3].endswith(".xml")
            ):
                continue
            collection = parts[3][:-4]
            if collection not in collections:
                continue
            if not member.isfile() or member.size > MAX_XML_BYTES or collection in visited:
                raise ACLMetadataError("ACL XML member is duplicated, non-regular, or oversized")
            visited.add(collection)
            with archive.extractfile(member) as stream:
                body = stream.read(MAX_XML_BYTES + 1)
            for record in collection_records(body, collection):
                aid = record["acl_id"]
                if aid not in wanted:
                    continue
                record["source_path"] = "/".join(parts[1:])
                if aid in records and records[aid] != record:
                    ambiguous.add(aid)
                records[aid] = record
    return records, {
        "required_collections": len(collections),
        "parsed_collections": len(visited),
        "missing_collections": sorted(collections - visited),
        "ambiguous_acl_ids": sorted(ambiguous),
        "expanded_archive_bytes": expanded_bytes,
    }
