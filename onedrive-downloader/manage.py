#!/usr/bin/env python3
"""
Download or sync all files from a OneDrive personal shared folder (recursively).

No login or API key required. The folder has been migrated to SharePoint
Online, so the old anonymous api.onedrive.com endpoints return 401. Instead we
replicate what the OneDrive web app does:

  1. Mint an anonymous "Badger" token from api-badgerp.svc.ms.
  2. Resolve the share link to a driveItem, passing `Prefer: autoredeem` so the
     anonymous token is granted access to the shared folder.
  3. Walk the folder tree via the /children endpoint (paginated).
  4. Download every file via its pre-authenticated @content.downloadUrl,
     mirroring the folder structure locally.

Sync is one-way (remote to local). A file is downloaded if it is missing locally, or if the remote copy was
modified after the local copy and differs in size or is newer. Downloaded files get the remote modification
time, so later runs detect remote edits. A local file that differs from the remote and is newer than it is
reported as a conflict and left alone. Local files absent from the remote are reported, never deleted.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http import HTTPStatus
from pathlib import Path

OUTPUT_DIR = "./data"

API = "https://my.microsoftpersonalcontent.com/_api/v2.0"
BADGER_TOKEN_URL = "https://api-badgerp.svc.ms/v1.0/token"  # noqa: S105  # non-password
BADGER_APP_ID = "00000000-0000-0000-0000-0000481710a4"  # OneDrive web app id

MAX_RETRIES = 6
TRANSIENT_STATUS = {429, 500, 502, 503, 504}

# Fields requested per item; @content.downloadUrl is the anonymous download link.
SELECT = "id,name,size,folder,file,lastModifiedDateTime,@content.downloadUrl"

# Local files that are never reported as absent from the remote.
IGNORE = {".DS_Store", "Icon\r"}


def _request(url, *, data=None, headers=None, method=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)  # noqa: S310
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def _backoff(attempt, error):
    """Sleep before retrying a transient failure, honouring Retry-After."""
    delay = min(60, 2**attempt)
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            delay = max(delay, int(retry_after))
    print(f"  ...transient {error}; retrying in {delay}s", file=sys.stderr)
    time.sleep(delay)


class OneDrive:
    """Anonymous client for a OneDrive shared folder; holds the Badger token across requests."""

    def __init__(self):
        self.token = None

    def mint_token(self):
        """Get a fresh anonymous Badger token."""
        resp = _request(
            BADGER_TOKEN_URL,
            data=json.dumps({"appId": BADGER_APP_ID}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self.token = json.loads(resp.read())["token"]
        return self.token

    def api_get(self, url, *, data=None, method=None, prefer=None):
        """GET/POST an API endpoint, re-minting on 401 and backing off on throttling."""
        for attempt in range(MAX_RETRIES):
            headers = {
                "Authorization": "Badger " + self.token,
                "Accept": "application/json",
                "Referer": "https://onedrive.live.com/",
            }
            if prefer:
                headers["Prefer"] = prefer
            try:
                resp = _request(url, data=data, headers=headers, method=method)
                return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code == HTTPStatus.UNAUTHORIZED:
                    self.mint_token()
                    continue
                if e.code in TRANSIENT_STATUS and attempt < MAX_RETRIES - 1:
                    _backoff(attempt, e)
                    continue
                raise
            except OSError as e:
                if attempt < MAX_RETRIES - 1:
                    _backoff(attempt, e)
                    continue
                raise
        return None

    def list_children(self, drive_id, item_id):
        """Yield all child items of a folder, following pagination."""
        select = urllib.parse.quote(SELECT, safe=",@")
        url = f"{API}/drives/{drive_id}/items/{item_id}/children?$top=200&$select={select}"
        while url:
            page = self.api_get(url)
            yield from page.get("value", [])
            url = page.get("@odata.nextLink")

    def walk(self, drive_id, item_id, rel_dir=Path()):
        """Yield (relative path, item) for every file under a folder."""
        for item in self.list_children(drive_id, item_id):
            if "folder" in item:
                yield from self.walk(drive_id, item["id"], rel_dir / item["name"])
            else:
                yield rel_dir / item["name"], item


def remote_mtime(item):
    return datetime.fromisoformat(item["lastModifiedDateTime"]).timestamp()


def compare(dest, item):
    """Return "new", "same", "changed" (remote is newer) or "conflict" (local is newer and differs)."""
    if not dest.exists():
        return "new"
    stat = dest.stat()
    mtime = remote_mtime(item)
    # Allow for filesystems with coarse timestamps.
    if stat.st_mtime + 2 < mtime:
        return "changed"
    if stat.st_size == item.get("size"):
        return "same"
    if abs(stat.st_mtime - mtime) <= 2:  # noqa: PLR2004
        return "changed"
    return "conflict"


def download(url, dest, mtime):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(MAX_RETRIES):
        try:
            with _request(url, headers={"Referer": "https://onedrive.live.com/"}) as resp, tmp.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            if e.code in TRANSIENT_STATUS and attempt < MAX_RETRIES - 1:
                _backoff(attempt, e)
                continue
            raise
        except OSError as e:
            if attempt < MAX_RETRIES - 1:
                _backoff(attempt, e)
                continue
            raise
        else:
            os.utime(tmp, (mtime, mtime))
            tmp.replace(dest)
            return


def sync(client, drive_id, item_id, output_dir, *, force, dry_run):
    stats = dict.fromkeys(("new", "changed", "same", "conflict", "failed"), 0)
    remote_paths = set()
    verb = "would download" if dry_run else "download"

    for rel_path, item in client.walk(drive_id, item_id):
        remote_paths.add(rel_path)
        dest = output_dir / rel_path
        status = compare(dest, item)
        if force and status in {"same", "conflict"}:
            status = "changed"
        stats[status] += 1
        if status == "same":
            continue
        if status == "conflict":
            print(f"  CONFLICT (local is newer and differs; use --force to overwrite): {rel_path}")
            continue
        print(f"  {verb} ({status}): {rel_path} ({item.get('size', 0):,} bytes)")
        if dry_run:
            continue
        url = item.get("@content.downloadUrl")
        if not url:
            print(f"  WARN no downloadUrl: {rel_path}")
            stats["failed"] += 1
            continue
        download(url, dest, remote_mtime(item))

    local_only = sorted(
        path.relative_to(output_dir)
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.name not in IGNORE
        and not path.name.endswith(".part")
        and path.relative_to(output_dir) not in remote_paths
    )
    for path in local_only:
        print(f"  local only: {path}")

    return stats, len(local_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("share_url", help="a OneDrive personal share link (1drv.ms/...)")
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--force", action="store_true", help="re-download all files, overwriting local changes")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, without downloading")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = OneDrive()
    print("Minting anonymous token...")
    client.mint_token()
    print("Resolving share link...")
    encoded = base64.b64encode(args.share_url.encode()).decode().rstrip("=")
    share_id = "u!" + encoded.replace("+", "-").replace("/", "_")
    endpoint = f"{API}/shares/{share_id}/driveitem?$select=id,name,parentReference"
    item = client.api_get(endpoint, data=b"", method="POST", prefer="autoredeem")
    drive_id, item_id = item["parentReference"]["driveId"], item["id"]
    print(f"Root folder: {item.get('name')!r}  (drive {drive_id}, item {item_id})")

    try:
        stats, local_only = sync(client, drive_id, item_id, output_dir, force=args.force, dry_run=args.dry_run)
    except KeyboardInterrupt:
        sys.exit("\nInterrupted.")

    print(
        f"\nDone. {stats['new']} new, {stats['changed']} changed, {stats['same']} unchanged, "
        f"{stats['conflict']} conflict(s), {stats['failed']} failed, {local_only} local only."
    )


if __name__ == "__main__":
    main()
