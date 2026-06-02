#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Protein Diffraction Image Server – API upload client
=====================================================
Automates dataset submission using the REST API.

This client prefers zstd (.tar.zst) compression when the optional
`zstandard` Python package is installed. If zstandard is not available
the client falls back to creating a bzip2-compressed tar archive
(.tar.bz2).

Workflow
--------
1. Authenticate  → obtain a persistent auth token
2. (optional) Browse available synchrotrons/beamlines
3. Compress your raw data directory (zstd if available, otherwise bz2)
4. Upload the compressed archive
5. Confirm / submit with metadata (PDB code, title, authors, equipment)
6. Poll for processing status

Requirements
------------
    pip install requests

Optional
--------
    pip install zstandard  # for better compression and smaller uploads

Usage examples
--------------
# Full automated submission
python api_upload_client.py \
    --server https://proteindiffraction.org \
    --email mytest@test.com --password test1234 \
    --path ./my_raw_data/ \
    --pdb 1ABC \
    --title "High-resolution structure of protein X" \
    --authors "Smith J., Doe A." \
    --equipment-other "Rigaku MicroMax-007 home source"
     submit

# If you're submitting the PDB then "title", "authors" and "equipment-other" are optional.

# List your submissions
python api_upload_client.py \
    --server https://proteindiffraction.org \
    --email mytest@test.com --password test1234
    list

# Check status of one submission  (--token can go before OR after the subcommand)
python api_upload_client.py --server https://proteindiffraction.org \
    --email mytest@test.com --password test1234 \
    --token <upload-token>
    status

# List available beamlines/synchrotrons
python api_upload_client.py \
    --server https://proteindiffraction.org \
    --email mytest@test.com --password test1234
    equipment
"""

import argparse
import io
import os
import sys
import tarfile
import tempfile
import time
import json

try:
    import requests
except ImportError:
    sys.exit("requests is required: pip install requests")

try:
    import zstandard
    _HAVE_ZSTD = True
except ImportError:
    zstandard = None
    _HAVE_ZSTD = False


# ──────────────────────────────────────────────────────────────────────────────
# API client
# ──────────────────────────────────────────────────────────────────────────────

class ProteinDiffractionClient:
    """Thin wrapper around the Protein Diffraction Image Server REST API."""

    def __init__(self, server: str):
        self.server = server.rstrip('/')
        self.token: str | None = None
        self.session = requests.Session()

    # ── authentication ────────────────────────────────────────────────────────

    def login(self, username: str, password: str) -> str:
        """Exchange credentials for an API token. Token is reusable."""
        resp = self.session.post(
            f'{self.server}/api/v1/auth/token/',
            data={'username': username, 'password': password},
            timeout=30,
        )
        resp.raise_for_status()
        self.token = resp.json()['token']
        self.session.headers.update({'Authorization': f'Token {self.token}'})
        print(f'[auth] Logged in. Token: {self.token[:8]}…')
        return self.token

    # ── helpers ───────────────────────────────────────────────────────────────

    def _require_auth(self):
        if not self.token:
            raise RuntimeError('Call login() first.')

    # ── equipment lookup ──────────────────────────────────────────────────────

    def get_equipment(self) -> list:
        """Return list of synchrotrons with their beamlines."""
        self._require_auth()
        resp = self.session.get(f'{self.server}/api/v1/equipment/', timeout=30)
        resp.raise_for_status()
        return resp.json()

    # ── upload ────────────────────────────────────────────────────────────────

    def upload(
        self,
        archive_path: str,
        dataset_type: str = 'pdb',
        chunk_size_mb: int = 64,
    ) -> dict:
        """
        Upload *archive_path* to the server.

        The file may be a plain tar/tar.gz/tar.bz2/zip **or** a zstd-compressed
        archive (*.tar.zst).  Both are accepted.

        Returns the server response dict containing ``token``, ``pdbid``, etc.
        """
        self._require_auth()
        file_size = os.path.getsize(archive_path)
        filename = os.path.basename(archive_path)
        print(f'[upload] Uploading {filename} ({file_size / 1e6:.1f} MB) …')

        with open(archive_path, 'rb') as fh:
            resp = self.session.post(
                f'{self.server}/api/v1/upload/',
                files={'dataset_file': (filename, fh, 'application/octet-stream')},
                data={'dataset_type': dataset_type},
                timeout=None,  # Large files can take a while
            )

        if not resp.ok:
            _die(resp)
        result = resp.json()
        print(f'[upload] Done. token={result["token"][:8]}… pdbid={result.get("pdbid")}')
        return result

    # ── submit ────────────────────────────────────────────────────────────────

    def submit(
        self,
        token: str,
        pdb_code: str | None,
        project_title: str,
        project_authors: str,
        dataset_type: str = 'pdb',
        synchrotron_id: int | None = None,
        beamline_id: int | None = None,
        equipment_other: str | None = None,
    ) -> dict:
        """Confirm the upload and trigger background processing."""
        self._require_auth()
        payload = {
            'token': token,
            'dataset_type': dataset_type,
            'project_title': project_title,
            'project_authors': project_authors,
        }
        if pdb_code:
            payload['pdb_code'] = pdb_code
        if synchrotron_id and beamline_id:
            payload['synchrotron_id'] = synchrotron_id
            payload['beamline_id'] = beamline_id
        if equipment_other:
            payload['equipment_other'] = equipment_other

        resp = self.session.post(
            f'{self.server}/api/v1/submit/',
            json=payload,
            timeout=60,
        )
        if not resp.ok:
            _die(resp)
        result = resp.json()
        print(f'[submit] Status: {result["status"]}')
        return result

    # ── status polling ────────────────────────────────────────────────────────

    def get_status(self, token: str) -> dict:
        """Retrieve the current processing status of a submission."""
        self._require_auth()
        resp = self.session.get(
            f'{self.server}/api/v1/submissions/{token}/',
            timeout=30,
        )
        if not resp.ok:
            _die(resp)
        return resp.json()

    def poll_until_done(self, token: str, interval_s: int = 30) -> dict:
        """
        Block until the submission leaves the 'submitted'/'pending' state.
        Returns the final status dict.
        """
        terminal_states = {'validated', 'published', 'error_no_data',
                           'inconsistent_datasets', 'header_not_readable',
                           'publish_without_metadata'}
        while True:
            info = self.get_status(token)
            st = info.get('status', 'unknown')
            print(f'[poll]  status={st}')
            if st in terminal_states:
                return info
            time.sleep(interval_s)

    # ── list ──────────────────────────────────────────────────────────────────

    def list_submissions(self) -> list:
        """List all submissions for the authenticated user."""
        self._require_auth()
        resp = self.session.get(f'{self.server}/api/v1/submissions/', timeout=30)
        resp.raise_for_status()
        return resp.json()

    # ── delete ────────────────────────────────────────────────────────────────

    def delete_submission(self, token: str) -> bool:
        """Delete an uploaded-but-not-yet-submitted file. Returns True on success."""
        self._require_auth()
        resp = self.session.delete(
            f'{self.server}/api/v1/submissions/{token}/',
            timeout=30,
        )
        if resp.status_code == 204:
            return True
        _die(resp)


# ──────────────────────────────────────────────────────────────────────────────
# Compression helpers
# ──────────────────────────────────────────────────────────────────────────────

def compress_directory(src_path: str, dest_path: str | None = None,
                       level: int = 3, format: str = 'auto') -> str:
    """
    Create a compressed tar archive of *src_path*.

    If the optional zstandard module is installed this creates a `.tar.zst`
    archive using zstd. Otherwise it falls back to a bzip2-compressed
    `.tar.bz2` archive.

    Parameters
    ----------
    src_path   : directory or file to compress
    dest_path  : output path (default: <src_path>.tar.zst or .tar.bz2 in same parent dir)
    level      : compression level (zstd: 1–22, bz2: 1–9). Default 3.

    Returns the path of the created archive.
    """
    src_path = os.path.abspath(src_path)
    base = os.path.basename(src_path.rstrip('/'))
    if dest_path is None:
        if format == 'zst':
            ext = '.tar.zst'
        elif format == 'bz2':
            ext = '.tar.bz2'
        else:
            ext = '.tar.zst' if _HAVE_ZSTD else '.tar.bz2'
        dest_path = os.path.join(os.path.dirname(src_path), f'{base}{ext}')

    print(f'[compress] {src_path} → {dest_path} (level={level})')

    # Decide which format to use
    use_zstd = False
    if format == 'zst':
        if not _HAVE_ZSTD:
            raise RuntimeError('zstandard requested but not available')
        use_zstd = True
    elif format == 'bz2':
        use_zstd = False
    else:  # auto
        use_zstd = _HAVE_ZSTD

    if use_zstd:
        # zstandard streaming tar (same behaviour as before)
        cctx = zstandard.ZstdCompressor(level=level)
        with open(dest_path, 'wb') as fh_out:
            with cctx.stream_writer(fh_out) as compressor:
                with tarfile.open(fileobj=compressor, mode='w|') as tar:
                    tar.add(src_path, arcname=base)
    else:
        # Fallback: create a bzip2-compressed tar archive. tarfile supports
        # compresslevel argument (1-9) for bz2; clamp level to 1-9.
        clamped = max(1, min(9, int(level)))
        with tarfile.open(dest_path, mode='w:bz2', compresslevel=clamped) as tar:
            tar.add(src_path, arcname=base)

    size_mb = os.path.getsize(dest_path) / 1e6
    orig_mb = _dir_size(src_path) / 1e6
    ratio = orig_mb / size_mb if size_mb else 0
    print(f'[compress] {orig_mb:.1f} MB → {size_mb:.1f} MB  (ratio {ratio:.1f}x)')
    return dest_path


def _dir_size(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def _die(resp: requests.Response):
    try:
        detail = resp.json()
    except Exception:
        detail = resp.text
    sys.exit(f'[error] HTTP {resp.status_code}: {detail}')


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Protein Diffraction Image Server – API client',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ── global options (can appear before OR after the subcommand) ────────────
    p.add_argument('--server', default='https://proteindiffraction.org',
                   help='Base URL of the server (default: https://proteindiffraction.org)')
    p.add_argument('--email', required=True, help='Account e-mail address')
    p.add_argument('--password', required=True, help='Account password')

    # These can be placed before or after the subcommand name.
    # Using SUPPRESS prevents the global default from overriding a value
    # explicitly passed after the subcommand.
    g = p  # alias – add directly to the main parser
    g.add_argument('--token', default=argparse.SUPPRESS, metavar='TOKEN',
                   help='Upload token (status / delete)')
    g.add_argument('--path', default=argparse.SUPPRESS, metavar='PATH',
                   help='Path to directory or archive (submit / upload)')
    g.add_argument('--pdb', dest='pdb_code', default=argparse.SUPPRESS,
                   metavar='PDB',
                   help='4-letter PDB accession code (submit)')
    g.add_argument('--title', dest='project_title', default=argparse.SUPPRESS,
                   metavar='TITLE',
                   help='Project title ≥10 chars (submit)')
    g.add_argument('--authors', dest='project_authors', default=argparse.SUPPRESS,
                   metavar='AUTHORS',
                   help='Author list, e.g. "Smith J., Doe A." (submit)')
    g.add_argument('--dataset-type', dest='dataset_type',
                   default=argparse.SUPPRESS, choices=['pdb', 'other'],
                   help='Dataset type: pdb (default) or other')
    g.add_argument('--synchrotron-id', dest='synchrotron_id', type=int,
                   default=argparse.SUPPRESS,
                   help='Synchrotron ID from /api/v1/equipment/')
    g.add_argument('--beamline-id', dest='beamline_id', type=int,
                   default=argparse.SUPPRESS,
                   help='Beamline ID from /api/v1/equipment/')
    g.add_argument('--equipment-other', dest='equipment_other',
                   default=argparse.SUPPRESS,
                   help='Free-text equipment description')
    g.add_argument('--compress-level', dest='compress_level', type=int,
                   default=argparse.SUPPRESS,
                   help='Compression level (zstd 1-22 or bz2 1-9). Default: 3')
    g.add_argument('--archive-ext', dest='archive_ext', choices=['auto', 'zst', 'bz2'],
                   default=argparse.SUPPRESS,
                   help="Archive format to create: 'auto' (prefer zst), 'zst' or 'bz2'")
    g.add_argument('--keep-archive', dest='keep_archive',
                   action='store_true', default=argparse.SUPPRESS,
                   help='Keep the created archive file after upload')
    g.add_argument('--poll', action='store_true', default=argparse.SUPPRESS,
                   help='Poll for processing status after submission / status check')

    sub = p.add_subparsers(dest='command', required=True)

    # ── submit ────────────────────────────────────────────────────────────────
    s = sub.add_parser('submit', help='Compress, upload and submit a dataset')
    s.add_argument('--path', default=argparse.SUPPRESS, metavar='PATH',
                   help='Path to directory or archive to upload')
    s.add_argument('--pdb', dest='pdb_code', default=argparse.SUPPRESS,
                   metavar='PDB', help='PDB accession code (e.g. 1ABC)')
    s.add_argument('--title', dest='project_title', default=argparse.SUPPRESS,
                   metavar='TITLE', help='Project title (≥10 chars)')
    s.add_argument('--authors', dest='project_authors', default=argparse.SUPPRESS,
                   metavar='AUTHORS', help='Author list, e.g. "Smith J., Doe A."')
    s.add_argument('--dataset-type', dest='dataset_type',
                   default=argparse.SUPPRESS, choices=['pdb', 'other'])
    s.add_argument('--synchrotron-id', dest='synchrotron_id', type=int,
                   default=argparse.SUPPRESS,
                   help='Synchrotron ID from /api/v1/equipment/')
    s.add_argument('--beamline-id', dest='beamline_id', type=int,
                   default=argparse.SUPPRESS)
    s.add_argument('--equipment-other', dest='equipment_other',
                   default=argparse.SUPPRESS)
    s.add_argument('--compress-level', dest='compress_level', type=int,
                   default=argparse.SUPPRESS,
                   help='Compression level (zstd 1-22 or bz2 1-9). Default: 3')
    s.add_argument('--archive-ext', dest='archive_ext', choices=['auto', 'zst', 'bz2'],
                   default=argparse.SUPPRESS,
                   help="Archive format to create: 'auto' (prefer zst), 'zst' or 'bz2'")
    s.add_argument('--keep-archive', dest='keep_archive',
                   action='store_true', default=argparse.SUPPRESS)
    s.add_argument('--poll', action='store_true', default=argparse.SUPPRESS,
                   help='Poll for processing status after submission')

    # ── upload-only ───────────────────────────────────────────────────────────
    u = sub.add_parser('upload', help='Upload an archive without submitting')
    u.add_argument('--path', default=argparse.SUPPRESS, metavar='PATH')
    u.add_argument('--dataset-type', dest='dataset_type',
                   default=argparse.SUPPRESS, choices=['pdb', 'other'])

    # ── list ──────────────────────────────────────────────────────────────────
    sub.add_parser('list', help='List all your submissions')

    # ── status ────────────────────────────────────────────────────────────────
    st = sub.add_parser('status', help='Check status of a submission')
    st.add_argument('--token', default=argparse.SUPPRESS, metavar='TOKEN',
                    help='Upload token (can also be passed before the subcommand)')
    st.add_argument('--poll', action='store_true', default=argparse.SUPPRESS,
                    help='Keep polling until terminal state')

    # ── delete ────────────────────────────────────────────────────────────────
    dl = sub.add_parser('delete', help='Delete a pending submission')
    dl.add_argument('--token', default=argparse.SUPPRESS, metavar='TOKEN',
                    help='Upload token (can also be passed before the subcommand)')

    # ── equipment ─────────────────────────────────────────────────────────────
    sub.add_parser('equipment', help='List synchrotrons and beamlines')

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Helper: safely get an attr that may have been SUPPRESS-defaulted away
    def A(name, default=None):
        return getattr(args, name, default)

    client = ProteinDiffractionClient(args.server)
    client.login(args.email, args.password)

    # ── submit ────────────────────────────────────────────────────────────────
    if args.command == 'submit':
        path = A('path')
        if not path:
            sys.exit('[error] --path is required for the submit command.')
        src = os.path.abspath(path)
        archive_path = None
        created_archive = False
        dataset_type = A('dataset_type', 'pdb')
        compress_level = A('compress_level', 3)
        keep_archive = A('keep_archive', False)

        if os.path.isdir(src):
            archive_path = compress_directory(src, level=compress_level,
                                             format=A('archive_ext', 'auto'))
            created_archive = True
        elif src.lower().endswith('.zst') or _is_archive(src):
            archive_path = src
        else:
            sys.exit(f'[error] {src} is not a directory or recognised archive.')

        try:
            upload_info = client.upload(archive_path, dataset_type=dataset_type)
        finally:
            if created_archive and not keep_archive and archive_path:
                os.unlink(archive_path)
                print(f'[cleanup] Removed temporary archive {archive_path}')

        token = upload_info['token']
        print(f'\n[info] Detected PDB ID: {upload_info.get("pdbid")}')

        client.submit(
            token=token,
            pdb_code=A('pdb_code'),
            project_title=A('project_title'),
            project_authors=A('project_authors'),
            dataset_type=dataset_type,
            synchrotron_id=A('synchrotron_id'),
            beamline_id=A('beamline_id'),
            equipment_other=A('equipment_other'),
        )
        print(f'\n[done] Submission token: {token}')

        if A('poll', False):
            info = client.poll_until_done(token)
            print(f'\n[final] {json.dumps(info, indent=2)}')

    # ── upload-only ───────────────────────────────────────────────────────────
    elif args.command == 'upload':
        path = A('path')
        if not path:
            sys.exit('[error] --path is required for the upload command.')
        info = client.upload(path, dataset_type=A('dataset_type', 'pdb'))
        print(json.dumps(info, indent=2))

    # ── list ──────────────────────────────────────────────────────────────────
    elif args.command == 'list':
        submissions = client.list_submissions()
        if not submissions:
            print('No submissions found.')
        else:
            fmt = '{:<42}  {:<8}  {:<12}  {}'
            print(fmt.format('Token', 'PDB ID', 'Status', 'Filename'))
            print('-' * 90)
            for s in submissions:
                print(fmt.format(
                    s.get('token', ''),
                    s.get('pdbid') or '-',
                    s.get('status') or '-',
                    s.get('original_filename') or '-',
                ))

    # ── status ────────────────────────────────────────────────────────────────
    elif args.command == 'status':
        token = A('token')
        if not token:
            sys.exit('[error] --token is required for the status command.')
        if A('poll', False):
            info = client.poll_until_done(token)
        else:
            info = client.get_status(token)
        print(json.dumps(info, indent=2))

    # ── delete ────────────────────────────────────────────────────────────────
    elif args.command == 'delete':
        token = A('token')
        if not token:
            sys.exit('[error] --token is required for the delete command.')
        client.delete_submission(token)
        print(f'[delete] Submission {token} deleted.')

    # ── equipment ──────────────────────��──────────────────────────────────────
    elif args.command == 'equipment':
        equip = client.get_equipment()
        for synch in equip:
            print(f'\n  [{synch["id"]:3d}] {synch["short"]}  –  {synch["fullname"]}')
            for bl in synch.get('beamlines', []):
                print(f'         beamline [{bl["id"]:4d}] {bl["short"]}  –  {bl["fullname"] or ""}')


def _is_archive(path: str) -> bool:
    ext = path.lower()
    return any(ext.endswith(s) for s in ('.tar', '.tar.gz', '.tgz',
                                          '.tar.bz2', '.tbz2', '.zip',
                                          '.tar.zst', '.zst'))


if __name__ == '__main__':
    main()

