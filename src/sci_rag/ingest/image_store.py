"""Pluggable storage for extracted PDF figure bitmaps.

Local development writes figure PNGs under ``SCI_RAG_IMAGE_DIR``
(``data/processed/images/{document_id}/fig_{index:03d}.png``). Cloud Run
deployments set ``SCI_RAG_IMAGE_BUCKET`` and store the same object layout
under ``gs://{bucket}/images/{document_id}/fig_{index:03d}.png`` using
application-default credentials over the Google Cloud Storage JSON API.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from sci_rag.config import Settings, get_settings

_STORAGE_SCOPE = "https://www.googleapis.com/auth/devstorage.read_write"
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$")


class ImageStore(Protocol):
    """Persistence contract for extracted figure PNGs."""

    async def put_figure(self, document_id: str, figure_index: int, png_bytes: bytes) -> str:
        """Persist ``png_bytes`` and return the canonical ``image_uri``."""

    async def get_figure_bytes(self, image_uri: str) -> bytes:
        """Read the PNG bytes previously stored at ``image_uri``."""

    async def delete_figure(self, image_uri: str) -> None:
        """Delete a previously stored figure blob (no-op if already absent)."""


def _safe_document_id(document_id: str) -> str:
    cleaned = document_id.strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_DOC_ID_RE.match(cleaned):
        raise ValueError(f"Invalid document_id for image storage: {document_id!r}")
    return cleaned


def _write_local_file(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _read_local_file(target: Path) -> bytes:
    if not target.is_file():
        raise FileNotFoundError(f"Figure image not found: {target}")
    return target.read_bytes()


def _unlink_local_file(target: Path) -> None:
    target.unlink(missing_ok=True)


class LocalImageStore:
    """Filesystem-backed figure store for local development and tests."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def _resolve_contained(self, image_uri: str) -> Path:
        if image_uri.startswith("gs://"):
            raise ValueError(f"LocalImageStore cannot read gs:// URI: {image_uri!r}")
        base = self.base_dir.resolve()
        target = Path(image_uri).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Figure URI escapes configured image directory: {image_uri!r}")
        return target

    async def put_figure(self, document_id: str, figure_index: int, png_bytes: bytes) -> str:
        safe_doc = _safe_document_id(document_id)
        target = (self.base_dir / safe_doc / f"fig_{figure_index:03d}.png").resolve()
        if not target.is_relative_to(self.base_dir.resolve()):
            raise ValueError(f"Target path escapes image directory: {target}")
        await asyncio.to_thread(_write_local_file, target, png_bytes)
        return str(target)

    async def get_figure_bytes(self, image_uri: str) -> bytes:
        target = self._resolve_contained(image_uri)
        return await asyncio.to_thread(_read_local_file, target)

    async def delete_figure(self, image_uri: str) -> None:
        target = self._resolve_contained(image_uri)
        await asyncio.to_thread(_unlink_local_file, target)


def _parse_gs_uri(image_uri: str) -> tuple[str, str]:
    if not image_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {image_uri!r}")
    rest = image_uri[len("gs://") :]
    bucket, sep, object_name = rest.partition("/")
    if not bucket or not sep or not object_name or not _SAFE_BUCKET_RE.match(bucket):
        raise ValueError(f"Malformed gs:// URI: {image_uri!r}")
    return bucket, object_name


class _GcsTokenSource:
    """Application-default OAuth token loaded and refreshed off the event loop."""

    def __init__(self) -> None:
        self._credentials: Any | None = None

    def _load_and_refresh(self) -> str:
        import google.auth
        from google.auth.transport.requests import Request

        if self._credentials is None:
            self._credentials, _ = google.auth.default(scopes=[_STORAGE_SCOPE])
        if not self._credentials.valid:
            self._credentials.refresh(Request())
        return str(self._credentials.token)

    async def token(self) -> str:
        if self._credentials is not None and self._credentials.valid:
            return str(self._credentials.token)
        return await asyncio.to_thread(self._load_and_refresh)


class GcsImageStore:
    """Google Cloud Storage figure store using ADC and httpx."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "images",
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        cleaned_bucket = bucket.strip()
        if not _SAFE_BUCKET_RE.match(cleaned_bucket):
            raise ValueError(f"Invalid GCS bucket name: {bucket!r}")
        self.bucket = cleaned_bucket
        self.prefix = prefix.strip("/")
        self._http_client = http_client
        self._token_provider = token_provider
        self._token_source: _GcsTokenSource | None = None

    def _client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    async def _auth_token(self) -> str:
        if self._token_provider is not None:
            return await self._token_provider()
        if self._token_source is None:
            self._token_source = _GcsTokenSource()
        return await self._token_source.token()

    def _parse_owned_uri(self, image_uri: str) -> str:
        bucket, object_name = _parse_gs_uri(image_uri)
        if bucket != self.bucket:
            raise ValueError(
                f"Figure URI bucket {bucket!r} does not match configured bucket {self.bucket!r}"
            )
        return object_name

    async def put_figure(self, document_id: str, figure_index: int, png_bytes: bytes) -> str:
        safe_doc = _safe_document_id(document_id)
        rel_name = f"fig_{figure_index:03d}.png"
        object_name = (
            f"{self.prefix}/{safe_doc}/{rel_name}" if self.prefix else f"{safe_doc}/{rel_name}"
        )
        encoded_bucket = quote(self.bucket, safe="")
        encoded_name = quote(object_name, safe="")
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{encoded_bucket}/o"
            f"?uploadType=media&name={encoded_name}"
        )
        token = await self._auth_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "image/png",
        }
        resp = await self._client().post(url, content=png_bytes, headers=headers)
        resp.raise_for_status()
        return f"gs://{self.bucket}/{object_name}"

    async def get_figure_bytes(self, image_uri: str) -> bytes:
        object_name = self._parse_owned_uri(image_uri)
        encoded_bucket = quote(self.bucket, safe="")
        encoded_name = quote(object_name, safe="")
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{encoded_bucket}/o/"
            f"{encoded_name}?alt=media"
        )
        token = await self._auth_token()
        headers = {"Authorization": f"Bearer {token}"}
        resp = await self._client().get(url, headers=headers)
        if resp.status_code == 404:
            raise FileNotFoundError(f"Figure image not found in GCS: {image_uri}")
        resp.raise_for_status()
        return resp.content

    async def delete_figure(self, image_uri: str) -> None:
        object_name = self._parse_owned_uri(image_uri)
        encoded_bucket = quote(self.bucket, safe="")
        encoded_name = quote(object_name, safe="")
        url = f"https://storage.googleapis.com/storage/v1/b/{encoded_bucket}/o/{encoded_name}"
        token = await self._auth_token()
        headers = {"Authorization": f"Bearer {token}"}
        resp = await self._client().delete(url, headers=headers)
        if resp.status_code != 404:
            resp.raise_for_status()


def get_image_store(settings: Settings | None = None) -> ImageStore:
    """Select the configured figure image store."""
    cfg = settings or get_settings()
    if cfg.image_bucket:
        return GcsImageStore(bucket=cfg.image_bucket)
    return LocalImageStore(base_dir=cfg.image_dir)
