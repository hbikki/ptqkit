"""Amazon S3.

Uses the standard AWS credential chain (environment, profile, instance or pod role), or a named profile. Each
bucket's region is looked up, so buckets in different regions need no flags.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from ptqkit.errors import UsageError
from ptqkit.storage.base import S3_SCHEME, Backend, range_header

_PART_SUFFIX = ".part"  # a download in progress; renamed when whole
_TRANSFER_CONCURRENCY = 8  # parts of one large object in flight
_S3_NOT_FOUND = ("404", "NoSuchKey", "NotFound")


class S3Backend(Backend):
    """Buckets and prefixes on S3."""

    def __init__(self, profile: str | None) -> None:
        self._profile = profile
        self._clients: dict[str, Any] = {}  # bucket -> client in the bucket's region
        self._lock = (
            threading.Lock()
        )  # files are copied from several threads; a client is made once

    @staticmethod
    def _split(uri: str) -> tuple[str, str]:
        bucket, _, key = str(uri)[len(S3_SCHEME) :].partition("/")
        if not bucket:
            raise UsageError(f"no bucket in {uri}")
        return bucket, key

    @classmethod
    def _split_folder(cls, folder: str) -> tuple[str, str]:
        bucket, prefix = cls._split(folder)
        return bucket, prefix.rstrip("/") + "/" if prefix else ""

    def _client(self, bucket: str) -> Any:
        """The client for a bucket, in the bucket's region. Clients are safe to share between threads."""
        with self._lock:
            if bucket not in self._clients:
                self._clients[bucket] = self._new_client(bucket)
            return self._clients[bucket]

    def _new_client(self, bucket: str) -> Any:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError

        session = boto3.session.Session(profile_name=self._profile)
        config = Config(max_pool_connections=64, retries={"max_attempts": 10, "mode": "adaptive"})
        probe = session.client("s3", config=config)
        try:
            headers = probe.head_bucket(Bucket=bucket)["ResponseMetadata"]["HTTPHeaders"]
        except ClientError as error:  # a redirect or a denied HeadBucket still names the region
            headers = error.response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        region = headers.get("x-amz-bucket-region")
        return session.client("s3", region_name=region, config=config) if region else probe

    @staticmethod
    def _transfer_config() -> Any:
        from boto3.s3.transfer import TransferConfig

        return TransferConfig(max_concurrency=_TRANSFER_CONCURRENCY)

    @staticmethod
    def _upload_args() -> dict[str, str]:
        # With awscrt, S3 stores a full-object CRC64NVME it computed itself, comparable across copies.
        try:
            import awscrt  # noqa: F401
        except ImportError:
            return {}
        return {"ChecksumAlgorithm": "CRC64NVME"}

    def list(self, folder: str) -> dict[str, int]:
        bucket, prefix = self._split_folder(folder)
        out = {}
        paginator = self._client(bucket).get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for entry in page.get("Contents", []):
                if not entry["Key"].endswith("/"):
                    out[entry["Key"][len(prefix) :]] = entry["Size"]
        return out

    def exists(self, uri: str) -> bool:
        from botocore.exceptions import ClientError

        bucket, key = self._split(uri)
        try:
            self._client(bucket).head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] in _S3_NOT_FOUND:
                return False
            raise
        return True

    def read(self, uri: str, start: int | None, length: int | None) -> bytes:
        bucket, key = self._split(uri)
        response = self._client(bucket).get_object(
            Bucket=bucket, Key=key, **range_header(start, length)
        )
        body: bytes = response["Body"].read()
        return body

    def write(self, uri: str, data: bytes) -> None:
        bucket, key = self._split(uri)
        self._client(bucket).put_object(Bucket=bucket, Key=key, Body=data)

    def download_file(self, folder: str, relative: str, destination: str) -> None:
        bucket, prefix = self._split_folder(folder)
        partial = destination + _PART_SUFFIX
        self._client(bucket).download_file(
            bucket, prefix + relative, partial, Config=self._transfer_config()
        )
        os.replace(partial, destination)

    def upload_file(self, source: str, folder: str, relative: str) -> None:
        bucket, prefix = self._split_folder(folder)
        self._client(bucket).upload_file(
            source,
            bucket,
            prefix + relative,
            ExtraArgs=self._upload_args(),
            Config=self._transfer_config(),
        )
