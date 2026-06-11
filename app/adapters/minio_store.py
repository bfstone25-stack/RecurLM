"""
MinIO / S3-compatible object store for model artifacts and images.
Uses boto3; switch to production S3 by changing endpoint_url.
"""
import os
import io
from typing import bytes as Bytes

import boto3
from botocore.exceptions import ClientError

ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
BUCKET = os.getenv("MINIO_BUCKET", "titans-artifacts")

_client = boto3.client(
    "s3",
    endpoint_url=ENDPOINT,
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
)


def _ensure_bucket() -> None:
    try:
        _client.head_bucket(Bucket=BUCKET)
    except ClientError:
        _client.create_bucket(Bucket=BUCKET)


def upload(key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
    _ensure_bucket()
    _client.put_object(Bucket=BUCKET, Key=key, Body=data, ContentType=content_type)
    return f"{ENDPOINT}/{BUCKET}/{key}"


def download(key: str) -> bytes:
    obj = _client.get_object(Bucket=BUCKET, Key=key)
    return obj["Body"].read()


def upload_file(local_path: str, key: str) -> str:
    with open(local_path, "rb") as f:
        return upload(key, f.read())
