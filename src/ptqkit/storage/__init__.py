"""Local paths, s3:// URIs and (read-only) hf://org/model Hugging Face repos behind one interface.

base          the Backend interface and URI helpers
local         files on disk
s3            Amazon S3
huggingface   Hugging Face repositories, read-only
store         Store: picks the backend, copies folders, checks what arrived
"""

from ptqkit.storage.base import is_hf, is_remote, is_s3, join
from ptqkit.storage.store import Store

__all__ = ["Store", "is_hf", "is_remote", "is_s3", "join"]
