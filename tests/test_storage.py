"""Storage: local folders and S3 (mocked), and what Hugging Face repos refuse."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from ptqkit.errors import UsageError
from ptqkit.storage import Store, join


def _tree(d):
    os.makedirs(os.path.join(d, "sub"))
    for name, data in (
        ("a.bin", b"0123456789"),
        ("sub/b.txt", b"hello"),
        ("provenance.json", b"{}"),
    ):
        with open(os.path.join(d, name), "wb") as f:
            f.write(data)
    return d


@pytest.mark.parametrize("remote", [False, True])
def test_store_round_trip(tmp_path, s3, remote):
    store, src = Store(), _tree(str(tmp_path / "src"))
    dest = join(s3, "run1/out") if remote else str(tmp_path / "dest")
    assert store.list(dest) == {}
    assert not store.exists(join(dest, "a.bin"))
    store.upload(src, dest, last=("provenance.json",))
    assert store.list(dest) == {"a.bin": 10, "sub/b.txt": 5, "provenance.json": 2}
    assert store.exists(join(dest, "provenance.json"))
    assert store.read(join(dest, "a.bin"), 3, 4) == b"3456"
    assert store.read(join(dest, "a.bin"), 7) == b"789"
    store.write(join(dest, "sub/c.json"), b"[1]")
    back = str(tmp_path / "back")
    got = store.download(dest, back, exclude=("provenance.json",))
    assert got.keys() == {"a.bin", "sub/b.txt", "sub/c.json"}
    with open(os.path.join(back, "sub/b.txt"), "rb") as f:
        assert f.read() == b"hello"
    assert not os.path.exists(back + "/provenance.json")
    with pytest.raises(FileNotFoundError):
        store.download(join(dest, "nothing-here"), str(tmp_path / "x"))


def test_upload_sends_the_completion_marker_last(tmp_path, monkeypatch):
    order = []
    real = shutil.copy2
    monkeypatch.setattr(
        shutil, "copy2", lambda a, b: (order.append(os.path.basename(a)), real(a, b))[1]
    )
    src = _tree(str(tmp_path / "src"))
    Store(workers=4).upload(src, str(tmp_path / "dest"), last=("provenance.json",))
    assert order[-1] == "provenance.json"
    assert sorted(order[:-1]) == ["a.bin", "b.txt"]


def test_one_s3_client_per_bucket_however_many_threads_ask(s3, monkeypatch):
    """Files are copied from a thread pool. The bucket's client must be made once, not once per thread."""
    import boto3

    made = []
    real = boto3.session.Session.client
    monkeypatch.setattr(
        boto3.session.Session,
        "client",
        lambda self, *a, **kw: (made.append(a), real(self, *a, **kw))[1],
    )
    store = Store(workers=16)
    with ThreadPoolExecutor(16) as pool:
        listings = list(pool.map(lambda _: store.list(join(s3, "nothing")), range(16)))
    assert listings == [{}] * 16
    assert len(made) <= 2  # the probe, and the client in the bucket's region


def test_hugging_face_repos_are_read_only(tmp_path):
    store = Store()
    with pytest.raises(UsageError, match="read-only"):
        store.write("hf://org/model/x.json", b"{}")
    with pytest.raises(UsageError, match="read-only"):
        store.upload(_tree(str(tmp_path / "src")), "hf://org/model")
    with pytest.raises(UsageError, match="download it first"):
        store.download("hf://org/model", str(tmp_path / "dest"))
