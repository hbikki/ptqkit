"""Reading and writing safetensors without torch."""

import os

import numpy as np
import pytest

from ptqkit import checkpoint as st
from ptqkit.storage import Store, join


def test_writer_output_is_valid_safetensors(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.arange(6, dtype=np.uint8)
    p = str(tmp_path / "x.safetensors")
    entries = [("a", "F32", [3, 4]), ("empty", "F32", [0]), ("b", "U8", [6]), ("s", "F32", [])]
    with st.Writer(p, entries, metadata={"format": "pt"}) as w:
        w.write("a", a[:2])  # in two chunks
        w.write("a", a[2:])
        w.write("b", b)
        w.write("s", np.array(2.5, np.float32))
    ck = st.Checkpoint(Store(), str(tmp_path))
    assert ck.meta("a")[:2] == ("F32", [3, 4])
    assert ck.meta("a").nbytes == 48
    assert ck.meta("a").file == "x.safetensors"
    assert np.array_equal(ck.read("a", 4, 4), a.reshape(-1)[4:8])
    assert ck.scalar("s") == 2.5
    assert ck.all_meta()["b"] == ("U8", [6], 6)
    assert st.read_shard_header(p).metadata == {"format": "pt"}
    # the reference implementation reads it too
    safetensors = pytest.importorskip("safetensors.numpy")
    ref = safetensors.load_file(p)
    assert np.array_equal(ref["a"], a)
    assert np.array_equal(ref["b"], b)
    assert ref["empty"].shape == (0,)


def test_writer_refuses_wrong_order_and_missing_tensors(tmp_path):
    w = st.Writer(str(tmp_path / "x.safetensors"), [("a", "U8", [2]), ("b", "U8", [2])])
    with pytest.raises(ValueError, match="wrote b, expected a"):
        w.write("b", b"12")
    w.write("a", b"12")
    with pytest.raises(ValueError, match="b and later tensors were not written"):
        w.close()


def test_bf16_rounding_is_nearest_even():
    # two exact ties, then an inexact value
    x = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, -0.3], np.float32)
    got = st.f32(st.bf16_bits(x), "BF16")
    assert list(got[:3]) == [1.0, 1.0, 1.0 + 2**-6]
    assert abs(got[3] + 0.3) < 2e-3


def test_checkpoint_reads_by_range_from_s3(tmp_path, s3):
    d = str(tmp_path / "ck")
    os.makedirs(d)
    a = np.arange(1000, dtype=np.float32)
    with st.Writer(os.path.join(d, "m.safetensors"), [("a", "F32", [1000])]) as w:
        w.write("a", a)
    Store().upload(d, join(s3, "ck"))
    ck = st.Checkpoint(Store(), join(s3, "ck"))  # no index file: found from the shard header
    assert np.array_equal(ck.read("a", 990, 10), a[990:])
