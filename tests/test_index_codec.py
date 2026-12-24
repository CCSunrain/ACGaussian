from __future__ import annotations

import torch

from src.compression.index_codec import decode_index_assignment, encode_index_assignment


def test_morton_index_codecs_roundtrip():
    xyz = torch.rand((128, 3), generator=torch.Generator().manual_seed(7))
    index_assignment = (torch.arange(128) // 4).long()

    for codec_name in ("morton-zlib", "morton-rle-zlib"):
        codec = encode_index_assignment(index_assignment, xyz, codec_name=codec_name)
        decoded = decode_index_assignment(codec, xyz, expected=index_assignment.numel())
        torch.testing.assert_close(decoded, index_assignment)


def test_morton_rle_index_codec_reports_smaller_payload_for_runs():
    xyz = torch.stack(
        [
            torch.linspace(0.0, 1.0, 256),
            torch.zeros(256),
            torch.zeros(256),
        ],
        dim=1,
    )
    index_assignment = (torch.arange(256) // 16).long()

    plain = encode_index_assignment(index_assignment, xyz, codec_name="morton-zlib")
    rle = encode_index_assignment(index_assignment, xyz, codec_name="morton-rle-zlib")

    assert int(rle["num_encoded_bytes"]) < int(plain["num_encoded_bytes"])


def test_morton_index_codec_rejects_invalid_indices():
    xyz = torch.rand((4, 3), generator=torch.Generator().manual_seed(11))

    try:
        encode_index_assignment(torch.arange(3), xyz, codec_name="morton-rle-zlib")
    except ValueError as exc:
        assert "source_xyz" in str(exc)
    else:
        raise AssertionError("Expected source count mismatch to fail.")

    try:
        encode_index_assignment(torch.tensor([0, -1, 1, 2]), xyz, codec_name="morton-rle-zlib")
    except ValueError as exc:
        assert "negative" in str(exc)
    else:
        raise AssertionError("Expected negative index value to fail.")
