"""Unit tests for hash_index.HashIndex. Run with: python -m pytest tests/test_hash_index.py"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catalog import Catalog  # noqa: E402
from hash_index import (HashIndex, build_all, fnv1a_64, hash_key,  # noqa: E402
                        load_all)


def make_catalog():
    cat = Catalog()
    cats = ["dog", "cat", "rain", "siren"]
    for i in range(40):
        if i % 2 == 0:
            cat.add("image", f"images/{i}.png", 3000, "2026-01-01T00:00:00",
                    {"category": cats[i % 4], "camera": "cam" + str(i % 3)})
        else:
            cat.add("audio", f"audio/{i}.wav", 9000, "2026-01-01T00:00:00",
                    {"category": cats[i % 4], "device": "mic" + str(i % 2)})
    return cat


def test_fnv_known_values():
    # Published FNV-1a 64-bit test vectors.
    assert fnv1a_64(b"") == 0xCBF29CE484222325
    assert fnv1a_64(b"a") == 0xAF63DC4C8601EC8C
    assert fnv1a_64(b"foobar") == 0x85944171F73967E8


def test_hash_is_deterministic_and_type_tagged():
    assert hash_key("dog") == hash_key("dog")
    assert hash_key(1) != hash_key("1")
    assert hash_key(True) != hash_key(1)


def test_insert_and_lookup_duplicates():
    idx = HashIndex("category")
    idx.insert("dog", 1)
    idx.insert("dog", 5)
    idx.insert("cat", 2)
    assert idx.lookup("dog") == [1, 5]
    assert idx.lookup("cat") == [2]
    assert idx.lookup("cow") == []
    assert idx.num_keys == 2 and idx.num_entries == 3
    assert "dog" in idx and "cow" not in idx


def test_int_and_str_keys_are_distinct():
    idx = HashIndex("x")
    idx.insert(1, 10)
    idx.insert("1", 20)
    assert idx.lookup(1) == [10]
    assert idx.lookup("1") == [20]


def test_resize_keeps_everything_and_bounds_load_factor():
    idx = HashIndex("object_id")
    n = 5000
    for i in range(n):
        idx.insert(i, i)
        assert idx.load_factor <= 0.75
    assert idx.num_resizes > 0
    assert idx.num_buckets & (idx.num_buckets - 1) == 0   # still a power of two
    for i in range(n):
        assert idx.lookup(i) == [i]
    assert sum(idx.chain_lengths()) == n


def test_lookup_stats():
    idx = HashIndex("object_id")
    for i in range(1000):
        idx.insert(i, i)
    idx.lookup(123)
    assert idx.last_bucket_accesses == 1
    assert 1 <= idx.last_probes <= idx.stats()["max_chain"]
    # A spread-out hash keeps chains short at load factor <= 0.75.
    assert idx.stats()["max_chain"] <= 8


def test_delete():
    idx = HashIndex("category")
    for slot in (1, 2, 3):
        idx.insert("dog", slot)
    assert idx.delete("dog", 2) is True
    assert idx.lookup("dog") == [1, 3]
    assert idx.delete("dog", 2) is False       # already gone
    assert idx.delete("cow", 1) is False       # key never existed
    idx.delete("dog", 1)
    idx.delete("dog", 3)
    assert idx.lookup("dog") == []
    assert idx.num_keys == 0 and idx.num_entries == 0


def test_delete_from_middle_of_chain():
    # One bucket forces every key into the same chain.
    idx = HashIndex("k", num_buckets=1)
    idx._resize = lambda n: None               # keep a single chain for this test
    for k in "abcde":
        idx.insert(k, ord(k))
    assert idx.chain_lengths() == [5]
    assert idx.delete("c", ord("c"))
    assert idx.chain_lengths() == [4]
    for k in "abde":
        assert idx.lookup(k) == [ord(k)]


def test_matches_reference_on_random_workload():
    rng = random.Random(0)
    idx = HashIndex("k")
    ref = {}   # plain dict used only as the test oracle
    for _ in range(3000):
        key = rng.choice([rng.randrange(200), f"s{rng.randrange(200)}"])
        slot = rng.randrange(10_000)
        if rng.random() < 0.7:
            idx.insert(key, slot)
            ref.setdefault(key, []).append(slot)
        elif key in ref and ref[key]:
            s = rng.choice(ref[key])
            assert idx.delete(key, s)
            ref[key].remove(s)
    for key, slots in ref.items():
        assert sorted(idx.lookup(key)) == sorted(slots)
    assert idx.num_entries == sum(len(v) for v in ref.values())


def test_build_from_catalog_matches_scan():
    cat = make_catalog()
    cat.delete(4)                               # tombstoned record must not be indexed
    for attr in ("object_id", "category", "camera", "device"):
        idx = HashIndex(attr).build(cat)
        expected = {}
        for slot, obj in cat.scan():
            v = obj.get(attr)
            if v is not None:
                expected.setdefault(v, []).append(slot)
        for key, slots in expected.items():
            assert sorted(idx.lookup(key)) == sorted(slots)
        assert idx.num_entries == sum(len(v) for v in expected.values())
    assert HashIndex("object_id").build(cat).lookup(4) == []
    # Audio records have no camera, so camera only covers images.
    assert HashIndex("camera").build(cat).num_entries == 19


def test_unsupported_key_type():
    with pytest.raises(TypeError):
        HashIndex("x").insert([1, 2], 0)


def test_bucket_count_must_be_power_of_two():
    with pytest.raises(ValueError):
        HashIndex("x", num_buckets=10)


def test_save_and_load_roundtrip(tmp_path):
    cat = make_catalog()
    idx = HashIndex("category").build(cat)
    path = idx.save(tmp_path / "category.hash.json")
    loaded = HashIndex.load(path)
    assert loaded.attr == "category"
    assert loaded.num_buckets == idx.num_buckets
    assert loaded.num_entries == idx.num_entries
    for key, slots in idx.items():
        assert loaded.lookup(key) == slots


def test_build_all_and_load_all(tmp_path):
    cat = make_catalog()
    built = build_all(cat, tmp_path)
    assert set(built) == {"object_id", "category", "camera", "device"}
    loaded = load_all(tmp_path)
    assert set(loaded) == set(built)
    assert loaded["object_id"].lookup(7) == [7]
    assert loaded["device"].lookup("mic1") == built["device"].lookup("mic1")


def test_size_bytes_grows():
    idx = HashIndex("object_id")
    before = idx.size_bytes()
    for i in range(100):
        idx.insert(i, i)
    assert idx.size_bytes() > before
