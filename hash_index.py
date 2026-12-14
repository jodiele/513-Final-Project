"""Hand-built hash index for equality lookups on one catalog attribute.

What it does
    Maps an attribute value (the key) to the list of catalog slots (RIDs)
    whose record has that value. Example: HashIndex("category") maps
    "dog" -> [3, 17, 402, ...]. The planner uses it for WHERE attr = value
    and for GET <id> (an index on object_id).

Design choices (and the alternative we did not take)
    1. Separate chaining, not open addressing.
       The bucket array is a plain Python list of fixed length. Each bucket
       holds the head of a singly linked list of _Node objects, one node per
       distinct key. Open addressing (linear probing) would store entries
       directly in the array and be more cache friendly, but deletes need
       tombstones and performance falls apart as the load factor nears 1.
       Chaining keeps deletes simple (unlink the node) and degrades
       gracefully. Tradeoff: one extra pointer hop per node and some memory
       per node.
    2. Duplicate keys share one node with a posting list of slots.
       Attributes like category or device are low cardinality (50 ESC-50
       categories, 10 CIFAR classes), so storing one node per (key, slot)
       pair would make chains very long. Instead each node holds its key once
       plus a Python list of slots. A lookup therefore compares keys only
       against distinct keys in one bucket, then returns the whole list.
    3. Our own hash function: 64-bit FNV-1a over a type-tagged byte encoding
       of the key. We do not call Python's hash() because it is randomized
       per process for strings (so bucket numbers would change between runs)
       and because the spec asks for a self-implemented index. The type tag
       keeps the int 1 and the string "1" from colliding on purpose.
       Alternative: a multiplicative or polynomial string hash. FNV-1a is a
       few lines, well known, and spreads short strings well.
    4. Power-of-two bucket count, resize by doubling when the load factor
       (distinct keys / buckets) passes 0.75. With a power of two, the bucket
       number is hash & (num_buckets - 1), which is cheap. Doubling makes the
       total rehash cost amortized O(1) per insert. We never shrink, which
       wastes some space after mass deletes but avoids resize thrashing.
       Alternative: prime bucket counts with modulo, which forgives a weak
       hash but costs a division per lookup.

Limits
    Equality only. Hashing destroys ordering, so range predicates such as
    timestamp BETWEEN a AND b or size > 1000 cannot use this index and the
    planner must fall back to a full scan with a filter (a B+ tree would be
    the index for that). Keys with value None (attribute missing, for example
    camera on an audio clip) are not indexed.

Cost model reported by lookups
    last_bucket_accesses  buckets touched by the last lookup (always 1 here,
                          versus N records for a scan).
    last_probes           nodes whose key was compared in that bucket's chain.
These are what the benchmarks report next to the catalog's records_examined.

Persistence
    save() writes indexes/<attr>.hash.json holding the bucket count and every
    (key, slots) entry. load() rebuilds the table with the same bucket count.
    We store entries rather than raw bucket layout so the file stays readable;
    rebuilding is a linear pass, so loading is still O(n).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator, Optional

# FNV-1a 64-bit constants (published values for the algorithm).
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF

DEFAULT_BUCKETS = 16
MAX_LOAD_FACTOR = 0.75

# Rough per-item memory costs (bytes, 64-bit CPython) for size_bytes().
# This is an estimate for the report, not an exact measurement.
_PTR = 8              # one slot in a list (bucket array or posting list)
_NODE_OVERHEAD = 72   # a __slots__ object with 3 fields
_LIST_OVERHEAD = 56   # an empty Python list


def _encode_key(key: Any) -> bytes:
    """Turn a key into bytes, prefixed by a one-byte type tag."""
    if isinstance(key, bool):          # check bool before int (bool is an int subclass)
        return b"b" + (b"1" if key else b"0")
    if isinstance(key, int):
        return b"i" + str(key).encode()
    if isinstance(key, float):
        return b"f" + repr(key).encode()
    if isinstance(key, str):
        return b"s" + key.encode("utf-8")
    raise TypeError(f"unsupported key type for HashIndex: {type(key).__name__}")


def fnv1a_64(data: bytes) -> int:
    """64-bit FNV-1a: for each byte, XOR it into the hash then multiply by the prime."""
    h = _FNV_OFFSET
    for byte in data:
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK64
    return h


def hash_key(key: Any) -> int:
    return fnv1a_64(_encode_key(key))


class _Node:
    """One distinct key in a bucket's chain, with all slots that have it."""
    __slots__ = ("key", "slots", "next")

    def __init__(self, key: Any, slot: int, next_node: Optional["_Node"]) -> None:
        self.key = key
        self.slots: list[int] = [slot]
        self.next = next_node


class HashIndex:
    def __init__(self, attr: str, num_buckets: int = DEFAULT_BUCKETS) -> None:
        if num_buckets < 1 or num_buckets & (num_buckets - 1):
            raise ValueError("num_buckets must be a power of two")
        self.attr = attr
        self._buckets: list[Optional[_Node]] = [None] * num_buckets
        self.num_keys = 0        # distinct keys (nodes)
        self.num_entries = 0     # total (key, slot) pairs
        self.num_resizes = 0
        self.last_bucket_accesses = 0
        self.last_probes = 0

    # ---- internals ----------------------------------------------------
    def _bucket_of(self, key: Any) -> int:
        return hash_key(key) & (len(self._buckets) - 1)

    def _find(self, key: Any) -> Optional[_Node]:
        """Walk one chain; records the cost of the walk in the stats."""
        node = self._buckets[self._bucket_of(key)]
        self.last_bucket_accesses = 1
        self.last_probes = 0
        while node is not None:
            self.last_probes += 1
            if type(node.key) is type(key) and node.key == key:
                return node
            node = node.next
        return None

    def _resize(self, new_size: int) -> None:
        """Rehash every node into a new bucket array of new_size."""
        old = self._buckets
        self._buckets = [None] * new_size
        mask = new_size - 1
        for head in old:
            node = head
            while node is not None:
                nxt = node.next
                b = hash_key(node.key) & mask
                node.next = self._buckets[b]     # push onto the new chain
                self._buckets[b] = node
                node = nxt
        self.num_resizes += 1

    # ---- public API ---------------------------------------------------
    def build(self, catalog) -> "HashIndex":
        """Index every live record in the catalog on self.attr."""
        self._buckets = [None] * DEFAULT_BUCKETS
        self.num_keys = self.num_entries = self.num_resizes = 0
        for slot, obj in catalog.scan():
            key = obj.get(self.attr)
            if key is not None:
                self.insert(key, slot)
        return self

    def insert(self, key: Any, slot: int) -> None:
        node = self._find(key)
        if node is not None:
            node.slots.append(slot)
        else:
            b = self._bucket_of(key)
            self._buckets[b] = _Node(key, slot, self._buckets[b])   # new head of chain
            self.num_keys += 1
            if self.load_factor > MAX_LOAD_FACTOR:
                self._resize(len(self._buckets) * 2)
        self.num_entries += 1

    def delete(self, key: Any, slot: int) -> bool:
        """Remove one (key, slot) pair. Returns False if it was not there."""
        b = self._bucket_of(key)
        prev, node = None, self._buckets[b]
        while node is not None:
            if type(node.key) is type(key) and node.key == key:
                if slot not in node.slots:
                    return False
                node.slots.remove(slot)
                self.num_entries -= 1
                if not node.slots:                 # last slot gone: unlink node
                    if prev is None:
                        self._buckets[b] = node.next
                    else:
                        prev.next = node.next
                    self.num_keys -= 1
                return True
            prev, node = node, node.next
        return False

    def lookup(self, key: Any) -> list[int]:
        """Slots whose record has attr == key (empty list if none)."""
        node = self._find(key)
        return list(node.slots) if node is not None else []

    def __contains__(self, key: Any) -> bool:
        return self._find(key) is not None

    def items(self) -> Iterator[tuple[Any, list[int]]]:
        for head in self._buckets:
            node = head
            while node is not None:
                yield node.key, list(node.slots)
                node = node.next

    # ---- stats --------------------------------------------------------
    @property
    def num_buckets(self) -> int:
        return len(self._buckets)

    @property
    def load_factor(self) -> float:
        return self.num_keys / len(self._buckets)

    def chain_lengths(self) -> list[int]:
        out = []
        for head in self._buckets:
            n, node = 0, head
            while node is not None:
                n += 1
                node = node.next
            out.append(n)
        return out

    def size_bytes(self) -> int:
        """Approximate memory: bucket array + nodes + posting lists."""
        return (_LIST_OVERHEAD + _PTR * self.num_buckets
                + self.num_keys * (_NODE_OVERHEAD + _LIST_OVERHEAD)
                + self.num_entries * _PTR)

    def stats(self) -> dict[str, Any]:
        lengths = self.chain_lengths()
        used = [n for n in lengths if n]
        return {
            "attr": self.attr,
            "num_buckets": self.num_buckets,
            "num_keys": self.num_keys,
            "num_entries": self.num_entries,
            "load_factor": round(self.load_factor, 4),
            "max_chain": max(lengths) if lengths else 0,
            "avg_nonempty_chain": round(sum(used) / len(used), 4) if used else 0.0,
            "num_resizes": self.num_resizes,
            "size_bytes": self.size_bytes(),
            "last_bucket_accesses": self.last_bucket_accesses,
            "last_probes": self.last_probes,
        }

    # ---- persistence --------------------------------------------------
    def default_path(self, directory: str | os.PathLike = "indexes") -> Path:
        return Path(directory) / f"{self.attr}.hash.json"

    def save(self, path: str | os.PathLike | None = None) -> Path:
        path = Path(path) if path is not None else self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"attr": self.attr, "num_buckets": self.num_buckets,
                "entries": [[k, s] for k, s in self.items()]}
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> "HashIndex":
        with open(path) as f:
            data = json.load(f)
        idx = cls(data["attr"], num_buckets=data["num_buckets"])
        for key, slots in data["entries"]:
            for slot in slots:
                idx.insert(key, slot)
        return idx


INDEXED_ATTRS = ("object_id", "category", "camera", "device")


def build_all(catalog, directory: str | os.PathLike = "indexes",
              attrs: tuple[str, ...] = INDEXED_ATTRS) -> dict[str, HashIndex]:
    """Build and save the standard set of indexes. Returns {attr: index}."""
    out = {}
    for attr in attrs:
        idx = HashIndex(attr).build(catalog)
        idx.save(idx.default_path(directory))
        out[attr] = idx
    return out


def load_all(directory: str | os.PathLike = "indexes",
             attrs: tuple[str, ...] = INDEXED_ATTRS) -> dict[str, HashIndex]:
    """Load whichever standard indexes exist on disk."""
    out = {}
    for attr in attrs:
        p = Path(directory) / f"{attr}.hash.json"
        if p.exists():
            out[attr] = HashIndex.load(p)
    return out
