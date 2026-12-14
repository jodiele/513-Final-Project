import time

from catalog import MetadataCatalog
from hash_index import HashIndex

catalog = MetadataCatalog()
records = catalog.get_all()

# Index construction
start = time.perf_counter()

index = HashIndex("category")
index.build(records)

build_time = time.perf_counter() - start

# Full metadata scan
start = time.perf_counter()

scan_results = []

for record in records:
    if record["metadata"].get("category") == "dog":
        scan_results.append(record["object_id"])

scan_time = time.perf_counter() - start

# Hash index lookup
start = time.perf_counter()

index_results = index.lookup("dog")

index_time = time.perf_counter() - start

# Verify identical results
assert sorted(scan_results) == sorted(index_results)

print("Total objects:", len(records))
print("Matching objects:", len(index_results))

print("\nIndex build time:")
print(f"{build_time * 1000:.6f} ms")

print("\nFull scan time:")
print(f"{scan_time * 1000:.6f} ms")

print("\nHash index lookup time:")
print(f"{index_time * 1000:.6f} ms")

if index_time > 0:
    print(f"\nSpeedup: {scan_time / index_time:.2f}x")
