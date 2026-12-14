from catalog import MetadataCatalog
from hash_index import HashIndex

catalog = MetadataCatalog()

records = catalog.get_all()

# Build an index on audio categories
index = HashIndex("category")
index.build(records)

# Find dog recordings
results = index.lookup("dog")

print("Total database objects:", catalog.count())
print("Matching object IDs:", results)
print("Number of matching objects:", len(results))

# Retrieve the first matching object
if results:
    print("\nFirst matching record:")
    print(catalog.get(results[0]))

# Test correctness
assert len(results) == 40

for object_id in results:
    record = catalog.get(object_id)
    assert record["metadata"]["category"] == "dog"

print("\nAll index tests passed!")
