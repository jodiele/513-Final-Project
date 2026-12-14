from collections import Counter
from catalog import MetadataCatalog

catalog = MetadataCatalog()
records = catalog.get_all()

media_counts = Counter(
    record["media_type"]
    for record in records
)

print("Total objects:", catalog.count())

print("\nObjects by media type:")

for media_type, count in media_counts.items():
    print(f"{media_type}: {count}")

print("\nSample image record:")

for record in records:
    if record["media_type"] == "IMAGE":
        print(record)
        break

print("\nSample audio record:")

for record in records:
    if record["media_type"] == "AUDIO":
        print(record)
        break
