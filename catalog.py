import json
from pathlib import Path


class MetadataCatalog:

    def __init__(self, catalog_path="data/catalog.json"):
        self.catalog_path = Path(catalog_path)
        self.records = {}
        self.next_id = 1

        self.catalog_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.load()

    def load(self):
        if self.catalog_path.exists():
            with open(self.catalog_path, "r") as file:
                data = json.load(file)

            self.records = {
                int(key): value
                for key, value in data["records"].items()
            }

            self.next_id = data["next_id"]

    def save(self):
        data = {
            "next_id": self.next_id,
            "records": self.records
        }

        temp_path = self.catalog_path.with_suffix(".tmp")

        with open(temp_path, "w") as file:
            json.dump(data, file, indent=4)

        temp_path.replace(self.catalog_path)

    def generate_id(self):
        object_id = self.next_id
        self.next_id += 1
        return object_id

    def insert(self, record):
        object_id = record["object_id"]

        if object_id in self.records:
            raise ValueError("Object ID already exists")

        self.records[object_id] = record
        self.next_id = max(self.next_id, object_id + 1)

    def get(self, object_id):
        return self.records.get(object_id)

    def get_all(self):
        return list(self.records.values())

    def delete(self, object_id):
        if object_id in self.records:
            del self.records[object_id]
            self.save()
            return True

        return False

    def count(self):
        return len(self.records)
    