class HashIndex:

    def __init__(self, attribute, bucket_count=128):
        self.attribute = attribute
        self.bucket_count = bucket_count
        self.buckets = [[] for _ in range(bucket_count)]

    def _hash(self, value):
        hash_value = 0

        for char in str(value):
            hash_value = hash_value * 31 + ord(char)

        return hash_value % self.bucket_count

    def insert(self, value, object_id):
        bucket_index = self._hash(value)
        bucket = self.buckets[bucket_index]

        for key, object_ids in bucket:
            if key == value:
                if object_id not in object_ids:
                    object_ids.append(object_id)
                return

        bucket.append((value, [object_id]))

    def lookup(self, value):
        bucket_index = self._hash(value)
        bucket = self.buckets[bucket_index]

        for key, object_ids in bucket:
            if key == value:
                return object_ids.copy()

        return []

    def build(self, records):
        self.buckets = [
            [] for _ in range(self.bucket_count)
        ]

        for record in records:

            if self.attribute in record:
                value = record[self.attribute]
            else:
                value = record["metadata"].get(
                    self.attribute
                )

            if value is not None:
                self.insert(value, record["object_id"])

    def delete(self, value, object_id):
        bucket_index = self._hash(value)
        bucket = self.buckets[bucket_index]

        for i, (key, object_ids) in enumerate(bucket):

            if key == value and object_id in object_ids:
                object_ids.remove(object_id)

                if not object_ids:
                    bucket.pop(i)

                return True

        return False
