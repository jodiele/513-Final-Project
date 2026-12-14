import pickle
import tempfile
from pathlib import Path
from datetime import datetime

from PIL import Image

from storage import StorageManager
from catalog import MetadataCatalog


def load_batch(file_path):
    with open(file_path, "rb") as file:
        return pickle.load(file, encoding="bytes")


def ingest_cifar10(limit=None):

    dataset_path = Path("datasets/cifar-10-batches-py")

    storage = StorageManager()
    catalog = MetadataCatalog()

    # Load the category names
    metadata = load_batch(dataset_path / "batches.meta")

    categories = [
        name.decode("utf-8")
        for name in metadata[b"label_names"]
    ]

    # Avoid importing duplicate images
    existing_images = {
        record["metadata"].get("source_id")
        for record in catalog.get_all()
        if record["media_type"] == "IMAGE"
    }

    batch_names = [
        "data_batch_1",
        "data_batch_2",
        "data_batch_3",
        "data_batch_4",
        "data_batch_5",
        "test_batch"
    ]

    count = 0

    with tempfile.TemporaryDirectory() as temp_dir:

        for batch_name in batch_names:

            batch = load_batch(dataset_path / batch_name)

            images = batch[b"data"]
            labels = batch[b"labels"]

            for i in range(len(images)):

                if limit is not None and count >= limit:
                    break

                source_id = f"{batch_name}_{i}"

                if source_id in existing_images:
                    continue

                # Convert pixel array into an RGB image
                pixels = images[i].reshape(3, 32, 32)
                pixels = pixels.transpose(1, 2, 0)

                image = Image.fromarray(pixels)

                label = int(labels[i])
                category = categories[label]

                object_id = catalog.generate_id()

                # Create temporary PNG file
                source = Path(temp_dir) / f"{source_id}.png"
                image.save(source)

                # Store image using our storage manager
                stored = storage.store(
                    source,
                    object_id,
                    "IMAGE"
                )

                record = {
                    "object_id": object_id,
                    "media_type": "IMAGE",
                    "physical_location": stored["physical_location"],
                    "size": stored["size"],
                    "timestamp": datetime.now().isoformat(),
                    "metadata": {
                        "source_id": source_id,
                        "category": category,
                        "target": label,
                        "width": image.width,
                        "height": image.height,
                        "channels": 3,
                        "batch": batch_name,
                        "split": (
                            "test"
                            if batch_name == "test_batch"
                            else "train"
                        )
                    },
                    "embedding_id": None
                }

                catalog.insert(record)

                existing_images.add(source_id)
                source.unlink()

                count += 1

                print(f"Imported {object_id}: {category}")

            if limit is not None and count >= limit:
                break

    catalog.save()

    print(f"\nImported {count} images.")
    print(f"Total database objects: {catalog.count()}")


if __name__ == "__main__":
    ingest_cifar10(limit=100)
