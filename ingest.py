import csv
import wave
from pathlib import Path
from datetime import datetime

from storage import StorageManager
from catalog import MetadataCatalog


def ingest_esc50(limit=None):

    dataset_path = Path("datasets/ESC-50")
    metadata_path = dataset_path / "meta/esc50.csv"
    audio_path = dataset_path / "audio"

    storage = StorageManager()
    catalog = MetadataCatalog()

    existing_files = {
        record["metadata"]["filename"]
        for record in catalog.get_all()
        if record["media_type"] == "AUDIO"
    }

    count = 0

    with open(metadata_path, "r") as file:
        reader = csv.DictReader(file)

        for row in reader:

            if limit is not None and count >= limit:
                break

            filename = row["filename"]

            # Avoid importing duplicate recordings
            if filename in existing_files:
                continue

            source = audio_path / filename

            if not source.is_file():
                print(f"Missing file: {filename}")
                continue

            # Extract audio properties
            with wave.open(str(source), "rb") as audio:
                sample_rate = audio.getframerate()
                frames = audio.getnframes()
                duration = frames / sample_rate
                channels = audio.getnchannels()

            object_id = catalog.generate_id()

            # Copy audio into database storage
            stored = storage.store(
                source,
                object_id,
                "AUDIO"
            )

            # Construct metadata record
            record = {
                "object_id": object_id,
                "media_type": "AUDIO",
                "physical_location": stored["physical_location"],
                "size": stored["size"],
                "timestamp": datetime.now().isoformat(),
                "metadata": {
                    "filename": filename,
                    "category": row["category"],
                    "target": int(row["target"]),
                    "fold": int(row["fold"]),
                    "duration": duration,
                    "sample_rate": sample_rate,
                    "channels": channels
                },
                "embedding_id": None
            }

            catalog.insert(record)
            existing_files.add(filename)
            count += 1

            print(f"Imported {object_id}: {filename}")

    catalog.save()

    print(f"\nImported {count} audio files.")
    print(f"Total database objects: {catalog.count()}")


if __name__ == "__main__":
    ingest_esc50()
