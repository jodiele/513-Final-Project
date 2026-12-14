from pathlib import Path
import shutil


class StorageManager:

    def __init__(self, base_dir="data"):
        self.base_dir = Path(base_dir)

        self.media_dirs = {
            "IMAGE": self.base_dir / "images",
            "AUDIO": self.base_dir / "audio"
        }

        # Create storage directories
        for directory in self.media_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)

    def store(self, source_path, object_id, media_type):
        source = Path(source_path)
        media_type = media_type.upper()

        if not source.is_file():
            raise FileNotFoundError(source_path)

        if media_type not in self.media_dirs:
            raise ValueError("Unsupported media type")

        filename = f"{object_id}{source.suffix.lower()}"
        destination = self.media_dirs[media_type] / filename

        if destination.exists():
            raise FileExistsError(destination)

        shutil.copy2(source, destination)

        return {
            "physical_location": str(destination),
            "size": destination.stat().st_size
        }

    def retrieve(self, physical_location):
        path = Path(physical_location)

        if not path.is_file():
            raise FileNotFoundError(physical_location)

        return path

    def delete(self, physical_location):
        path = Path(physical_location)

        if path.is_file():
            path.unlink()
            return True

        return False
