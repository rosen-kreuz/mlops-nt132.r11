"""Coordinate CSV readers and writers across the API and Monitor."""
import csv

from filelock import FileLock


def log_lock(path):
    return FileLock(path.parent / "requests.lock")


def append(frame, path):
    # The caller holds log_lock for the entire operation, including the header.
    frame.to_csv(path, mode="a", header=not path.exists() or not path.stat().st_size, index=False)


class PredictionIndex:
    """Read only appended IDs after the first lookup in each API worker."""

    def __init__(self):
        self.source = None
        self.offset = 0
        self.ids = set()

    def contains(self, path, prediction_id):
        # Called while holding the same lock as the prediction writer.
        if not path.exists():
            return False
        with path.open(encoding="utf-8", newline="") as stream:
            stat = path.stat()
            source = (path, stat.st_dev, stat.st_ino)
            if self.source != source or stat.st_size < self.offset:
                self.ids.clear()
                self.source = source
                self.offset = 0
            stream.seek(self.offset)
            rows = csv.reader(stream)
            if not self.offset:
                next(rows, None)  # prediction_id is the first CSV field.
            self.ids.update(row[0] for row in rows if row)
            self.offset = stream.tell()
        return prediction_id in self.ids
