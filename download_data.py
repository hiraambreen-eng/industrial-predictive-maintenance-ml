"""Acquire the official archive and extract only the expected members."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip"
RAW = Path("data/raw")
CSV = RAW / "MetroPT3(AirCompressor).csv"
MEMBERS = (CSV.name, "Data Description_Metro.pdf")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "metropt.zip"
    with TemporaryDirectory(dir=RAW) as folder:
        temporary = Path(folder) / "download.zip"
        if not archive.exists():
            with urlopen(URL, timeout=90) as response, temporary.open("xb") as out:
                shutil.copyfileobj(response, out)
            with ZipFile(temporary) as zipped:
                if set(zipped.namelist()) != set(MEMBERS) or zipped.testzip():
                    raise ValueError("Unexpected or corrupt UCI archive")
            temporary.rename(archive)
        with ZipFile(archive) as zipped:
            if sorted(zipped.namelist()) != sorted(MEMBERS) or zipped.testzip():
                raise ValueError("Unexpected or corrupt UCI archive")
            for name in MEMBERS:
                info = zipped.getinfo(name)
                if not 0 < info.file_size <= 300_000_000:
                    raise ValueError(f"Unexpected size for {name}")
                staging = Path(folder) / name
                with zipped.open(name) as source, staging.open("xb") as out:
                    shutil.copyfileobj(source, out)
                target = RAW / name
                if target.exists():
                    if sha256(target) != sha256(staging):
                        raise ValueError(f"Existing file differs from archive: {target}")
                else:
                    staging.rename(target)
    record = {"source": URL, "doi": "10.24432/C5VW3R", "license": "CC BY 4.0",
              "verified_utc": datetime.now(timezone.utc).isoformat(),
              "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                        for p in [archive, *(RAW / name for name in MEMBERS)]}}
    provenance = RAW / "provenance.json"
    if not provenance.exists():
        provenance.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
