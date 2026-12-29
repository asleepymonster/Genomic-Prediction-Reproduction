import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/AIBreeding/DNNGP-example-data/resolve/fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96/wheat2000/SNP_origin/"


def main():
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    manifest = json.loads((directory / "source_index.json").read_text(encoding="utf-8-sig"))
    for item in manifest:
        destination = directory / Path(item["path"]).name
        if destination.exists() and destination.stat().st_size == item["size"]:
            if "lfs" not in item:
                continue
            with destination.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs"]["oid"]:
                    continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {destination.name}", flush=True)
        request = urllib.request.Request(BASE + destination.name, headers={"User-Agent": "Wheat2000-reproduction"})
        with urllib.request.urlopen(request, timeout=600) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if temporary.stat().st_size != item["size"]:
            raise ValueError(f"Incomplete download for {destination.name}")
        if "lfs" in item:
            with temporary.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["lfs"]["oid"]:
                    raise ValueError("Downloaded genotype checksum does not match")
        temporary.replace(destination)


if __name__ == "__main__":
    main()
