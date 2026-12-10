"""Install the authors' StrategyQA JSON release without replacing local data."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://storage.googleapis.com/ai2i/strategyqa/data/strategyqa_dataset.zip"
SHA256 = "4911d85eb6721a93bed7645419df77e721808b32b9785dee14ad80e6249e0a90"
FILES = ("strategyqa_train.json", "strategyqa_train_filtered.json",
         "strategyqa_train_paragraphs.json", "strategyqa_test.json")


def main():
    with urlopen(URL, timeout=90) as response:
        bundle = response.read()
    if hashlib.sha256(bundle).hexdigest() != SHA256:
        raise ValueError("Unexpected StrategyQA archive checksum")
    folder = Path("ReAct/database")
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(io.BytesIO(bundle)) as archive:
        for name in FILES:
            dest = folder / name
            data = archive.read(name)
            if dest.exists():
                if json.loads(dest.read_bytes()) != json.loads(data):
                    raise ValueError(f"Existing file differs from the release: {dest}")
                continue
            with dest.open("xb") as target:
                target.write(data)


if __name__ == "__main__":
    main()
