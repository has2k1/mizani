"""Check that both Mizani distributions match the selected release"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path


def check_dist(directory: Path, version: str) -> None:
    stem = f"mizani-{version}"
    wheel = directory / f"{stem}-py3-none-any.whl"
    source = directory / f"{stem}.tar.gz"
    if set(directory.glob("[!.]*")) != {wheel, source}:
        raise SystemExit(f"Expected exactly {wheel.name} and {source.name}")

    with zipfile.ZipFile(wheel) as archive:
        metadata = archive.read(f"{stem}.dist-info/METADATA")
    with tarfile.open(source) as tar:
        info = tar.extractfile(f"{stem}/PKG-INFO")
        if info is None:
            raise SystemExit(f"Missing PKG-INFO in {source}")
        package = info.read()

    for path, data in ((wheel, metadata), (source, package)):
        headers = BytesHeaderParser().parsebytes(data)
        if headers["Name"] != "mizani" or headers["Version"] != version:
            raise SystemExit(
                f"{path} declares {headers['Name']} {headers['Version']}, "
                f"expected mizani {version}"
            )


if __name__ == "__main__":
    check_dist(Path("dist"), sys.argv[1])
