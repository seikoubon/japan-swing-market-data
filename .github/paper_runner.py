"""Launch a pinned private release without putting the paper inputs into Actions logs."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import boto3


def main():
    pin = Path(__file__).with_name("paper-release.sha256").read_text().strip()
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("Invalid paper release pin")
    state = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"],
                         aws_access_key_id=os.environ["PAPER_STATE_ACCESS_KEY_ID"],
                         aws_secret_access_key=os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
    root = Path.home()
    folders = {"japan-swing-ai-research", "japan-swing-trading", "journal"}
    if any((root / name).exists() for name in folders):
        raise ValueError("Hosted paper workspace must be empty")
    with TemporaryDirectory() as temp:
        archive = Path(temp) / "runtime.zip"
        state.download_file("japan-swing-paper-state", f"paper-overnight/v1/releases/{pin}.zip", str(archive))
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != pin:
                raise ValueError("Private runtime checksum mismatch")
        with ZipFile(archive) as files:
            for name in files.namelist():
                if (name.split("/")[0] not in folders or "\\" in name or ":" in name
                        or ".." in name.split("/") or not (root / name).resolve().is_relative_to(root)):
                    raise ValueError("Invalid release path")
            files.extractall(root)
    script = root / "japan-swing-ai-research/paper_cloud/overnight.py"
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script),
                    os.environ["PAPER_MODE"], os.environ["PAPER_EVENING"]], check=True)


if __name__ == "__main__":
    main()
