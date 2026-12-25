#!/usr/bin/env python3
"""Deploy space/ to a Hugging Face ZeroGPU Space via the HF Hub API.

Authenticates with HF_TOKEN (GitHub Actions secret) and uploads
space/app.py, space/requirements.txt, and space/README.md to the
Space repository, creating a commit. Falls back gracefully if the
Space repo doesn't exist yet.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SPACE_REPO_ID = "MrXanter/rag-showoff"
SPACE_FILES = [
    ("space/app.py", "app.py"),
    ("space/requirements.txt", "requirements.txt"),
    ("space/README.md", "README.md"),
]


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("::error::HF_TOKEN environment variable is not set", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("::error::huggingface-hub is not installed", file=sys.stderr)
        return 1

    api = HfApi(token=token)

    # Verify we can access the Space
    try:
        api.repo_info(repo_id=SPACE_REPO_ID, repo_type="space")
        print(f"Space repo {SPACE_REPO_ID} is accessible.")
    except Exception as exc:  # noqa: BLE001 — report and continue
        print(f"::warning::Could not access Space repo {SPACE_REPO_ID}: {exc}")
        print(
            "::error::Make sure HF_TOKEN has write access to the Space and the Space exists.",
            file=sys.stderr,
        )
        return 1

    project_root = Path(__file__).resolve().parents[1]

    for local_path, remote_path in SPACE_FILES:
        full = project_root / local_path
        if not full.is_file():
            print(f"::error::File not found: {full}", file=sys.stderr)
            return 1
        print(f"Uploading {local_path} -> {remote_path} ...")
        try:
            api.upload_file(
                path_or_fileobj=str(full),
                path_in_repo=remote_path,
                repo_id=SPACE_REPO_ID,
                repo_type="space",
                commit_message=f"deploy: update {remote_path} from GitHub",
            )
            print(f"  uploaded {remote_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"::error::Failed to upload {local_path}: {exc}", file=sys.stderr)
            return 1

    print(f"Deploy complete: https://huggingface.co/spaces/{SPACE_REPO_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
