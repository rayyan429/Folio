"""Publishes the committed code to a Hugging Face Space, which builds the Dockerfile and runs it.

Run it:  hf auth login                                   (once; paste a token with write access)
         python deploy.py <hf-username>/folio            (creates the Space the first time)
         python deploy.py <hf-username>/folio --set-key  (also stores GEMINI_API_KEY as a Space secret)

Only files tracked by git are uploaded, so data/, .env and test PDFs never leave your machine.
The Space settings below are added to the top of README.md on the Space only, so the
GitHub README stays clean.
"""
import os
import subprocess
import sys

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

SPACE_HEADER = """---
title: Folio
emoji: 📁
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Sort a messy folder of PDFs into named topic folders
---

"""


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or "/" not in args[0]:
        sys.exit(__doc__)
    space = args[0]

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    tracked = [f for f in tracked if f and os.path.isfile(f)]
    operations = []
    for path in tracked:
        data = open(path, "rb").read()
        if path == "README.md":
            data = SPACE_HEADER.encode() + data
        operations.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=data))
    stale = set(api.list_repo_files(space, repo_type="space")) - set(tracked) - {".gitattributes"}
    operations += [CommitOperationDelete(path_in_repo=path) for path in stale]

    commit = subprocess.run(["git", "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    api.create_commit(space, operations, commit_message=f"Deploy {commit}", repo_type="space")

    if "--set-key" in sys.argv:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("GEMINI_API_KEY isn't set in this terminal, so no secret was stored.")
        api.add_space_secret(space, "GEMINI_API_KEY", key)
        print("Stored GEMINI_API_KEY as a Space secret.")

    subdomain = space.lower().replace("/", "-").replace("_", "-").replace(".", "-")
    print(f"Deployed. Build log: https://huggingface.co/spaces/{space}")
    print(f"Site (after the build finishes, about 5 minutes): https://{subdomain}.hf.space")


if __name__ == "__main__":
    main()
