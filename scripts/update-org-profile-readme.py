"""Byte-safe updater for usecastor/.github/profile/README.md via gh api.

Reads the README body from a UTF-8 source file, base64-encodes it, and PUTs
it through the GitHub contents API. Run: python3 scripts/update-org-profile-readme.py
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent / "org-profile-readme.md"
REPO = "usecastor/.github"
PATH = "profile/README.md"
MESSAGE = "docs(profile): unify org profile with usecastor.dev story and booking link"


def main() -> int:
    raw = base64.b64encode(SRC.read_bytes()).decode("ascii")

    sha = json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/contents/{PATH}"]))["sha"]

    payload = json.dumps({"message": MESSAGE, "content": raw, "sha": sha})
    out = subprocess.run(
        ["gh", "api", "--method", "PUT", f"repos/{REPO}/contents/{PATH}",
         "--input", "-"],
        input=payload.encode("utf-8"), capture_output=True)
    if out.returncode != 0:
        print("FAILED:", out.stderr.decode("utf-8", "replace"))
        return 1
    res = json.loads(out.stdout.decode("utf-8"))
    print("OK commit:", res["commit"]["sha"])
    return 0


if __name__ == "__main__":
    sys.exit(main())