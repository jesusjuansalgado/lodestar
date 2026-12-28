"""Build the two files of the archive of the disk paper (docs/disc_archive.md).

    python make_disc_archive.py LABEL            # e.g. disc-aa-v1

dist/lodestar-LABEL-code.tar.gz   the repository at HEAD (git archive; the tree must be clean)
dist/lodestar-LABEL-data.tar.gz   every file under data/ that git ignores: the catalogues
                                  fetched from the archives and the cached data products,
                                  with SHA256SUMS and MANIFEST (commit, sizes, sources)
"""
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    label = sys.argv[1]
    if git("status", "--porcelain").strip():
        raise SystemExit("the working tree is not clean; commit first")
    commit = git("rev-parse", "HEAD").strip()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    code = dist / f"lodestar-{label}-code.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", f"--prefix=lodestar-{label}/", "-o", str(code), "HEAD"],
                   cwd=ROOT, check=True)

    files = sorted(p for p in git("ls-files", "--others", "--ignored", "--exclude-standard", "data").splitlines()
                   if not p.endswith((".npy", ".pyc")))
    sums, sizes = [], 0
    for rel in files:
        b = (ROOT / rel).read_bytes()
        sums.append(f"{hashlib.sha256(b).hexdigest()}  {rel}")
        sizes += len(b)
    (dist / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (dist / "MANIFEST").write_text(
        f"lodestar {label}\ncommit {commit}\n{len(files)} files, {sizes} bytes\n"
        "Extract into the repository root; the files land in data/.\n"
        "Sources and terms of use: docs/disc_archive.md.\n")
    data = dist / f"lodestar-{label}-data.tar.gz"
    with tarfile.open(data, "w:gz") as tar:
        for rel in files:
            tar.add(ROOT / rel, arcname=rel)
        tar.add(dist / "SHA256SUMS", arcname="data/SHA256SUMS")
        tar.add(dist / "MANIFEST", arcname="data/MANIFEST")
    for p in (code, data):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    print(f"commit {commit}; {len(files)} data files, {sizes / 1e6:.1f} MB before compression")


if __name__ == "__main__":
    main()
