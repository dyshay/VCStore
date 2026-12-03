"""Which workspace crates a pull request touches, and every crate that depends on them.

Prints GitHub step outputs:
  packages=<-p a -p b ...>   crates to test and lint, without vcs-shader (empty: none)
  shader=true|false          whether vcs-shader (or something it depends on) changed
  all=true|false             a change outside crates/ that can affect every crate

Usage: python affected.py <base-ref>   (run from the repository root, with cargo on PATH)
"""
import json
import os
import subprocess
import sys

# Files outside crates/ that can change any crate's build or tests.
GLOBAL = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rustfmt.toml", ".cargo/", "tests/", ".github/")


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def main():
    base = sys.argv[1]
    changed = [f for f in run("git", "diff", "--name-only", f"{base}...HEAD").splitlines() if f]
    meta = json.loads(run("cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"))
    root = os.path.realpath(meta["workspace_root"])
    by_dir, deps = {}, {}
    names = {p["name"] for p in meta["packages"]}
    for p in meta["packages"]:
        d = os.path.relpath(os.path.dirname(os.path.realpath(p["manifest_path"])), root).replace("\\", "/")
        by_dir[d] = p["name"]
        deps[p["name"]] = {x["name"] for x in p["dependencies"] if x["name"] in names}

    every = any(f.startswith(GLOBAL) or f in GLOBAL for f in changed)
    touched = set()
    for f in changed:
        for d, name in by_dir.items():
            if f.startswith(d + "/"):
                touched.add(name)

    # Every crate that depends, directly or not, on a touched one.
    affected = set(names) if every else set(touched)
    grew = True
    while grew:
        grew = False
        for name, ds in deps.items():
            if name not in affected and ds & affected:
                affected.add(name)
                grew = True

    rest = sorted(affected - {"vcs-shader"})
    out = os.environ.get("GITHUB_OUTPUT")
    lines = [
        "packages=" + " ".join(f"-p {n}" for n in rest),
        "shader=" + ("true" if "vcs-shader" in affected else "false"),
        "all=" + ("true" if every else "false"),
    ]
    print("\n".join(lines))
    print(f"changed files: {len(changed)}; touched crates: {sorted(touched)}; affected: {sorted(affected)}", file=sys.stderr)
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
