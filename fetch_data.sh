#!/bin/sh
set -eu
project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
destination="$project_dir/.reference"
revision=d14e883c2f69907c2b238a3f77006ac604f66339
url=https://github.com/rengimcetingoz/synthetic_data_for_portfolios.git
if [ -d "$destination/.git" ]; then
    current=$(git -C "$destination" rev-parse --verify HEAD 2>/dev/null || true)
    if [ "$current" = "$revision" ]; then exit 0; fi
    if [ -n "$current" ]; then
        echo 'Existing .reference checkout differs from the documented revision.' >&2
        exit 1
    fi
else
    git init -q "$destination"
fi
if ! git -C "$destination" remote get-url origin >/dev/null 2>&1; then
    git -C "$destination" remote add origin "$url"
fi
git -C "$destination" fetch --depth=1 "$url" "$revision"
git -C "$destination" checkout -q --detach FETCH_HEAD
