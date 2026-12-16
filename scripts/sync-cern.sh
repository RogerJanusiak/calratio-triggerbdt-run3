#!/usr/bin/env bash
# Copy GitHub main and numeric release tags without publishing local-only refs.
set -euo pipefail

case "${1:-}" in
    --check) push_options=(--dry-run) ;;
    --apply) push_options=(--porcelain) ;;
    *) echo "Usage: $0 --check | --apply" >&2; exit 2 ;;
esac

source_url=$(git remote get-url origin)
target_url=$(git remote get-url --push cern)
snapshot=$(mktemp -d)
trap 'rm -rf "$snapshot"' EXIT
git init -q --bare "$snapshot"
git -C "$snapshot" fetch --quiet --no-tags "$source_url" \
    refs/heads/main:refs/heads/main 'refs/tags/*:refs/tags/*'

tags=()
while read -r ref; do
    if [[ $ref =~ ^refs/tags/[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        tags+=("$ref:$ref")
    fi
done < <(git -C "$snapshot" for-each-ref --format='%(refname)' refs/tags)

# A protected tag must not prevent an independent fast-forward (or vice versa).
status=0
if ! git -C "$snapshot" push "${push_options[@]}" "$target_url" refs/heads/main:refs/heads/main; then
    echo "CERN main failed. Check branch protection and divergence." >&2
    status=1
fi
if (( ${#tags[@]} )); then
    if ! git -C "$snapshot" push "${push_options[@]}" --atomic "$target_url" "${tags[@]}"; then
        echo "CERN tags failed. Check protected tag creation rights and conflicting tags." >&2
        status=1
    fi
fi
exit "$status"
