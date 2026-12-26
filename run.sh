#!/usr/bin/env bash
# Usage: run.sh <branch on the fork> [test path ...]     (no path: the whole Python suite)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
branch=${1:?usage: run.sh <branch> [test path ...]}; shift
sha=$(git ls-remote origin "refs/heads/$branch" | cut -f1)
[ -n "$sha" ] || { echo "'$branch' is not on the fork; push it first" >&2; exit 1; }
printf 'branch=%s\nsha=%s\ntests=%s\n' "$branch" "$sha" "$*" > target
git add target
git commit -q --allow-empty -m "$branch ${sha:0:10}${*:+ ($*)}"
git push -q origin prepr
head=$(git rev-parse HEAD)
for _ in $(seq 20); do
  url=$(gh run list -R junmo-kim/hermes-agent --commit "$head" --json url -q '.[0].url // empty')
  [ -n "$url" ] && { echo "$url"; exit 0; }
  sleep 3
done
echo "pushed, but no run appeared: is Actions enabled on the fork?" >&2; exit 1
