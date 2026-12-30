#!/bin/bash
set -euo pipefail

: "${GITHUB_REPOSITORY:?}" "${GITHUB_SHA:?}"
newest_result='.check_runs | sort_by(.started_at) | last
  | if . == null then "missing" elif .status != "completed" then "running" else .conclusion end'

for attempt in $(seq 60); do
    result=$(gh api "repos/$GITHUB_REPOSITORY/commits/$GITHUB_SHA/check-runs?check_name=ci-pass" --jq "$newest_result")
    case "$result" in
    success)
        echo "ci-pass succeeded on $GITHUB_SHA"
        exit 0
        ;;
    missing | running)
        echo "ci-pass is $result on $GITHUB_SHA (attempt $attempt)"
        sleep 30
        ;;
    *)
        echo "ci-pass ended as '$result' on $GITHUB_SHA: release a commit that passes CI" >&2
        exit 1
        ;;
    esac
done
echo "ci-pass did not succeed on $GITHUB_SHA in 30 minutes" >&2
exit 1
