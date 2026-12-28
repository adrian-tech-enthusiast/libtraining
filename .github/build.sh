#!/bin/bash
#
# @file build.sh
# @brief Builds this library and runs its tests, or one of its other checks.
#
# The build, the checks and the release are shared by the C libraries and live
# in c-library-ci. This script fetches them at the commit below, once, and
# hands over to them. .github/library.conf holds what is particular to this
# library, and .github/deps.txt, if there is one, the libraries it needs.
#
# @usage
#   .github/build.sh              # the library and its tests, into bin/
#   .github/build.sh sanitizers   # or valgrind, analyzer, linters or coverage
#
# Environment:
#   C_LIBRARY_CI_PATH  a local copy of c-library-ci to use instead

COMMIT='08a55c8f8d7923dd36886328379a80496ac2ca2e';   # c-library-ci v1.22.0; the two workflows name the same one.
REPOSITORY='https://github.com/adrian-tech-enthusiast/c-library-ci.git';
FETCH_PAUSES=(5 20 60);   # The seconds before each further try: GitHub can refuse many jobs that start together.

# Find this library's folder.
script_path=$(readlink -f "$0");
github_path=$(dirname "$script_path");
PROJECT_PATH=$(dirname "$github_path");

# Fetch the shared scripts, unless an earlier run did.
shared_path=${C_LIBRARY_CI_PATH:-$PROJECT_PATH/build/c-library-ci/$COMMIT};
if [ ! -d "$shared_path" ]; then
  mkdir -p "$PROJECT_PATH/build/c-library-ci";
  fetch_path=$(mktemp -d "$PROJECT_PATH/build/c-library-ci/fetch.XXXXXX");
  git init --quiet "$fetch_path";
  # No pause stands behind the last try.
  for pause in "${FETCH_PAUSES[@]}" ''; do
    git -C "$fetch_path" fetch --quiet --depth 1 "$REPOSITORY" "$COMMIT" && break;
    if [ -n "$pause" ]; then
      echo "Warning: cannot fetch c-library-ci. The next try is in $pause seconds." >&2;
      sleep "$pause";
    fi;
  done;

  # git checks what it fetched against the hash, so this is that commit.
  git -C "$fetch_path" -c advice.detachedHead=false checkout --quiet "$COMMIT";
  if [ $? -ne 0 ]; then
    echo "Error: cannot fetch c-library-ci at $COMMIT." >&2;
    rm -rf "$fetch_path";
    exit 1;
  fi;
  # Another job may have put it there first; its copy is the same.
  mv -T "$fetch_path" "$shared_path" 2> /dev/null || rm -rf "$fetch_path";
fi;

exec "$shared_path/scripts/run.sh" "$PROJECT_PATH" "$@";
