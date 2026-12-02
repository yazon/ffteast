#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# commit-msg.sh <message-file> - git commit-msg hook of the ffteast gate.
#
# Rewrites the message file in place to one short sentence, the form that stage H
# (hygiene.sh, rule M1) requires of every commit that is not a GitHub web merge:
#   1. drop '#' comment lines, and everything after a scissors line ('# ---- >8 ----');
#   2. take the first non-blank line and drop the rest (body and trailers);
#   3. collapse whitespace and trim;
#   4. cut at the first sentence end: '.', '!', '?' or ';' followed by a space ('.', '!'
#      and '?' are kept, ';' is dropped); dots not followed by a space, as in 0.9.0, stay;
#   5. strip one trailing '.'.
# Exit 1 and leave the file unchanged if the result is empty or longer than 72 characters
# (no truncation); otherwise write the single line back and exit 0.
# Installed as .git/hooks/commit-msg by: bash tests/gate/hygiene.sh --install-hook

set -euo pipefail
export LC_ALL=C
MAX=72

if [ $# -ne 1 ]; then
    echo "usage: commit-msg.sh <message-file>" >&2
    exit 2
fi
f=$1
if [ ! -f "$f" ] || [ ! -r "$f" ]; then
    echo "commit-msg: cannot read the message file" >&2
    exit 2
fi

s=$(awk '
    /^# -+ >8 -+/ { exit }
    /^#/ { next }
    {
        line = $0
        gsub(/[[:space:]]+/, " ", line); sub(/^ /, "", line); sub(/ $/, "", line)
        if (line == "") next
        if (match(line, /[.!?;] /)) {
            c = substr(line, RSTART, 1)
            line = substr(line, 1, RSTART - 1)
            if (c != ";") line = line c
        }
        sub(/\.$/, "", line); sub(/ +$/, "", line)
        print line
        exit
    }' "$f")

if [ -z "$s" ]; then
    echo "commit-msg: the message is empty; commit refused" >&2
    exit 1
fi
n=$(printf '%s' "$s" | tr -d '\200-\277' | wc -c)
n=$((n))
if [ "$n" -gt "$MAX" ]; then
    echo "commit-msg: the first sentence has $n characters, the limit is $MAX; shorten the message" >&2
    exit 1
fi
printf '%s\n' "$s" > "$f"
