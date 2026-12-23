#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# hygiene.sh - stage H of the ffteast gate: publication hygiene.
#
# Everything pushed to the public repository is checked for private data before it
# leaves a clone (pre-push hook) and again in CI.
#
# Modes
#   --ci (default)            range <base>..HEAD, so that CI also checks GitHub's merges
#   --range <rev-range>       an explicit range, e.g. <base>..<branch>
#   --pre-push <name> <url>   git pre-push hook interface; reads "<local ref> <local sha>
#                             <remote ref> <remote sha>" lines on stdin
#   --text <file>             content rules on public text outside git (PR title and
#                             body, comments, tag and release text) before it is posted
#   --self-test <work-dir>    negative control in a throw-away repository under <work-dir>
#   --install-hook            install this clone's pre-push and commit-msg hooks
#
# Scope of a range: every blob that a commit of the range introduces (not only HEAD),
# every path of every commit of the range, every commit object (headers and message),
# and the annotated tags whose target is in the range (pre-push: the pushed tags).
# Pre-push ranges: <remote sha>..<local sha>; <base>..<local sha> for a new ref (or a
# remote tip that is not available locally); deletions are skipped.
#
# Rules. A hit prints its location and the rule ID, never the matched text.
#   P1     a path whose basename is CLAUDE*.md (any case)
#   P2, P3 a path in the docs repository's port or ISA directory (P2_DIR, P3_DIR below)
#   L1-L6  local paths: Linux and macOS home directories, the agent temp directory, the
#          tilde and the two forms of the HOME variable (L_PATS below)
#   D1-D7  docs-repository paths and directory names (D_PATS below)
#          L and D apply to blobs, paths, commit and tag objects, pushed ref names and
#          --text input.
#   E1     an e-mail address outside identity-allow.txt, in the same places. In blobs, an
#          address that already occurs in the base tree is exempt (computed from git at
#          run time, not listed). Trailers (Co-authored-by: ...) get no exemption.
#   I1     an author, committer or tagger address that is not exactly an allow-listed one
#   I2     pre-push only: the effective identity (git var GIT_AUTHOR_IDENT and
#          GIT_COMMITTER_IDENT) does not carry the own address
#   M1     a commit message that is not exactly one non-empty line of at most 72
#          characters (no body, no trailers); commits whose committer is GitHub's web
#          flow are exempt and counted on an INFO line. commit-msg.sh writes this form.
#   X<n>   entry n of the private deny-list .git/info/hygiene-deny, n counting the lines
#          that are neither blank nor '#' comments; matched case-insensitively as whole
#          words (grep -i -w -F) in all places above and in author, committer and tagger
#          names. A missing list is an error locally and INFO in CI (GITHUB_ACTIONS=true
#          or CI=true). Paths that contain an entry are printed as "path #<n>".
#   C1     SPDX header: a file that is added or modified at a tip of the range compared
#          with the base (deleted files are ignored) lacks, within its first 50 lines, the
#          SPDX-License-Identifier line or the project copyright line (SPDX_RE, NEWC_RE
#          below; comment markers around them are allowed), and is not listed in
#          spdx-exempt.txt. Files under tools/upstream/ are upstream's, with their notice,
#          and are held to C2 instead. In every mode the tips are compared with the base,
#          not with the start of the range: --ci and --range use the positive revisions of
#          the range, --pre-push the pushed commits. spdx-exempt.txt is read from each tip's
#          tree.
#   C2     a file under tools/upstream/ at a tip is not, byte for byte, the file of the same
#          name in src/ of the base.
#   N1     an identifier of the private documentation (decision, hazard, pending-decision,
#          probe, gap, step and question numbers and the like; N_RE below), matched
#          case-sensitively as a whole word in commit and tag objects, pushed ref names, paths
#          and --text input; step and question numbers (O0-O7, Q1-Q8) only where no '-'
#          precedes them, so that compiler flags such as -O2 pass. Blobs are not scanned: file
#          contents use such tokens legitimately.
#          Signature blocks of commit and tag objects (GitHub signs its merges) are blanked
#          before the scan. A path with a hit is printed as "path #<n>".
#
# identity-allow.txt (next to this script): one address per line. The first is the
# project's own GitHub noreply address ("own"): author and committer of every pushed
# commit and author of web merges. The second is GitHub's web-flow committer.
# templates/pr-title.txt carries no licence header: its whole content is the PR title.
# It is listed in spdx-exempt.txt, with LICENSE, the licence text itself.
#
# The patterns are stored split and joined at run time, so that this file passes its own
# content scan without an exemption; the self-test assembles its planted strings likewise.
#
# Output: one PASS:/FAIL:/INFO: line per criterion with its hits indented below, and the
# last line "SUMMARY <n> PASS <m> FAIL". Exit 0 pass, 1 a criterion failed, 2 usage or
# infrastructure error.

set -euo pipefail
export LC_ALL=C
umask 077

BASE=b22d839b61c5bd8a993e24ae3e01f39d9b5084fb
MAXLEN=72
WEBFLOW='noreply@github.com'
HOOK_MARK='ffteast-gate-hook'
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
SELF=$HERE/hygiene.sh
ALLOW_FILE=$HERE/identity-allow.txt

# --- rule patterns (stored split; see above) -------------------------------------------
L_IDS=(L1 L2 L3 L4 L5 L6)
L_PATS=('/ho''me/' '/Use''rs/' '/tmp/cla''ude-' '~''/' '$HO''ME/' '${HO''ME}')    # grep -F
D_IDS=(D1 D2 D3 D4 D5 D6 D7)
D_PATS=(                                                                          # grep -E
    'docs/arm64''-port'
    'docs/i''sa'
    'port-anal''ysis/'
    'anal''ysis/'
    'P0[0-9]-pro''bes/'
    '0[0-9]-[A-Za-z0-9]+(-[A-Za-z0-9]+)*-(too''ls|artif''acts)'
    'G0[0-9]-G[0-9]+-too''ls'
)
N_WORD='D[0-9]{1,2}|HZ[0-9]+|PD[0-9]+|P0[0-9][a-c]?|G0[0-9]|DM[0-9]+|MA[0-9]'  # whole words
N_NODASH='O[0-7]|Q[1-8]'                                                         # whole words not after '-'
N_RE="(^|[^[:alnum:]_])($N_WORD)([^[:alnum:]_]|\$)|(^|[^-[:alnum:]_])($N_NODASH)([^[:alnum:]_]|\$)"   # grep -E
SIG_RE=' (PGP SIGNATURE|PGP MESSAGE|SSH SIGNATURE|SIGNED MESSAGE)-----$'          # awk, after -----BEGIN/END
P2_DIR='docs/arm64''-port/'
P3_DIR='docs/i''sa/'
EMAIL_RE='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
SPDX_RE='^[[:space:]#*/;!<>%.-]*SPDX-License-''Identifier: BSD-3-Clause[[:space:]]*(\*/|-->)?[[:space:]]*$'
NEWC_RE='^[[:space:]#*/;!<>%.-]*Copyright \(c\) 2025(–|-)2026 Wojciech Czaple''jewicz[[:space:]]*(\*/|-->)?[[:space:]]*$'
SPDX_HEAD=50
SPDX_EXEMPT='tests/gate/spdx-exempt.txt'
UPSTREAM_DIR='tools/upstream/'

# --- helpers ------------------------------------------------------------------------------
die() { echo "ERROR: $*" >&2; exit 2; }

usage() {
    cat >&2 <<'EOF'
usage: hygiene.sh [--ci]
       hygiene.sh --range <rev-range>
       hygiene.sh --pre-push <remote-name> <remote-url>   (stdin: git pre-push ref lines)
       hygiene.sh --text <file>
       hygiene.sh --self-test <work-dir>
       hygiene.sh --install-hook
EOF
    exit 2
}

is_ci() { [ "${GITHUB_ACTIONS:-}" = true ] || [ "${CI:-}" = true ]; }

trim() {
    local s=$1
    s=${s#"${s%%[![:space:]]*}"}
    s=${s%"${s##*[![:space:]]}"}
    printf '%s' "$s"
}

WORK=
ST=
cleanup() {
    if [ -n "$WORK" ]; then rm -rf -- "$WORK"; fi
    if [ -n "$ST" ]; then rm -rf -- "$ST"; fi
}
trap cleanup EXIT

new_work() {
    WORK=$(mktemp -d -t hygiene.XXXXXX) || die "cannot create a temporary directory"
    mkdir "$WORK/c" "$WORK/deny"
}

# grep that accepts "no match" (status 1) and dies on errors (status > 1)
g() {
    local rc=0
    grep "$@" || rc=$?
    [ "$rc" -le 1 ] || die "grep failed"
}

# "./<name>:<line>:<text>" from grep -r -n in the corpus -> "<name>\t<line>\t<rule>"
to_hits() { awk -F: -v r="$1" '{ print substr($1, 3) "\t" $2 "\t" r }'; }

# --- lists --------------------------------------------------------------------------------
ALLOW=()
OWN=
load_allow() {
    [ -f "$ALLOW_FILE" ] || die "identity-allow.txt is missing next to hygiene.sh"
    local line
    while IFS= read -r line || [ -n "$line" ]; do
        line=$(trim "${line%$'\r'}")
        [ -n "$line" ] || continue
        case $line in '#'*) continue ;; esac
        ALLOW+=("$line")
    done < "$ALLOW_FILE"
    [ "${#ALLOW[@]}" -ge 1 ] || die "identity-allow.txt lists no address"
    OWN=${ALLOW[0]}
    case $OWN in
        *'@users.noreply.github.com') ;;
        *) die "the first address of identity-allow.txt is not a GitHub noreply address" ;;
    esac
    if [ -n "$WORK" ]; then
        printf '%s\n' "${ALLOW[@]}" > "$WORK/allow_exact"
        printf '%s\n' "${ALLOW[@]}" | tr 'A-Z' 'a-z' > "$WORK/allow_lc"
    fi
}

DENY_STATE=absent
DENY_N=0
load_deny() {
    local f line n=0
    f="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)/info/hygiene-deny" \
        || die "not inside a git repository"
    if [ ! -f "$f" ]; then
        is_ci && return 0
        die "the private deny-list .git/info/hygiene-deny is missing"
    fi
    while IFS= read -r line || [ -n "$line" ]; do
        line=$(trim "${line%$'\r'}")
        [ -n "$line" ] || continue
        case $line in '#'*) continue ;; esac
        n=$((n + 1))
        printf '%s\n' "$line" > "$WORK/deny/$n"
    done < "$f"
    [ "$n" -gt 0 ] || die "the private deny-list has no entries"
    cat "$WORK"/deny/* > "$WORK/deny_all"
    DENY_N=$n
    DENY_STATE=on
}

# a location (path) that contains a deny-list entry is not printed
withheld() {
    [ "$DENY_STATE" = on ] || return 1
    grep -q -i -w -F -f "$WORK/deny_all" <<< "$1"
}

# --- corpus -------------------------------------------------------------------------------
# $WORK/c holds everything a content rule scans: blob.<sha>, commit.<sha>, tag.<sha> (raw
# objects), paths (one per line), refs (pushed ref names) and text (--text input).

add_range() {
    git rev-list "$1" >> "$WORK/commits.raw" 2>/dev/null || die "git rev-list failed for a range"
    git rev-list --objects "$1" >> "$WORK/objects.raw" 2>/dev/null || die "git rev-list failed for a range"
}

build_corpus() {    # $1 = 1: also take annotated tags under refs/tags whose target is in the range
    local sha path
    : >> "$WORK/commits.raw"
    : >> "$WORK/objects.raw"
    sort -u "$WORK/commits.raw" > "$WORK/commits"
    git cat-file --batch-check='%(objecttype) %(objectname) %(rest)' < "$WORK/objects.raw" \
        > "$WORK/objtypes" 2>/dev/null || die "git cat-file failed"
    awk '$1 == "blob" && !seen[$2]++ { p = $0; sub(/^[^ ]* [^ ]* ?/, "", p); print $2 "\t" p }' \
        "$WORK/objtypes" > "$WORK/blobs"
    awk '$1 == "tag" { print $2 }' "$WORK/objtypes" > "$WORK/tags.raw"
    if [ "$1" = 1 ]; then
        git for-each-ref refs/tags --format='%(objecttype) %(objectname) %(*objectname)' \
            > "$WORK/reftags" 2>/dev/null || die "git for-each-ref failed"
        awk 'NR == FNR { c[$1] = 1; next } $1 == "tag" && ($3 in c) { print $2 }' \
            "$WORK/commits" "$WORK/reftags" >> "$WORK/tags.raw"
    fi
    sort -u "$WORK/tags.raw" > "$WORK/tags"
    while IFS=$'\t' read -r sha path; do
        git cat-file blob "$sha" > "$WORK/c/blob.$sha" 2>/dev/null || die "git cat-file failed"
    done < "$WORK/blobs"
    : > "$WORK/paths.raw"
    while read -r sha; do
        git cat-file commit "$sha" > "$WORK/c/commit.$sha" 2>/dev/null || die "git cat-file failed"
        git ls-tree -r -z --name-only "$sha" >> "$WORK/paths.raw" 2>/dev/null || die "git ls-tree failed"
    done < "$WORK/commits"
    while read -r sha; do
        git cat-file tag "$sha" > "$WORK/c/tag.$sha" 2>/dev/null || die "git cat-file failed"
    done < "$WORK/tags"
    tr '\0' '\n' < "$WORK/paths.raw" | sort -u > "$WORK/c/paths"
}

# addresses that already occur in the base tree (blob exemption of E1)
load_upstream_addresses() {
    local rc=0
    git grep -a -h -o -E -e "$EMAIL_RE" "$BASE" > "$WORK/upstream.raw" 2>/dev/null || rc=$?
    [ "$rc" -le 1 ] || die "git grep of the base tree failed"
    tr 'A-Z' 'a-z' < "$WORK/upstream.raw" | sort -u > "$WORK/upstream_lc"
}

# --- rules --------------------------------------------------------------------------------
scan_paths() {      # P1-P3 -> $1
    [ -f "$WORK/c/paths" ] || return 0
    awk -v p2="$P2_DIR" -v p3="$P3_DIR" '{
        b = $0; sub(/.*\//, "", b); b = tolower(b)
        if (b ~ /^claude.*\.md$/) print "paths\t" NR "\tP1"
        if (index($0, p2) == 1 || index($0, "/" p2) > 0) print "paths\t" NR "\tP2"
        if (index($0, p3) == 1 || index($0, "/" p3) > 0) print "paths\t" NR "\tP3"
    }' "$WORK/c/paths" >> "$1"
}

scan_local() {      # L1-L6 -> $1
    local i
    for i in "${!L_IDS[@]}"; do
        (cd "$WORK/c" && g -r -a -n -F -e "${L_PATS[$i]}" .) | to_hits "${L_IDS[$i]}" >> "$1"
    done
}

scan_docs() {       # D1-D7 -> $1
    local i
    for i in "${!D_IDS[@]}"; do
        (cd "$WORK/c" && g -r -a -n -E -e "${D_PATS[$i]}" .) | to_hits "${D_IDS[$i]}" >> "$1"
    done
}

scan_email() {      # E1 -> $1
    (cd "$WORK/c" && g -r -a -n -o -E -e "$EMAIL_RE" .) |
        awk -F: -v A="$WORK/allow_lc" -v U="$WORK/upstream_lc" '
            BEGIN { while ((getline l < A) > 0) al[l] = 1; while ((getline l < U) > 0) up[l] = 1 }
            {
                f = substr($1, 3); a = $0; sub(/^[^:]*:[^:]*:/, "", a); a = tolower(a)
                if (a in al) next
                if (f ~ /^blob\./ && (a in up)) next
                print f "\t" $2 "\tE1"
            }' >> "$1"
}

scan_deny() {       # X<n> -> $1
    local i
    for ((i = 1; i <= DENY_N; i++)); do
        (cd "$WORK/c" && g -r -a -n -i -w -F -f "$WORK/deny/$i" .) | to_hits "X$i" >> "$1"
    done
}

scan_ids() {        # N1 -> $1: the corpus without blobs; signature blocks blanked, line numbers kept
    local f n
    mkdir -p "$WORK/n"
    for f in "$WORK"/c/*; do
        [ -e "$f" ] || continue
        n=${f##*/}
        case $n in
            blob.*) ;;
            commit.* | tag.*)
                awk -v R="$SIG_RE" '{ s = $0; sub(/^(gpgsig(-sha256)? | )/, "", s) }
                    !sig && s ~ ("^-----BEGIN" R) { sig = 1 }
                    sig { print ""; if (s ~ ("^-----END" R)) sig = 0; next }
                    { print }' "$f" > "$WORK/n/$n" ;;
            *) cp -- "$f" "$WORK/n/$n" ;;
        esac
    done
    (cd "$WORK/n" && g -r -a -n -E -e "$N_RE" .) | to_hits N1 >> "$1"
}

scan_ident() {      # I1 -> $1: author, committer, tagger of every commit and tag object
    local f
    for f in "$WORK"/c/commit.* "$WORK"/c/tag.*; do
        [ -e "$f" ] || continue
        awk -v n="${f##*/}" '
            $0 == "" { exit }
            substr($0, 1, 1) != " " && ($1 == "author" || $1 == "committer" || $1 == "tagger") {
                e = $0
                if (index(e, "<") && index(e, ">")) { sub(/^[^<]*</, "", e); sub(/>.*$/, "", e) } else e = ""
                print n "\t" $1 "\t" e
            }' "$f"
    done > "$WORK/idents"
    awk -F'\t' -v A="$WORK/allow_exact" 'BEGIN { while ((getline l < A) > 0) al[l] = 1 }
        !($3 in al) { print $1 "\t@" $2 "\tI1" }' "$WORK/idents" >> "$1"
}

WEBFLOW_N=0
scan_message_form() {   # M1 -> $1; web-flow commits are counted, not checked
    local f
    for f in "$WORK"/c/commit.*; do
        [ -e "$f" ] || continue
        awk -v n="${f##*/}" -v W="$WEBFLOW" -v M="$MAXLEN" 'BEGIN { h = 1 }
            h && $0 == "" { h = 0; next }
            h { if (substr($0, 1, 1) != " " && $1 == "committer") {
                    c = $0; sub(/^[^<]*</, "", c); sub(/>.*$/, "", c) }
                next }
            { ml++; if (ml == 1) first = $0 }
            END {
                if (c == W) { print n "\t@webflow\tM0"; exit }
                if (ml != 1) { print n "\t@message (" ml " lines)\tM1"; exit }
                t = first; gsub(/[ \t\r]/, "", t)
                if (t == "") { print n "\t@message (empty)\tM1"; exit }
                s = first; gsub(/[\200-\277]/, "", s)
                if (length(s) > M) print n "\t@message (" length(s) " characters)\tM1"
            }' "$f"
    done > "$WORK/mform"
    WEBFLOW_N=$(awk -F'\t' '$3 == "M0"' "$WORK/mform" | wc -l)
    WEBFLOW_N=$((WEBFLOW_N))
    awk -F'\t' '$3 == "M1"' "$WORK/mform" >> "$1"
}

# grep -q that dies on errors (status > 1): true on a match
has() {
    local rc=0
    grep -q "$@" || rc=$?
    [ "$rc" -le 1 ] || die "grep failed"
    [ "$rc" -eq 0 ]
}

SPDX_TIPS=0
SPDX_FILES=0
SPDX_EXEMPTED=0
SPDX_UPSTREAM=0
scan_spdx() {       # C1, C2 -> $1: the tree of every tip in $WORK/tips, compared with the base
    local tip meta path smode dmode ssha dsha status loc
    sort -u "$WORK/tips" > "$WORK/tips.u"
    while read -r tip; do
        SPDX_TIPS=$((SPDX_TIPS + 1))
        : > "$WORK/exempt"
        if git cat-file -e "$tip:$SPDX_EXEMPT" 2>/dev/null; then
            git cat-file blob "$tip:$SPDX_EXEMPT" > "$WORK/exempt.raw" 2>/dev/null || die "git cat-file failed"
            awk '{ sub(/\r$/, ""); sub(/^[ \t]+/, ""); sub(/[ \t]+$/, "") }
                 $0 != "" && substr($0, 1, 1) != "#"' "$WORK/exempt.raw" > "$WORK/exempt"
        fi
        git diff-tree -r -z --no-renames --diff-filter=AMT "$BASE" "$tip" > "$WORK/spdx.raw" 2>/dev/null \
            || die "git diff-tree failed"
        while IFS= read -r -d '' meta && IFS= read -r -d '' path; do
            read -r smode dmode ssha dsha status <<< "$meta"
            SPDX_FILES=$((SPDX_FILES + 1))
            loc="${tip:0:12}:${path//[$'\t\n']/?}"
            if [ "$dmode" = 160000 ]; then           # a submodule commit has no content
                : > "$WORK/spdx.blob"
            else
                git cat-file blob "$dsha" > "$WORK/spdx.blob" 2>/dev/null || die "git cat-file failed"
            fi
            case $path in
                "$UPSTREAM_DIR"*)
                    SPDX_UPSTREAM=$((SPDX_UPSTREAM + 1))
                    if [ "$(git rev-parse -q --verify "$BASE:src/${path#"$UPSTREAM_DIR"}" 2>/dev/null || true)" != "$dsha" ]; then
                        printf 'spdx\t%s\tC2\n' "$loc" >> "$1"
                    fi
                    continue ;;
            esac
            if has -x -F -e "$path" "$WORK/exempt"; then
                SPDX_EXEMPTED=$((SPDX_EXEMPTED + 1))
                continue
            fi
            head -n "$SPDX_HEAD" "$WORK/spdx.blob" > "$WORK/spdx.head"
            if ! has -a -E -e "$SPDX_RE" "$WORK/spdx.head" || ! has -a -E -e "$NEWC_RE" "$WORK/spdx.head"; then
                printf 'spdx\t%s\tC1\n' "$loc" >> "$1"
            fi
        done < "$WORK/spdx.raw"
    done < "$WORK/tips.u"
}

# --- report -------------------------------------------------------------------------------
obj_field() {       # field of line $2 in raw object $1: header key or message:<n>
    awk -v L="$2" 'BEGIN { h = 1 }
        h && $0 == "" { if (NR == L) { print "header"; exit }; h = 0; next }
        h { if (substr($0, 1, 1) != " ") k = $1; if (NR == L) { print k; exit }; next }
        { m++; if (NR == L) { print "message:" m; exit } }' "$1"
}

label() {           # printable location of a hit ($3 its rule); never the matched text
    local name=$1 where=$2 rule=${3:-} sha path field
    case $name in
        blob.*)
            sha=${name#blob.}
            path=$(awk -F'\t' -v s="$sha" '$1 == s { print $2; exit }' "$WORK/blobs")
            if [ -z "$path" ] || withheld "$path"; then
                echo "blob ${sha:0:12}:$where"
            else
                echo "$path:$where"
            fi ;;
        commit.* | tag.*)
            sha=${name#*.}
            case $where in
                @*) field=${where#@} ;;
                *) field=$(obj_field "$WORK/c/$name" "$where") ;;
            esac
            echo "${name%%.*} ${sha:0:12} $field" ;;
        paths)
            path=$(sed -n "${where}p" "$WORK/c/paths")
            if [ "$rule" = N1 ] || withheld "$path"; then echo "path #$where"; else echo "path $path"; fi ;;
        refs)
            if [ $((where % 2)) -eq 1 ]; then field=local; else field=remote; fi
            echo "pushed ref $(((where + 1) / 2)) ($field name)" ;;
        text) echo "text:$where" ;;
        git-var) echo "git var ${where#@}" ;;
        spdx)
            path=${where#*:}
            if withheld "$path"; then echo "tip ${where%%:*} (path withheld)"; else echo "tip ${where%%:*} $path"; fi ;;
        *) echo "$name:$where" ;;
    esac
}

NPASS=0
NFAIL=0
criterion() {       # $1 id, $2 title, $3 hits file
    local n name where rule
    sort -u "$3" > "$3.u"
    n=$(wc -l < "$3.u")
    n=$((n))
    if [ "$n" -eq 0 ]; then
        echo "PASS: $1 $2"
        NPASS=$((NPASS + 1))
    else
        echo "FAIL: $1 $2: $n hit(s)"
        NFAIL=$((NFAIL + 1))
        while IFS=$'\t' read -r name where rule; do
            echo "  $(label "$name" "$where" "$rule") $rule"
        done < "$3.u" | sort
    fi
}

summary() {
    echo "SUMMARY $NPASS PASS $NFAIL FAIL"
    [ "$NFAIL" -eq 0 ]
}

content_criteria() {    # H2, H3 and H4 on the corpus
    : > "$WORK/h2"; : > "$WORK/h3"; : > "$WORK/h4"
    scan_local "$WORK/h2"
    criterion H2 "local paths [L1-L6]" "$WORK/h2"
    scan_docs "$WORK/h3"
    criterion H3 "docs-repository paths [D1-D7]" "$WORK/h3"
    scan_email "$WORK/h4"
    criterion H4 "e-mail addresses [E1]" "$WORK/h4"
}

deny_criterion() {      # H8 on the corpus
    : > "$WORK/h8"
    if [ "$DENY_STATE" = on ]; then
        scan_deny "$WORK/h8"
        criterion H8 "deny-list [X1-X$DENY_N]" "$WORK/h8"
    else
        echo "INFO: H8 deny-list skipped: the list is absent in CI"
    fi
}

ids_criterion() {       # H10 on the corpus
    : > "$WORK/h10"
    scan_ids "$WORK/h10"
    criterion H10 "docs-repository identifiers [N1]" "$WORK/h10"
}

# --- modes --------------------------------------------------------------------------------
run_ranges() {      # $1 = discover tags (1/0), $2 = pre-push (1/0)
    local ntags nblobs ncommits npaths
    git cat-file -e "$BASE^{commit}" 2>/dev/null || die "the base commit is not in this repository"
    load_upstream_addresses
    build_corpus "$1"
    ncommits=$(wc -l < "$WORK/commits"); ntags=$(wc -l < "$WORK/tags")
    nblobs=$(wc -l < "$WORK/blobs"); npaths=$(wc -l < "$WORK/c/paths")
    echo "scope: $((ncommits)) commits, $((ntags)) annotated tags, $((nblobs)) blobs, $((npaths)) paths"

    : > "$WORK/h1"; : > "$WORK/h5"; : > "$WORK/h6"; : > "$WORK/h7"
    scan_paths "$WORK/h1"
    criterion H1 "paths [P1-P3]" "$WORK/h1"
    content_criteria
    scan_ident "$WORK/h5"
    criterion H5 "identities [I1]" "$WORK/h5"
    if [ "$2" = 1 ]; then
        local v id e
        for v in GIT_AUTHOR_IDENT GIT_COMMITTER_IDENT; do
            id=$(git var "$v" 2>/dev/null) || id=
            e=${id#*<}; e=${e%%>*}
            [ -n "$id" ] && [ "$e" = "$OWN" ] || printf 'git-var\t@%s\tI2\n' "$v" >> "$WORK/h6"
        done
        criterion H6 "effective identity [I2]" "$WORK/h6"
    fi
    scan_message_form "$WORK/h7"
    criterion H7 "message form [M1]" "$WORK/h7"
    echo "INFO: H7w web-flow commits exempt from M1: $WEBFLOW_N"
    deny_criterion
    : > "$WORK/h9"
    scan_spdx "$WORK/h9"
    echo "INFO: H9 scope: $SPDX_TIPS tip(s), $SPDX_FILES added or modified file(s) against the base," \
        "$SPDX_EXEMPTED exempt, $SPDX_UPSTREAM under $UPSTREAM_DIR"
    criterion H9 "SPDX header, unchanged upstream files [C1-C2]" "$WORK/h9"
    ids_criterion
    summary
}

add_tip() {         # $1 = a revision; its commit is a tip for H9 (other objects are skipped)
    local c
    c=$(git rev-parse -q --verify "$1^{commit}" 2>/dev/null) || return 0
    printf '%s\n' "$c" >> "$WORK/tips"
}

mode_range() {
    local r
    new_work; load_allow; load_deny
    add_range "$1"
    : > "$WORK/tips"
    git rev-parse "$1" > "$WORK/revs" 2>/dev/null || die "git rev-parse failed for the range"
    while read -r r; do
        case $r in '^'*) ;; *) add_tip "$r" ;; esac
    done < "$WORK/revs"
    echo "stage H: range"
    run_ranges 1 0
}

is_zero() { [ -n "$1" ] && [ -z "${1//0/}" ]; }

mode_pre_push() {
    local lref lsha rref rsha nref=0
    new_work; load_allow; load_deny
    git cat-file -e "$BASE^{commit}" 2>/dev/null || die "the base commit is not in this repository"
    : > "$WORK/c/refs"
    : > "$WORK/tips"
    while read -r lref lsha rref rsha; do
        [ -n "$lref" ] || continue
        is_zero "$lsha" && continue                 # deletion
        nref=$((nref + 1))
        printf '%s\n%s\n' "$lref" "$rref" >> "$WORK/c/refs"
        add_tip "$lsha"
        if is_zero "$rsha" || ! git cat-file -e "$rsha^{commit}" 2>/dev/null; then
            add_range "$BASE..$lsha"
        else
            add_range "$rsha..$lsha"
        fi
    done
    echo "stage H: pre-push, $nref ref(s)"
    run_ranges 0 1
}

mode_text() {
    local nlines
    [ -f "$1" ] && [ -r "$1" ] || die "cannot read the text file"
    new_work; load_allow; load_deny
    cp -- "$1" "$WORK/c/text"
    : > "$WORK/upstream_lc"
    nlines=$(wc -l < "$WORK/c/text")
    echo "stage H: text, $((nlines)) line(s)"
    content_criteria
    deny_criterion
    ids_criterion
    summary
}

# --- hooks --------------------------------------------------------------------------------
hook_pre_push() {
    cat <<'EOF'
#!/usr/bin/env bash
# ffteast-gate-hook: installed by tests/gate/hygiene.sh --install-hook; reinstall, do not edit.
# Runs stage H on every push; refuses the push if the script is missing.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [ ! -f tests/gate/hygiene.sh ]; then
    echo "pre-push: tests/gate/hygiene.sh is missing in the work tree; push refused" >&2
    exit 1
fi
exec bash tests/gate/hygiene.sh --pre-push "$@"
EOF
}

hook_commit_msg() {
    cat <<'EOF'
#!/usr/bin/env bash
# ffteast-gate-hook: installed by tests/gate/hygiene.sh --install-hook; reinstall, do not edit.
# Rewrites the message to one short sentence; refuses the commit if the script is missing.
set -euo pipefail
msg=$1
case $msg in /*) ;; *) msg=$PWD/$msg ;; esac
cd "$(git rev-parse --show-toplevel)"
if [ ! -f tests/gate/commit-msg.sh ]; then
    echo "commit-msg: tests/gate/commit-msg.sh is missing in the work tree; commit refused" >&2
    exit 1
fi
exec bash tests/gate/commit-msg.sh "$msg"
EOF
}

write_hook() {      # $1 hooks dir, $2 hook name
    local f="$1/$2"
    if [ -e "$f" ] && ! grep -q -F "$HOOK_MARK" "$f"; then
        die "an existing $2 hook was not installed by hygiene.sh; it is left unchanged"
    fi
    case $2 in
        pre-push) hook_pre_push > "$f.new" ;;
        commit-msg) hook_commit_msg > "$f.new" ;;
    esac
    chmod 755 "$f.new"
    mv -f -- "$f.new" "$f"
    echo "installed the $2 hook"
}

mode_install_hook() {
    local hd
    [ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] \
        || die "run --install-hook inside the clone's work tree"
    if git config --get core.hooksPath > /dev/null 2>&1; then
        die "core.hooksPath is set, so the hooks of this clone would not run"
    fi
    hd=$(git rev-parse --path-format=absolute --git-path hooks 2>/dev/null) || die "git rev-parse failed"
    mkdir -p -- "$hd"
    write_hook "$hd" pre-push
    write_hook "$hd" commit-msg
}

# --- self-test ----------------------------------------------------------------------------
SP=0
SF=0
ctl_ok() { echo "PASS: $1"; SP=$((SP + 1)); }
ctl_bad() {
    echo "FAIL: $1"
    SF=$((SF + 1))
    if [ -f "$ST/log" ]; then
        grep -E '^(PASS|FAIL|INFO|ERROR): |^SUMMARY |^  [^ ].* [A-Z][0-9]*$' "$ST/log" | sed 's/^/    | /' || true
    fi
}

# st_commit <branch> <message-file> "<parents>" [add <path> <file> | rm <path>]...
st_commit() {
    local br=$1 msg=$2 parents=$3 idx="$ST/index" t c p sha
    local -a pargs=()
    shift 3
    for p in $parents; do pargs+=(-p "$p"); done
    rm -f -- "$idx"
    GIT_INDEX_FILE=$idx git read-tree "${parents%% *}"
    while [ $# -gt 0 ]; do
        case $1 in
            add)
                sha=$(git hash-object -w -- "$3")
                GIT_INDEX_FILE=$idx git update-index --add --cacheinfo "100644,$sha,$2"
                shift 3 ;;
            rm)
                GIT_INDEX_FILE=$idx git update-index --force-remove -- "$2"
                shift 2 ;;
            *) die "self-test: bad st_commit operation" ;;
        esac
    done
    t=$(GIT_INDEX_FILE=$idx git write-tree)
    c=$(git commit-tree "$t" "${pargs[@]}" -F "$msg")
    git update-ref "refs/heads/$br" "$c"
}

# st_signed <branch> <signature line> <message line>: a commit on the base with the tree of
# c_N1m and a gpgsig header in GitHub's form (the signature is not valid; nothing checks it)
st_signed() {
    printf 'tree %s\nparent %s\nauthor selftest <%s> 0 +0000\ncommitter selftest <%s> 0 +0000\n' \
        "$(git rev-parse "c_N1m^{tree}")" "$BASE" "$OWN" "$OWN" > "$ST/signed"
    printf 'gpgsig -----BEGIN PGP SIGNATURE-----\n \n %s\n -----END PGP SIGNATURE-----\n\n%s\n' \
        "$2" "$3" >> "$ST/signed"
    git update-ref "refs/heads/$1" "$(git hash-object -t commit -w -- "$ST/signed")"
}

# expect_red <case> <rule> <needle-file or -> <plain|word> <command...>: exit 1, a hit of
# <rule>, and the planted needle nowhere in the output
expect_red() {
    local name=$1 rule=$2 needle=$3 nmode=$4 rc=0 echoed=0
    shift 4
    "$@" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$needle" != - ]; then
        if [ "$nmode" = word ]; then
            grep -q -i -w -F -f "$needle" "$ST/log" && echoed=1
        else
            grep -q -i -F -f "$needle" "$ST/log" && echoed=1
        fi
    fi
    if [ "$rc" -eq 1 ] && grep -q -E "[[:space:]]$rule\$" "$ST/log" && [ "$echoed" -eq 0 ]; then
        ctl_ok "planted $name went red"
    else
        ctl_bad "planted $name did not go red as expected (exit $rc, echoed $echoed)"
    fi
}

expect_clean() {    # expect_clean <case> <command...>
    local name=$1 rc=0
    shift
    "$@" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -eq 0 ]; then ctl_ok "clean $name passed"; else ctl_bad "clean $name did not pass (exit $rc)"; fi
}

H() { bash "$SELF" "$@"; }
prepush_from_file() { bash "$SELF" --pre-push selftest selftest < "$ST/refs.in"; }

# st_hdr <comment marker>: the SPDX and copyright header lines, assembled independently of
# the rule patterns above (ST_SPDX, ST_NEWC are set in mode_self_test)
st_hdr() { printf '%s %s\n%s %s\n' "$1" "$ST_SPDX" "$1" "$ST_NEWC"; }

# red_blob <case> <rule> <needle>: one commit on the base that adds a file with the needle
# (and the SPDX header, so that only the planted rule goes red)
red_blob() {
    printf '%s\n' "$3" > "$ST/needle"
    { st_hdr '#'; printf 'planted: %s :end\n' "$3"; } > "$ST/content"
    printf 'Self-test case %s\n' "$1" > "$ST/msg"
    st_commit "c_$1" "$ST/msg" "$BASE" add selftest/planted.txt "$ST/content"
    expect_red "$1" "$2" "$ST/needle" plain H --range "$BASE..c_$1"
}

# norm_case <case> <expected line or ->: commit-msg.sh normaliser control on $ST/m.in
norm_case() {
    local name=$1 want=$2 rc=0
    cp "$ST/m.in" "$ST/m.work"
    : > "$ST/log"
    bash "$HERE/commit-msg.sh" "$ST/m.work" > /dev/null 2>&1 || rc=$?
    if [ "$want" = - ]; then
        if [ "$rc" -eq 1 ] && cmp -s "$ST/m.in" "$ST/m.work"; then
            ctl_ok "normaliser $name refused, file unchanged"
        else
            ctl_bad "normaliser $name: expected exit 1 and an unchanged file (exit $rc)"
        fi
    else
        printf '%s\n' "$want" > "$ST/m.want"
        if [ "$rc" -eq 0 ] && cmp -s "$ST/m.want" "$ST/m.work"; then
            ctl_ok "normaliser $name gave the expected sentence"
        else
            ctl_bad "normaliser $name: unexpected result (exit $rc)"
        fi
    fi
}

mode_self_test() {
    local wd=$1 top wdabs deny_src have_deny=0 bad web i s rc
    top=$(git rev-parse --show-toplevel 2>/dev/null) || die "run the self-test inside a git work tree"
    top=$(cd "$top" && pwd -P)
    mkdir -p -- "$wd" 2>/dev/null || die "cannot create the self-test work directory"
    wdabs=$(cd "$wd" && pwd -P)
    case "$wdabs/" in "$top/"*) die "the self-test work directory must be outside the repository" ;; esac
    git cat-file -e "$BASE^{commit}" 2>/dev/null || die "the base commit is not in this repository"
    [ -f "$HERE/commit-msg.sh" ] || die "commit-msg.sh is missing next to hygiene.sh"
    load_allow
    deny_src="$(git rev-parse --path-format=absolute --git-common-dir)/info/hygiene-deny"
    if [ -f "$deny_src" ]; then
        have_deny=1
    elif ! is_ci; then
        die "the private deny-list .git/info/hygiene-deny is missing"
    fi

    ST=$(mktemp -d "$wdabs/selftest.XXXXXX") || die "cannot create the throw-away directory"
    export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
    unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE EMAIL \
        GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_AUTHOR_DATE \
        GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL GIT_COMMITTER_DATE
    git -c init.defaultBranch=main init -q "$ST/repo" > /dev/null 2>&1 || die "git init failed"
    cd "$ST/repo"
    git fetch -q --no-tags "$top" "$BASE:refs/heads/base" > /dev/null 2>&1 \
        || die "cannot fetch the base commit into the throw-away repository"
    git config user.name selftest
    git config user.email "$OWN"
    if [ "$have_deny" = 1 ]; then
        mkdir -p .git/info
        cp -- "$deny_src" .git/info/hygiene-deny
    fi
    echo "stage H self-test: throw-away repository from the base commit"

    bad="x""@example.invalid"
    web="noreply""@github.com"
    ST_SPDX="SPDX-License-""Identifier: BSD-3-Clause"
    ST_NEWC="Copyright (c) 2025–2026 Wojciech Czaple""jewicz"

    # 1. one commit per pattern form of the local-path and docs-path rules; the planted
    #    strings are written independently of the rule patterns above
    red_blob L1 L1 '/ho''me/user/src/ffts'
    red_blob L2 L2 '/Use''rs/user/src/ffts'
    red_blob L3 L3 '/tmp/cla''ude-1000/work'
    red_blob L4 L4 'cd ~''/src/ffts'
    red_blob L5 L5 '$HO''ME/src/ffts'
    red_blob L6 L6 '${HO''ME}/src/ffts'
    red_blob D1 D1 'docs/arm64''-port'
    red_blob D2 D2 'docs/i''sa'
    red_blob D3 D3 'port-anal''ysis/'
    red_blob D4 D4 'anal''ysis/'
    red_blob D5 D5 'P0''3-probes/'
    red_blob D6-tools D6 '0''7-baseline-empirical-tools'
    red_blob D6-artifacts D6 '0''3-neon-static-asm-artifacts'
    red_blob D7 D7 'G0''1-G12-tools'

    # 2. a non-allow-listed address in a file, as author, committer, tagger, in a trailer
    red_blob E1-file E1 "$bad"
    printf '%s\n' "$bad" > "$ST/needle"
    { st_hdr '#'; printf 'clean\n'; } > "$ST/content"
    printf 'Self-test case I1-author\n' > "$ST/msg"
    GIT_AUTHOR_NAME=X GIT_AUTHOR_EMAIL=$bad st_commit c_I1a "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red I1-author I1 "$ST/needle" plain H --range "$BASE..c_I1a"
    printf 'Self-test case I1-committer\n' > "$ST/msg"
    GIT_COMMITTER_NAME=X GIT_COMMITTER_EMAIL=$bad st_commit c_I1c "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red I1-committer I1 "$ST/needle" plain H --range "$BASE..c_I1c"
    printf 'Self-test case I1-tagger\n' > "$ST/msg"
    st_commit c_I1t "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    GIT_COMMITTER_NAME=X GIT_COMMITTER_EMAIL=$bad git tag -a -m "Self-test tag" t_I1t c_I1t
    expect_red I1-tagger I1 "$ST/needle" plain H --range "$BASE..c_I1t"
    printf 'Self-test case E1-trailer\n\nCo-authored-by: X <%s>\n' "$bad" > "$ST/msg"
    st_commit c_E1t "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red E1-trailer E1 "$ST/needle" plain H --range "$BASE..c_E1t"

    # 3. path rules
    printf 'Self-test case P1\n' > "$ST/msg"
    st_commit c_P1 "$ST/msg" "$BASE" add CLAUDE.md "$ST/content"
    expect_red P1 P1 - plain H --range "$BASE..c_P1"
    printf 'Self-test case P2\n' > "$ST/msg"
    st_commit c_P2 "$ST/msg" "$BASE" add 'docs/arm64''-port/notes.txt' "$ST/content"
    expect_red P2 P2 - plain H --range "$BASE..c_P2"
    printf 'Self-test case P3\n' > "$ST/msg"
    st_commit c_P3 "$ST/msg" "$BASE" add 'docs/i''sa/page.txt' "$ST/content"
    expect_red P3 P3 - plain H --range "$BASE..c_P3"

    # 4. add-then-remove: red although the tip tree equals the base tree
    s='/ho''me/user/src/ffts'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'planted: %s :end\n' "$s" > "$ST/planted"
    printf 'Self-test case add\n' > "$ST/msg"
    st_commit c_add "$ST/msg" "$BASE" add selftest/planted.txt "$ST/planted"
    printf 'Self-test case remove\n' > "$ST/msg"
    st_commit c_addrm "$ST/msg" c_add rm selftest/planted.txt
    expect_red add-then-remove L1 "$ST/needle" plain H --range "$BASE..c_addrm"

    # 5. --text input with a local path
    printf 'A pull request body.\n\nIt names %s by mistake.\n' "$s" > "$ST/text.md"
    expect_red text L1 "$ST/needle" plain H --text "$ST/text.md"

    # 5a. a pushed ref name (pre-push interface, ref lines from a file)
    s='port-anal''ysis/x'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'Self-test case ref name\n' > "$ST/msg"
    st_commit c_ref "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    printf 'refs/heads/%s %s refs/heads/%s %s\n' "$s" "$(git rev-parse c_ref)" "$s" \
        0000000000000000000000000000000000000000 > "$ST/refs.in"
    expect_red ref-name D3 "$ST/needle" plain prepush_from_file

    # 6. message form
    printf 'Self-test case M1-body\n\nA body line.\n' > "$ST/msg"
    st_commit c_M1b "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red M1-body M1 - plain H --range "$BASE..c_M1b"
    printf 'Self-test case M1-trailer\n\nSigned-off-by: selftest <%s>\n' "$OWN" > "$ST/msg"
    st_commit c_M1t "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red M1-trailer M1 - plain H --range "$BASE..c_M1t"
    s="Self-test case M1-long "
    while [ "${#s}" -lt 73 ]; do s="${s}x"; done
    printf '%s\n' "$s" > "$ST/msg"
    st_commit c_M1l "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_red M1-73-characters M1 - plain H --range "$BASE..c_M1l"

    # 6a. identifiers of the private documentation (N1): red in --text input (one form of the
    #     pattern per line, each reported), in a commit message (also after a signature
    #     block), in a path, in a pushed annotated tag and in a pushed branch name; clean for
    #     near-misses (among them compiler flags and register names) and inside a signature
    #     block. The planted identifiers are assembled from pieces.
    printf '%s\n' 'D''24' 'HZ''12' 'PD''5' 'P0''6c' 'G0''1' 'DM''7' 'MA''2' 'O''1' 'Q''3' > "$ST/needle"
    { printf 'A pull request body.\n\n'; sed 's/^/It cites /; s/$/ by mistake./' "$ST/needle"; } > "$ST/text.md"
    expect_red N1-text N1 "$ST/needle" word H --text "$ST/text.md"
    if ! grep -q '^FAIL: H10 .*: 9 hit(s)$' "$ST/log"; then ctl_bad "N1 did not report every planted form"; fi
    { st_hdr '#'; printf 'clean\n'; } > "$ST/n1.txt"
    s='PD''12'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'Self-test case N1 in a commit message, %s\n' "$s" > "$ST/msg"
    st_commit c_N1m "$ST/msg" "$BASE" add selftest/clean.txt "$ST/n1.txt"
    expect_red N1-commit-message N1 "$ST/needle" word H --range "$BASE..c_N1m"
    st_signed c_N1sm 'wsFcBAABCAAQ' "Self-test case N1 after a signature block, $s"
    expect_red N1-message-of-a-signed-commit N1 "$ST/needle" word H --range "$BASE..c_N1sm"
    s='D''24'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'Self-test case N1 in a path\n' > "$ST/msg"
    st_commit c_N1p "$ST/msg" "$BASE" add "selftest/$s.txt" "$ST/n1.txt"
    expect_red N1-path N1 "$ST/needle" word H --range "$BASE..c_N1p"
    printf 'Self-test case N1 in a tag message\n' > "$ST/msg"
    st_commit c_N1t "$ST/msg" "$BASE" add selftest/clean.txt "$ST/n1.txt"
    s='HZ''3'
    printf '%s\n' "$s" > "$ST/needle"
    git tag -a -m "Release notes that cite $s" t_N1 c_N1t
    printf 'refs/tags/t_N1 %s refs/tags/t_N1 %s\n' "$(git rev-parse t_N1)" \
        0000000000000000000000000000000000000000 > "$ST/refs.in"
    expect_red N1-pushed-tag N1 "$ST/needle" word prepush_from_file
    s='Q''7'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'Self-test case N1 in a commit message, answer to %s\n' "$s" > "$ST/msg"
    st_commit c_N1q "$ST/msg" "$BASE" add selftest/clean.txt "$ST/n1.txt"
    expect_red N1-question-number-in-a-commit-message N1 "$ST/needle" word H --range "$BASE..c_N1q"
    s='O''2'
    printf '%s\n' "$s" > "$ST/needle"
    printf 'refs/heads/%s-loads %s refs/heads/%s-loads %s\n' "$s" "$(git rev-parse c_N1t)" "$s" \
        0000000000000000000000000000000000000000 > "$ST/refs.in"
    expect_red N1-step-number-in-a-branch-name N1 "$ST/needle" word prepush_from_file
    s='It builds with -O1, -O2 and -O3 and checks the d24, d8 and q3 registers, the 2-D and N-D transforms, stages S5 and H9'
    printf 'A pull request body.\n\n%s.\n' "$s" > "$ST/text.md"
    expect_clean N1-near-misses-in-text H --text "$ST/text.md"
    printf 'Self-test case N1 near-misses d24 q3 2-D N-D S5 H9 -O1 -O2 -O3\n' > "$ST/msg"
    st_commit c_N1n "$ST/msg" "$BASE" add selftest/clean.txt "$ST/n1.txt"
    expect_clean N1-near-misses-in-a-commit-message H --range "$BASE..c_N1n"
    git tag -a -m "Release notes: $s." t_N1n c_N1t
    printf 'refs/tags/t_N1n %s refs/tags/t_N1n %s\n' "$(git rev-parse t_N1n)" \
        0000000000000000000000000000000000000000 > "$ST/refs.in"
    expect_clean N1-near-misses-in-a-pushed-tag prepush_from_file
    st_signed c_N1s 'wsFc+PD''12/AAAA' 'Self-test case N1 inside a signature block'
    expect_clean N1-inside-a-signature-block H --range "$BASE..c_N1s"

    # 7. every deny-list entry (only where the list exists)
    if [ "$have_deny" = 1 ]; then
        mkdir -p "$ST/d"
        i=0
        while IFS= read -r s || [ -n "$s" ]; do
            s=$(trim "${s%$'\r'}")
            [ -n "$s" ] || continue
            case $s in '#'*) continue ;; esac
            i=$((i + 1))
            printf '%s\n' "$s" > "$ST/d/needle"
            { st_hdr '#'; printf 'planted: %s :end\n' "$s" | tr 'a-z' 'A-Z'; } > "$ST/d/content"
            printf 'Self-test case X%s\n' "$i" > "$ST/msg"
            st_commit "c_X$i" "$ST/msg" "$BASE" add selftest/planted.txt "$ST/d/content"
            expect_red "X$i" "X$i" "$ST/d/needle" word H --range "$BASE..c_X$i"
        done < .git/info/hygiene-deny
    else
        echo "INFO: deny-list absent (CI): deny-list controls skipped"
    fi

    # 8. clean controls
    { st_hdr '#'; printf 'A clean line of text.\n'; } > "$ST/content"
    printf 'Self-test case clean\n' > "$ST/msg"
    st_commit c_clean "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_clean commit H --range "$BASE..c_clean"
    printf 'Self-test case web-flow committer\n' > "$ST/msg"
    GIT_COMMITTER_NAME=GitHub GIT_COMMITTER_EMAIL=$web st_commit c_web "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_clean web-flow-committer H --range "$BASE..c_web"
    printf 'Merge pull request #1 from owner/branch\n\nSelf-test merge body\n' > "$ST/msg"
    GIT_COMMITTER_NAME=GitHub GIT_COMMITTER_EMAIL=$web st_commit c_merge "$ST/msg" "$BASE c_clean"
    expect_clean web-flow-merge-with-body H --range "$BASE..c_merge"
    if ! grep -q 'exempt from M1: 1$' "$ST/log"; then ctl_bad "web-flow merge not counted on the INFO line"; fi
    { st_hdr '#'; git cat-file blob "$BASE:.gitignore"; } > "$ST/gitignore"
    printf 'CLAUDE.local.md\n' >> "$ST/gitignore"
    printf 'Self-test case gitignore\n' > "$ST/msg"
    st_commit c_gi "$ST/msg" "$BASE" add .gitignore "$ST/gitignore"
    expect_clean gitignore-entry H --range "$BASE..c_gi"
    s="Self-test case M1-limit "
    while [ "${#s}" -lt 72 ]; do s="${s}x"; done
    printf '%s\n' "$s" > "$ST/msg"
    st_commit c_M72 "$ST/msg" "$BASE" add selftest/clean.txt "$ST/content"
    expect_clean 72-character-message H --range "$BASE..c_M72"
    git grep -a -h -o -E -e "$EMAIL_RE" "$BASE" > "$ST/upstream" 2>/dev/null || true
    if [ -s "$ST/upstream" ]; then
        { st_hdr '#'; sed -n 1p "$ST/upstream"; } > "$ST/content"
        printf 'Self-test case upstream address\n' > "$ST/msg"
        st_commit c_up "$ST/msg" "$BASE" add selftest/upstream.txt "$ST/content"
        expect_clean upstream-address-in-blob H --range "$BASE..c_up"
    fi

    # 8a. SPDX header (H9): red without either line, beyond line 50, and for a file under
    #     tools/upstream/ that is not upstream's; clean with both lines, when exempt, for a
    #     deletion, and for an upstream source moved to tools/upstream/
    printf '/*\n * %s\n */\nint selftest;\n' "$ST_NEWC" > "$ST/spdx.c"
    printf 'Self-test case C1-no-SPDX-line\n' > "$ST/msg"
    st_commit c_C1s "$ST/msg" "$BASE" add selftest/new.c "$ST/spdx.c"
    expect_red C1-no-SPDX-line C1 - plain H --range "$BASE..c_C1s"
    printf '/*\n * %s\n */\nint selftest;\n' "$ST_SPDX" > "$ST/spdx.c"
    printf 'Self-test case C1-no-copyright-line\n' > "$ST/msg"
    st_commit c_C1c "$ST/msg" "$BASE" add selftest/new.c "$ST/spdx.c"
    expect_red C1-no-copyright-line C1 - plain H --range "$BASE..c_C1c"
    { git cat-file blob "$BASE:src/ffts.c"; printf '/* a modified upstream file */\n'; } > "$ST/spdx.c"
    printf 'Self-test case C1-modified-upstream-file\n' > "$ST/msg"
    st_commit c_C1m "$ST/msg" "$BASE" add src/ffts.c "$ST/spdx.c"
    expect_red C1-modified-upstream-file C1 - plain H --range "$BASE..c_C1m"
    { for i in $(seq 50); do printf '# line %s\n' "$i"; done; st_hdr '#'; } > "$ST/spdx.sh"
    printf 'Self-test case C1-header-after-line-50\n' > "$ST/msg"
    st_commit c_C1l "$ST/msg" "$BASE" add selftest/late.sh "$ST/spdx.sh"
    expect_red C1-header-after-line-50 C1 - plain H --range "$BASE..c_C1l"
    git cat-file blob "$BASE:src/neon_static.s" > "$ST/upstream.s"
    printf 'Self-test case moved upstream source\n' > "$ST/msg"
    st_commit c_C2m "$ST/msg" "$BASE" rm src/neon_static.s add tools/upstream/neon_static.s "$ST/upstream.s"
    expect_clean moved-upstream-source H --range "$BASE..c_C2m"
    { printf '@ %s\n' "$ST_NEWC"; cat "$ST/upstream.s"; } > "$ST/changed.s"
    printf 'Self-test case C2-changed-upstream-source\n' > "$ST/msg"
    st_commit c_C2c "$ST/msg" "$BASE" rm src/neon_static.s add tools/upstream/neon_static.s "$ST/changed.s"
    expect_red C2-changed-upstream-source C2 - plain H --range "$BASE..c_C2c"
    { printf '/*\n'; st_hdr ' *'; printf ' */\n'; } > "$ST/spdx.h"
    printf 'Self-test case C2-new-file-under-tools-upstream\n' > "$ST/msg"
    st_commit c_C2s "$ST/msg" "$BASE" add tools/upstream/new.h "$ST/spdx.h"
    expect_red C2-new-file-under-tools-upstream C2 - plain H --range "$BASE..c_C2s"
    printf 'Self-test case C1 at the pushed tip\n' > "$ST/msg"
    st_commit c_C1p "$ST/msg" c_C1s add selftest/clean.txt "$ST/content"
    printf 'refs/heads/spdx %s refs/heads/spdx %s\n' "$(git rev-parse c_C1p)" "$(git rev-parse c_C1s)" > "$ST/refs.in"
    expect_red C1-pre-push-tip-against-base C1 - plain prepush_from_file
    { printf '/*\n'; st_hdr ' *'; printf ' */\nint selftest;\n'; } > "$ST/spdx.c"
    printf 'Self-test case new file with the header\n' > "$ST/msg"
    st_commit c_C0 "$ST/msg" "$BASE" add selftest/new.c "$ST/spdx.c"
    expect_clean new-file-with-SPDX-header H --range "$BASE..c_C0"
    { st_hdr '#'; printf 'selftest/exempt.txt\n'; } > "$ST/spdx.exempt"
    printf 'no comment possible\n' > "$ST/spdx.txt"
    printf 'Self-test case exempt file\n' > "$ST/msg"
    st_commit c_C0e "$ST/msg" "$BASE" add tests/gate/spdx-exempt.txt "$ST/spdx.exempt" \
        add selftest/exempt.txt "$ST/spdx.txt"
    expect_clean exempt-file-without-header H --range "$BASE..c_C0e"
    printf 'Self-test case deleted upstream file\n' > "$ST/msg"
    st_commit c_C0d "$ST/msg" "$BASE" rm src/ffts.c
    expect_clean deleted-upstream-file H --range "$BASE..c_C0d"

    # 9. commit-msg.sh normaliser
    printf '# Please enter the commit message.\n\n   Add the frobnicator  to\tthe gate.  It is new\n\nA longer body.\n\nCo-authored-by: X <%s>\n# ------------------------ >8 ------------------------\nOther text.\n' "$bad" \
        > "$ST/m.in"
    norm_case body-and-trailer "Add the frobnicator to the gate"
    printf 'Add x. Then y\n' > "$ST/m.in"
    norm_case first-sentence "Add x"
    printf 'Bump to 0.9.0.\n' > "$ST/m.in"
    norm_case version-dots "Bump to 0.9.0"
    printf 'Split a; then b\n' > "$ST/m.in"
    norm_case semicolon "Split a"
    s="Normaliser case long "
    while [ "${#s}" -lt 73 ]; do s="${s}x"; done
    printf '%s\n' "$s" > "$ST/m.in"
    norm_case 73-characters -
    printf '# only a comment\n\n' > "$ST/m.in"
    norm_case empty -

    # 10. hooks in the throw-away clone: install, push to a local bare repository, commit
    mkdir -p tests/gate
    cp -- "$SELF" "$ALLOW_FILE" "$HERE/commit-msg.sh" tests/gate/
    git checkout -q -B hk "$BASE" > /dev/null 2>&1 || die "git checkout failed"
    git init -q --bare "$ST/remote.git" > /dev/null 2>&1 || die "git init --bare failed"
    rc=0; bash tests/gate/hygiene.sh --install-hook > "$ST/log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] && [ -x .git/hooks/pre-push ] && [ -x .git/hooks/commit-msg ]; then
        ctl_ok "hooks installed (pre-push, commit-msg)"
    else
        ctl_bad "hook installation failed (exit $rc)"
    fi
    rc=0; git push -q "$ST/remote.git" "c_L1:refs/heads/c_L1" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -ne 0 ] && grep -q -E '[[:space:]]L1$' "$ST/log" \
        && ! git --git-dir="$ST/remote.git" rev-parse -q --verify refs/heads/c_L1 > /dev/null; then
        ctl_ok "hook refused a planted push"
    else
        ctl_bad "hook did not refuse a planted push (exit $rc)"
    fi
    rc=0; git push -q "$ST/remote.git" "c_clean:refs/heads/c_clean" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -eq 0 ] && git --git-dir="$ST/remote.git" rev-parse -q --verify refs/heads/c_clean > /dev/null; then
        ctl_ok "hook accepted a clean push"
    else
        ctl_bad "hook did not accept a clean push (exit $rc)"
    fi
    rc=0
    GIT_COMMITTER_EMAIL=$bad git push -q "$ST/remote.git" "c_M72:refs/heads/c_M72" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -ne 0 ] && grep -q -E '[[:space:]]I2$' "$ST/log" \
        && ! git --git-dir="$ST/remote.git" rev-parse -q --verify refs/heads/c_M72 > /dev/null; then
        ctl_ok "planted effective identity went red (hook refused the push)"
    else
        ctl_bad "hook did not refuse a push under a foreign effective identity (exit $rc)"
    fi
    printf '  Add a hook control.  More words\n\nBody.\n\nCo-authored-by: X <%s>\n' "$bad" > "$ST/m.hook"
    rc=0; git commit -q --allow-empty -F "$ST/m.hook" > "$ST/log" 2>&1 < /dev/null || rc=$?
    git cat-file commit HEAD | sed '1,/^$/d' > "$ST/m.got"
    printf 'Add a hook control\n' > "$ST/m.want"
    if [ "$rc" -eq 0 ] && cmp -s "$ST/m.want" "$ST/m.got"; then
        ctl_ok "commit-msg hook wrote one sentence"
    else
        ctl_bad "commit-msg hook did not normalise the message (exit $rc)"
    fi
    mv -- tests/gate/hygiene.sh "$ST/hygiene.off"
    rc=0; git push -q "$ST/remote.git" "c_web:refs/heads/c_web" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -ne 0 ] && ! git --git-dir="$ST/remote.git" rev-parse -q --verify refs/heads/c_web > /dev/null; then
        ctl_ok "hook refused a push without the script"
    else
        ctl_bad "hook did not refuse a push without the script (exit $rc)"
    fi
    mv -- "$ST/hygiene.off" tests/gate/hygiene.sh
    mv -- tests/gate/commit-msg.sh "$ST/commit-msg.off"
    s=$(git rev-parse HEAD)
    rc=0; git commit -q --allow-empty -m "Self-test commit" > "$ST/log" 2>&1 < /dev/null || rc=$?
    if [ "$rc" -ne 0 ] && [ "$(git rev-parse HEAD)" = "$s" ]; then
        ctl_ok "hook refused a commit without the normaliser"
    else
        ctl_bad "hook did not refuse a commit without the normaliser (exit $rc)"
    fi
    mv -- "$ST/commit-msg.off" tests/gate/commit-msg.sh

    echo "SUMMARY $SP PASS $SF FAIL"
    [ "$SF" -eq 0 ]
}

# --- main ---------------------------------------------------------------------------------
case ${1:-} in
    '' | --ci)
        [ $# -le 1 ] || usage
        git rev-parse --git-dir > /dev/null 2>&1 || die "not inside a git repository"
        mode_range "$BASE..HEAD" ;;
    --range)
        [ $# -eq 2 ] && [ -n "$2" ] || usage
        git rev-parse --git-dir > /dev/null 2>&1 || die "not inside a git repository"
        mode_range "$2" ;;
    --pre-push)
        [ $# -eq 3 ] || usage
        git rev-parse --git-dir > /dev/null 2>&1 || die "not inside a git repository"
        mode_pre_push ;;
    --text)
        [ $# -eq 2 ] || usage
        git rev-parse --git-dir > /dev/null 2>&1 || die "not inside a git repository"
        mode_text "$2" ;;
    --self-test)
        [ $# -eq 2 ] && [ -n "$2" ] || usage
        mode_self_test "$2" ;;
    --install-hook)
        [ $# -eq 1 ] || usage
        mode_install_hook ;;
    *) usage ;;
esac
