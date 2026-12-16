#!/bin/bash
# Written because the hf CLI was not usable on our prep host; plain curl with resume and a size check per file.
# hfget.sh REPO REVISION DEST [grep-regex] — download a HF repo's files with curl (resume), then check sizes.
set -u; repo=$1 rev=$2 dest=$3 re=${4:-.}
mkdir -p "$dest"; cd "$dest" || exit 1
curl -sf "https://huggingface.co/api/models/$repo/tree/$rev?recursive=true" -o .tree.json || { echo "tree fetch failed"; exit 1; }
RE="$re" python3 -I -c 'import json,os,re; r=re.compile(os.environ["RE"]); [print(e["size"], e["path"]) for e in json.load(open(".tree.json")) if e["type"]=="file" and r.search(e["path"])]' > .files
while read -r size path; do
  [ -f "$path" ] && [ "$(stat -c %s "$path")" = "$size" ] && continue
  mkdir -p "$(dirname "$path")"
  for try in 1 2 3 4 5; do curl -sSfL -C - -o "$path" "https://huggingface.co/$repo/resolve/$rev/$path" && break; sleep 10; done
  [ "$(stat -c %s "$path")" = "$size" ] || { echo "SIZE MISMATCH $path"; exit 1; }
done < .files
echo "ok $(wc -l < .files) files, $(du -sh . | cut -f1)"
