#! /bin/bash

DIR="$(dirname $(readlink -f "$0"))"
cd "$DIR" || exit 1

xit=0

for file in $(ls *.sha1sum)
do
  echo "Checking : $file"
  if ! cat "$file" | sha1sum -c
  then
    echo "Failed: $file"
    xit=2
  fi
done

[[ "$xit" -eq 2 ]] && touch "/home/generative/$(basename $0).failed"
touch "/home/generative/$(basename $0).done"

exit "$xit"