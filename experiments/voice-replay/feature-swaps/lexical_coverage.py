"""Aggregate text-only eligibility audit. See docs/roadmap.md."""
import json
import os
import re
import stat
import sys
import unicodedata


def read_lines(path, limit):
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise ValueError
    with open(path, 'rb') as file:
        data = file.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError
    return data.decode('utf-8').splitlines()


def audit(metadata, vocabulary):
    words = set()
    for line in read_lines(vocabulary, 8 * 1024 * 1024):
        if not re.fullmatch("[a-z']{1,128}", line.lower()):
            raise ValueError
        words.add(line.lower())
    ids, texts = set(), set()
    total = known = complete = 0
    for line in read_lines(metadata, 1024 * 1024):
        identifier, text = line.split('\t')
        identifier = unicodedata.normalize('NFKC', identifier).strip().casefold()
        tokens = re.findall("[a-z']+", text.lower())
        key = tuple(tokens)
        if (not identifier or len(identifier) > 128 or identifier in ids
                or any(unicodedata.category(char).startswith('C') for char in identifier)
                or not tokens or key in texts or len(text) > 4096 or len(ids) >= 10000):
            raise ValueError
        ids.add(identifier)
        texts.add(key)
        hits = sum(word in words for word in tokens)
        known += hits
        total += len(tokens)
        complete += hits == len(tokens)
    return dict(prompts=len(ids), known_occurrences=known,
                unknown_occurrences=total-known, fully_covered_prompts=complete)


if __name__ == '__main__':
    try:
        if len(sys.argv) != 3:
            raise ValueError
        print(json.dumps(audit(*sys.argv[1:]), sort_keys=True))
    except (ValueError, OSError, OverflowError):
        sys.exit('Invalid local metadata or vocabulary; see docs/roadmap.md.')
