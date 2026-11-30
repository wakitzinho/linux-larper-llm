#!/usr/bin/env python3
"""
DiscordChatExporter JSON  ->  plain-text next-token corpus.

Only a handful of fields in the export are useful for training:

    timestamp       chronological order + train/val split
    type            keep "Default" and "Reply" only
    author          speaker name, filter out bots
    content         the actual message text
    mentions        resolve <@123> to the real @nickname
    reference       reply target (kept only in the optional JSONL)
    attachments     optional <attachment> marker

Everything else -- roles, colours, avatars, embeds, reactions, stickers,
guild/channel metadata, interaction payloads -- is discarded.

Output format is one message per line, in chronological order:

    alice: lol no
    bob: why
    carol: because the server is

That is the right format for continued pretraining: the model learns
"given these lines, what line comes next", and the speaker names come for
free because they are part of the text.

The last `--val-frac` of messages (by time) become validation. Everything
earlier becomes training. The split is chronological on purpose -- a random
split would let the model see the future.

Usage:
    python scripts/discord_to_corpus.py \
        --input discord-exports/ \
        --out-dir data/processed/ \
        --scrub-pii

    # just look at the file, don't write anything
    python scripts/discord_to_corpus.py --inspect --input path/to/export.json

Works on a single .json file or a directory (recursively), so a full-server
export with one file per channel is fine.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- cleaning ----

MENTION = re.compile(r"<@!?(\d+)>")
ROLE = re.compile(r"<@&(\d+)>")
CHANNEL = re.compile(r"<#(\d+)>")
EMOJI = re.compile(r"<a?:(\w+):\d+>")
URL = re.compile(r"https?://\S+")
SPOILER = re.compile(r"\|\|(.+?)\|\|")
URL_ONLY = re.compile(r"^(?:<url>\s*)+$")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# deliberately conservative: +CC or (XXX) XXX-XXXX style, not bare digits
PHONE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")
ZERO_WIDTH = re.compile(r"[\u200b-\u200f\ufeff\u2060]")

KEEP_TYPES = {"Default", "Reply"}
DROP_TYPES = {
    "GuildMemberJoin", "ThreadCreated", "ChannelPinnedMessage", "PollResult",
    "RecipientAdd", "RecipientRemove", "ChannelNameChange", "ChannelIconChange",
    "Call", "ChannelFollowAdd", "GuildDiscoveryDisqualified",
    "GuildDiscoveryRequalified", "GuildDiscoveryGracePeriodInitialWarning",
    "GuildDiscoveryGracePeriodFinalWarning", "ThreadCreated",
}


def clean(
    text: str,
    mentions: dict[str, str],
    scrub_pii: bool,
    scrub_phone: bool,
) -> str:
    text = SPOILER.sub(r"\1", text)
    text = MENTION.sub(lambda m: "@" + mentions.get(m.group(1), "user"), text)
    text = ROLE.sub("@role", text)
    text = CHANNEL.sub("#channel", text)
    text = EMOJI.sub(r":\1:", text)
    text = URL.sub("<url>", text)
    if scrub_pii:
        text = EMAIL.sub("<email>", text)
        text = IPV4.sub("<ip>", text)
        if scrub_phone:
            text = PHONE.sub("<phone>", text)
    text = ZERO_WIDTH.sub("", text)
    # one line per message: collapse every run of whitespace, newlines included
    text = " ".join(text.split())
    return text.strip()


# ------------------------------------------------------------------ export ----

def read_channel_name(path: Path, head_bytes: int = 2 << 20) -> str:
    """Cheaply pull the channel name out of the JSON header."""
    try:
        with path.open(encoding="utf-8") as fh:
            head = fh.read(head_bytes)
    except (OSError, UnicodeDecodeError):
        return path.stem

    idx = head.find('"channel"')
    if idx == -1:
        return path.stem

    rest = head[idx + len('"channel"'):].lstrip()
    if rest.startswith(":"):
        rest = rest[1:].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest)
    except json.JSONDecodeError:
        return path.stem
    return obj.get("name") or path.stem


def iter_messages(path: Path, chunk_size: int = 4 << 20):
    """Stream the `messages` array without loading the whole file.

    An 800 MB export would balloon to several GB as Python dicts; this keeps
    memory flat at roughly one chunk plus one message.
    """
    dec = json.JSONDecoder()
    with path.open(encoding="utf-8") as fh:
        buf = fh.read(chunk_size)
        marker = '"messages"'
        while marker not in buf:
            more = fh.read(chunk_size)
            if not more:
                raise RuntimeError(f"{path}: no 'messages' array found")
            buf += more

        pos = buf.index("[", buf.index(marker)) + 1

        while True:
            n = len(buf)
            while pos < n and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= n:
                more = fh.read(chunk_size)
                if not more:
                    break
                buf = buf[pos:] + more
                pos = 0
                continue
            if buf[pos] == "]":
                break
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                more = fh.read(chunk_size)
                if not more:
                    raise
                buf = buf[pos:] + more
                pos = 0
                continue
            yield obj
            pos = end
            if pos > chunk_size:  # compact the buffer now and then
                buf = buf[pos:]
                pos = 0


def message_to_row(msg: dict, args) -> tuple[float, str, str, str, str | None, str] | None:
    """Return (epoch, line, author, content, reply_to, timestamp) or None."""
    if msg.get("type") not in KEEP_TYPES:
        return None

    author = msg.get("author") or {}
    if author.get("isBot") and not args.keep_bots:
        return None

    name = (author.get("nickname") or author.get("name") or "").strip()
    if not name:
        return None
    if name == "Deleted User" and args.drop_deleted:
        return None

    mentions = {
        m.get("id"): (m.get("nickname") or m.get("name") or "user")
        for m in (msg.get("mentions") or [])
        if m.get("id")
    }

    content = msg.get("content") or ""
    if args.mark_attachments and msg.get("attachments"):
        content = f"{content} <attachment>" if content.strip() else "<attachment>"

    content = clean(content, mentions, args.scrub_pii, args.scrub_phone)
    if not content:
        return None  # attachment-only / embed-only / sticker-only
    if len(content) < args.min_len:
        return None
    if not args.keep_links and URL_ONLY.fullmatch(content):
        return None  # link-only post: no usable language
    if args.drop_commands and content[0] in "!/?." and len(content) < 40:
        return None  # bot commands and one-char noise

    line = f"{name}: {content}"
    if args.dedupe and line == message_to_row.prev:
        return None
    message_to_row.prev = line

    ts = msg.get("timestamp") or ""
    try:
        epoch = datetime.fromisoformat(ts).timestamp()
    except (ValueError, TypeError):
        epoch = 0.0

    reply_to = (msg.get("reference") or {}).get("messageId")
    return epoch, line, name, content, reply_to, ts


message_to_row.prev = None


# -------------------------------------------------------------------- main ----

def inspect(path: Path, args) -> None:
    """Report what is in the export and which fields survive filtering."""
    types: Counter[str] = Counter()
    bots: Counter[str] = Counter()
    authors: Counter[str] = Counter()
    total = kept = refs = attachments = embeds = empty = 0
    min_len, max_len = 10**9, 0

    for msg in iter_messages(path):
        total += 1
        types[msg.get("type") or "?"] += 1
        author = msg.get("author") or {}
        if author.get("isBot"):
            bots[author.get("name") or "?"] += 1
        else:
            authors[author.get("nickname") or author.get("name") or "?"] += 1
        if msg.get("reference"):
            refs += 1
        if msg.get("attachments"):
            attachments += 1
        if msg.get("embeds"):
            embeds += 1
        c = (msg.get("content") or "").strip()
        if not c:
            empty += 1
        min_len = min(min_len, len(c))
        max_len = max(max_len, len(c))
        if message_to_row(msg, args) is not None:
            kept += 1

    print(f"file:       {path}")
    print(f"channel:    {read_channel_name(path)}")
    print(f"messages:   {total:,}")
    print(f"would keep: {kept:,} ({kept / total:.1%})")
    print(f"empty text: {empty:,}   with replies: {refs:,}   "
          f"with attachments: {attachments:,}   with embeds: {embeds:,}")
    print(f"content length: min {min_len}  max {max_len}")
    print("\ntypes:")
    for t, n in types.most_common():
        print(f"  {n:>9,}  {t}")
    if bots:
        print("\nbot messages:")
        for b, n in bots.most_common(15):
            print(f"  {n:>9,}  {b}")
    print(f"\nauthors: {len(authors):,} unique")
    for a, n in authors.most_common(15):
        print(f"  {n:>9,}  {a}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--input", required=True, help="JSON file or directory of exports")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-frac", type=float, default=0.05,
                    help="fraction of messages (by time) held out for validation")
    ap.add_argument("--min-len", type=int, default=2,
                    help="drop messages shorter than this after cleaning")
    ap.add_argument("--scrub-pii", action="store_true", help="mask emails and IPv4")
    ap.add_argument("--scrub-phone", action="store_true",
                    help="also mask phone numbers (aggressive)")
    ap.add_argument("--keep-bots", action="store_true", help="keep bot messages")
    ap.add_argument("--drop-deleted", action="store_true",
                    help="drop messages from deleted accounts")
    ap.add_argument("--keep-commands", action="store_true",
                    help="keep short !/./? command spam")
    ap.add_argument("--mark-attachments", action="store_true",
                    help="append <attachment> to messages that have files")
    ap.add_argument("--keep-links", action="store_true",
                    help="keep messages whose text is only a URL")
    ap.add_argument("--dedupe", action="store_true",
                    help="drop consecutive identical lines (copypasta spam)")
    ap.add_argument("--jsonl", action="store_true",
                    help="also write messages.jsonl with structured records")
    ap.add_argument("--inspect", action="store_true",
                    help="report on the export instead of writing files")
    args = ap.parse_args()
    args.drop_commands = not args.keep_commands

    src = Path(args.input)
    files = sorted(src.rglob("*.json")) if src.is_dir() else [src]
    if not files:
        sys.exit(f"no .json files under {src}")

    if args.inspect:
        for f in files:
            inspect(f, args)
        return

    print(f"reading {len(files)} export(s)", file=sys.stderr)
    rows: list[tuple[float, str, str, str, str | None, str, str]] = []
    dropped = Counter()

    for f in files:
        channel = read_channel_name(f)
        before = len(rows)
        for msg in iter_messages(f):
            row = message_to_row(msg, args)
            if row is None:
                dropped[msg.get("type") or "?"] += 1
                continue
            epoch, line, name, content, reply_to, ts = row
            rows.append((epoch, line, name, content, reply_to, ts, channel))
        print(f"  {channel}: {len(rows) - before:,} messages kept", file=sys.stderr)

    if not rows:
        sys.exit("no messages survived filtering")

    rows.sort(key=lambda r: r[0])
    cut = int(len(rows) * (1 - args.val_frac))
    train, val = rows[:cut], rows[cut:]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(r[1] for r in train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(r[1] for r in val) + "\n", encoding="utf-8")

    if args.jsonl:
        with (out / "messages.jsonl").open("w", encoding="utf-8") as fh:
            for epoch, line, name, content, reply_to, ts, channel in rows:
                record = {
                    "timestamp": ts or None,
                    "author": name,
                    "content": content,
                    "reply_to": reply_to,
                    "channel": channel,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def stats(name: str, rs: list) -> dict:
        chars = sum(len(r[1]) + 1 for r in rs)
        print(f"  {name:5s} {len(rs):>9,} lines  {chars/1e6:6.1f} MB  "
              f"~{chars/4/1e6:5.1f}M tokens", file=sys.stderr)
        return {"lines": len(rs), "chars": chars,
                "est_tokens": round(chars / 4)}

    print("\nwrote:", file=sys.stderr)
    report = {
        "files": [str(f) for f in files],
        "kept": len(rows),
        "train": stats("train", train),
        "val": stats("val", val),
        "top_authors": Counter(r[2] for r in rows).most_common(25),
        "dropped_by_type": dropped.most_common(20),
    }
    (out / "stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n  -> {out/'train.txt'}\n  -> {out/'val.txt'}\n  -> {out/'stats.json'}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
