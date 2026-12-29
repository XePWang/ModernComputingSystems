"""Run SQLite's published walcksum transaction stream and independently read the WAL."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import tempfile


BASE = [(1, "one"), (2, "two"), (3, "three"), (5, "five")]
UPDATES = [(8, "eight"), (13, "thirteen"), (21, "twentyone")]
MASK = (1 << 32) - 1


def checksum(data, order, pair=(0, 0)):
    a, b = pair
    for x, y in struct.iter_unpack(order + "II", data):
        a = (a + x + b) & MASK
        b = (b + y + a) & MASK
    return a, b


def parse(wal):
    magic, version, page_size, _gen, salt1, salt2, c0, c1 = struct.unpack(">8I", wal[:32])
    assert magic in (0x377f0682, 0x377f0683) and version == 3007000
    order = ">" if magic & 1 else "<"
    pair = checksum(wal[:24], order)
    assert pair == (c0, c1)
    width = 24 + page_size
    frames = []
    for start in range(32, len(wal)-width+1, width):
        pgno, final_size, s1, s2, c0, c1 = struct.unpack_from(">6I", wal, start)
        checked = checksum(wal[start:start+8], order, pair)
        pair = checksum(wal[start+24:start+width], order, checked)
        assert pgno and (s1, s2) == (salt1, salt2) and pair == (c0, c1)
        frames.append({"number": len(frames)+1, "page": pgno, "db_pages_if_commit": final_size,
                       "offset": start, "end": start+width, "checksum": [c0, c1]})
    return page_size, frames


def connect(path):
    return sqlite3.connect(path, isolation_level=None, timeout=0)


def rows(db):
    return db.execute("SELECT a,b FROM t1 NOT INDEXED ORDER BY a").fetchall()


def isolated_read(base, wal, directory):
    path = directory / "object.db"
    path.write_bytes(base)
    if wal:
        (directory / "object.db-wal").write_bytes(wal)
    with closing(connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        events = rows(db)
        # The no-index scan and unique-index lookup must both see every recovered key.
        for expected in BASE + UPDATES:
            a = expected[0]
            hit = db.execute("SELECT b FROM t1 INDEXED BY sqlite_autoindex_t1_1 WHERE a=?", (a,)).fetchall()
            assert hit == ([(expected[1],)] if expected in events else [])
        return [a for a, _ in events]


def visible_from_files(base, wal):
    with tempfile.TemporaryDirectory() as temp:
        return isolated_read(base, wal, Path(temp))


def capture(work):
    path = work / "source.db"
    active_wal = work / "source.db-wal"
    with closing(connect(path)) as writer, closing(connect(path)) as reader:
        version, source = writer.execute("SELECT sqlite_version(),sqlite_source_id()").fetchone()
        writer.executescript("PRAGMA page_size=1024; PRAGMA auto_vacuum=0; PRAGMA synchronous=NORMAL;"
                             "CREATE TABLE t1(a PRIMARY KEY, b);")
        writer.executemany("INSERT INTO t1 VALUES(?,?)", BASE)
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        objects = writer.execute("SELECT name,rootpage FROM sqlite_schema ORDER BY rootpage").fetchall()
        base = path.read_bytes()
        writer.execute("INSERT INTO t1 VALUES(?,?)", UPDATES[0])
        reader.execute("BEGIN")
        reader_first = rows(reader)
        lengths = [active_wal.stat().st_size]
        for update in UPDATES[1:]:
            writer.execute("INSERT INTO t1 VALUES(?,?)", update)
            lengths.append(active_wal.stat().st_size)
        wal = active_wal.read_bytes()
        assert path.read_bytes() == base
        first = writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        partial = path.read_bytes()
        steady_reader = rows(reader)
        current = rows(writer)
        assert current == BASE + UPDATES and reader_first == steady_reader == BASE + UPDATES[:1]
        reader.execute("COMMIT")
        second = writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        completed = path.read_bytes()
        assert first == (0, 6, 2) and second == (0, 6, 6)
        assert active_wal.read_bytes() == wal
        truncated = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert truncated == (0, 0, 0) and active_wal.stat().st_size == 0
        def changed(blob):
            return [i+1 for i in range(len(base)//1024)
                    if base[1024*i:1024*(i+1)] != blob[1024*i:1024*(i+1)]]
        return base, wal, {
            "sqlite_version": version, "sqlite_source_id": source,
            "page_size": 1024, "sync_mode": "NORMAL",
            "root_pages": dict(objects), "wal_length_after_each_commit": lengths,
            "reader_keys_after_first_commit": [x[0] for x in reader_first],
            "reader_keys_after_three_commits": [x[0] for x in steady_reader],
            "writer_keys_after_three_commits": [x[0] for x in current],
            "passive_with_reader": first, "passive_after_reader_ends": second,
            "truncate_after_full_passive": truncated,
            "main_file_after_partial_changed_pages": changed(partial),
            "main_file_after_full_changed_pages": changed(completed),
            "standalone_main_keys_after_partial": visible_from_files(partial, b""),
            "standalone_main_keys_after_full": visible_from_files(completed, b""),
        }


def replay(base, wal):
    size, frames = parse(wal)
    assert size == 1024 and len(base) == 3072 and len(wal) == 6320
    assert [f["page"] for f in frames] == [2, 3]*3
    assert [f["db_pages_if_commit"] for f in frames] == [0, 3]*3
    cuts = {0, 32, len(wal)-1, *(f["end"] for f in frames)}
    observations = []
    for n in sorted(cuts):
        prefix = wal[:n]
        parsed = parse(prefix)[1] if len(prefix)>=32 else []
        commit = max((f["number"] for f in parsed if f["db_pages_if_commit"]), default=0)
        observed = visible_from_files(base, prefix)
        assert observed == [a for a, _ in BASE + UPDATES[:commit//2]]
        observations.append({"wal_bytes": n, "whole_valid_frames": len(parsed),
                             "last_commit_frame": commit, "keys_after_open": observed})
    return {"main_bytes": len(base), "wal_bytes": len(wal),
            "main_sha256": hashlib.sha256(base).hexdigest(), "wal_sha256": hashlib.sha256(wal).hexdigest(),
            "frame_width": size+24, "frames": frames, "prefix_recovery": observations}


if __name__ == "__main__":
    # Generate the same transaction sequence in a private temporary directory.
    with tempfile.TemporaryDirectory() as temp:
        base, wal, observation = capture(Path(temp))
    result = replay(base, wal)
    print(json.dumps({"checkpoint": observation, "recovery": result["prefix_recovery"]}, indent=2))
