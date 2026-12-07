"""Tests for MessageProvider implementations (JSONL, SQLite, CSV Offset, Custom)."""

import sqlite3
from pathlib import Path

from threadex.config import ProviderConfig
from threadex.providers import load_provider


def test_jsonl_provider_and_non_unique_message_ids(tmp_path):
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_messages.jsonl"
    prov = load_provider(ProviderConfig(type="jsonl", path=str(sample)))
    ok, _ = prov.health_check()
    assert ok

    msgs = list(prov.iter_messages())
    assert len(msgs) == 8
    # message_id=1 appears in multiple groups while mid is unique
    msg_ids = [m.message_id for m in msgs]
    assert msg_ids.count(1) > 1
    assert len({m.mid for m in msgs}) == 8

    # O(1) offset hint hydration + mid-only batch lookup
    third = msgs[2]
    fetched_hint = prov.get_messages_with_hints([third.mid], [(third.storage_offset, third.storage_length)])[0]
    assert fetched_hint is not None
    assert fetched_hint.content == third.content
    assert fetched_hint.group_id == third.group_id

    fetched_by_id = prov.get_messages([third.mid, msgs[0].mid])
    assert [m.content for m in fetched_by_id] == [third.content, msgs[0].content]
    prov.close()


def test_sqlite_provider_batch_and_single_lookup(tmp_path):
    db_path = tmp_path / "messages.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE messages (mid INTEGER PRIMARY KEY, group_id INTEGER, group_name TEXT, message_id INTEGER, timestamp INTEGER, content TEXT, source_url TEXT)"
    )
    conn.execute(
        "INSERT INTO messages VALUES (10, 1, 'Alpha', 1, 1736000000, 'First SQL message', 'https://example.com/10')"
    )
    conn.execute(
        "INSERT INTO messages VALUES (20, 2, 'Beta', 1, 1736001000, 'Second SQL message', 'https://example.com/20')"
    )
    conn.commit()
    conn.close()

    prov = load_provider(ProviderConfig(type="sqlite", path=str(db_path)))
    ok, _ = prov.health_check()
    assert ok
    assert prov.count() == 2

    all_msgs = list(prov.iter_messages())
    assert len(all_msgs) == 2

    page1 = prov.fetch_batch(after_mid=0, limit=1)
    page2 = prov.fetch_batch(after_mid=page1[-1].mid, limit=1)
    assert [m.mid for m in page1] == [10]
    assert [m.mid for m in page2] == [20]

    batch = prov.get_messages([20, 10])
    assert [m.content for m in batch] == ["Second SQL message", "First SQL message"]
    prov.close()


def test_csv_offset_provider(tmp_path):
    csv_file = tmp_path / "msgs.csv"
    csv_file.write_text(
        'gid,x,gname,y,url,a,b,date,c,content\n'
        '55,0,"Ops Group",0,"https://example.com/55/1",0,0,"2025-01-05","0","Deploy complete on cluster"\n',
        encoding="utf-8",
    )
    prov = load_provider(ProviderConfig(type="csv_offset", path=str(csv_file)))
    msgs = list(prov.iter_messages())
    assert len(msgs) == 1
    assert msgs[0].group_id == 55
    assert msgs[0].group_name == "Ops Group"
    assert msgs[0].content == "Deploy complete on cluster"

    fetched = prov.get_messages_with_hints([msgs[0].mid], [(msgs[0].storage_offset, msgs[0].storage_length)])[0]
    assert fetched is not None
    assert fetched.source_url == "https://example.com/55/1"
    prov.close()


def test_custom_provider_loader():
    prov = load_provider(
        ProviderConfig(type="custom", custom_class="examples.custom_provider_example:InMemoryDemoProvider")
    )
    msgs = list(prov.iter_messages())
    assert len(msgs) == 1
    assert "custom Threadex" in msgs[0].content
    prov.close()
