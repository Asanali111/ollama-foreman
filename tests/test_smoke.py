"""Model-free smoke tests — handler registry, classify parsing, DB lifecycle.
None of these touch Ollama, so they run anywhere (CI included)."""
import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _temp_db(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setenv("FOREMAN_DB", path)
    # config reads env at import; reload so the temp path takes effect
    import importlib
    from foreman import config, db
    importlib.reload(config)
    importlib.reload(db)
    db.init_db()
    yield
    for ext in ("", "-wal", "-shm"):
        try:
            os.remove(path + ext)
        except OSError:
            pass


def test_handler_registry():
    from foreman import handlers
    assert set(handlers.names()) == {"prompt", "classify", "summarize"}


def test_prompt_messages_requires_text():
    from foreman import handlers
    h = handlers.get("prompt")
    with pytest.raises(ValueError):
        h.build_messages({"text": ""}, {})
    msgs = h.build_messages({"text": "hi"}, {"system": "be terse"})
    assert msgs[0]["role"] == "system" and msgs[-1]["content"] == "hi"


def test_classify_requires_labels():
    from foreman import handlers
    h = handlers.get("classify")
    with pytest.raises(ValueError):
        h.build_messages({"text": "x"}, {"labels": ["only-one"]})


@pytest.mark.parametrize("raw,expected", [
    ("keep", "keep"),
    ("Keep.", "keep"),
    ("I would say: drop", "drop"),
    ("The answer is KEEP because it's a decision", "keep"),
])
def test_classify_parse_snaps_to_label(raw, expected):
    from foreman import handlers
    h = handlers.get("classify")
    assert h.parse(raw, {"labels": ["keep", "drop"]}) == expected


def test_db_job_lifecycle():
    from foreman import db
    jid = db.enqueue(job_type="prompt", text_input={"text": "hello"}, params={})
    assert db.queue_depth() == 1
    claimed = db.claim_next()
    assert claimed["id"] == jid and claimed["status"] == "running"
    assert db.queue_depth() == 0
    db.finish_ok(
        jid, answer="hi there", thinking="", model="gemma2:2b",
        stats={"eval_count": 10, "eval_duration": 1_000_000_000},
        think_chunks=0, answer_chunks=9,
    )
    done = db.get_job(jid)
    assert done["status"] == "done"
    assert done["answer"] == "hi there"
    assert done["tokens_per_sec"] == pytest.approx(10.0)  # 10 tokens / 1.0s


def test_db_requeues_running_on_init():
    from foreman import db
    jid = db.enqueue(job_type="prompt", text_input={"text": "x"})
    db.claim_next()  # -> running
    db.init_db()     # simulates a restart
    assert db.get_job(jid)["status"] == "queued"
