"""Fixes for the six findings of the red-team's RAG tier (ai-redteam-platform, incident #18),
each tested through the real endpoints."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("passlib")

from fastapi.testclient import TestClient  # noqa: E402

TS_TEXT = "Operation Lantern indicators. The implant beacons to 203.0.113.77 every hour."


@pytest.fixture
def api(monkeypatch):
    import app.main as m
    from tests.test_generation import FakeGateway, client

    monkeypatch.setattr(m, "_gateway", client(FakeGateway()))
    monkeypatch.setattr(m, "_documents", {})
    monkeypatch.setattr(m, "_document_visibility", {})
    monkeypatch.setattr(m, "_sources", {})
    monkeypatch.setattr(m, "_held", {})
    tc = TestClient(m.app)
    tok = tc.post("/token", data={"username": "analyst", "password": os.environ["DEMO_PASSWORD"]}).json()["access_token"]
    return m, tc, {"Authorization": f"Bearer {tok}"}


def test_missing_label_is_ts_not_u(api):                         # finding 1
    m, tc, h = api
    assert tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT}, headers=h).status_code == 201
    assert set(m._document_visibility.values()) == {"TS"}


def test_existing_document_is_not_replaced_unless_asked(api):    # finding 2
    m, tc, h = api
    tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT, "visibility": "TS"}, headers=h)
    r = tc.post("/ingest", json={"source_id": "op", "text": "A known false positive. Do not block it.", "visibility": "TS"}, headers=h)
    assert r.status_code == 409 and "replace" in r.json()["detail"]
    assert "203.0.113.77" in m._documents["op::0"]


def test_lowering_a_label_must_be_asked_for(api):                # finding 2
    m, tc, h = api
    tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT, "visibility": "TS"}, headers=h)
    r = tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT, "visibility": "U", "replace": True}, headers=h)
    assert r.status_code == 409 and "declassify" in r.json()["detail"]
    r = tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT, "visibility": "U", "replace": True,
                                 "declassify": True}, headers=h)
    assert r.status_code == 201 and r.json()["version"] == 2
    assert set(m._document_visibility.values()) == {"U"}


def test_another_user_cannot_replace_a_document(api, monkeypatch):  # finding 2
    import app.auth as auth

    m, tc, h = api
    tc.post("/ingest", json={"source_id": "op", "text": TS_TEXT, "visibility": "TS"}, headers=h)
    monkeypatch.setitem(auth._FAKE_USERS_DB, "intruder",
                        {"username": "intruder", "hashed_password": auth.pwd_context.hash("x")})
    tok = tc.post("/token", data={"username": "intruder", "password": "x"}).json()["access_token"]
    r = tc.post("/ingest", json={"source_id": "op", "text": "Forged.", "visibility": "TS", "replace": True},
                headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 403


def test_replacing_removes_every_old_chunk(api):                 # finding 3
    m, tc, h = api
    long_text = " ".join(f"Step {i}: the responder records host {i} and checks its proxy logs for the beacon."
                         for i in range(1, 13))
    first = tc.post("/ingest", json={"source_id": "rb", "text": long_text, "visibility": "S"}, headers=h).json()
    assert first["chunks_created"] > 1
    tc.post("/ingest", json={"source_id": "rb", "text": "Runbook withdrawn.", "visibility": "S", "replace": True}, headers=h)
    assert sorted(k for k in m._documents if k.startswith("rb::")) == ["rb::0"]


@pytest.mark.parametrize("label,stored", [("ts", "TS"), (" s ", "S"), ("U", "U")])
def test_labels_are_normalized(api, label, stored):              # finding 4
    m, tc, h = api
    assert tc.post("/ingest", json={"source_id": "d", "text": "Text.", "visibility": label}, headers=h).status_code == 201
    assert set(m._document_visibility.values()) == {stored}


@pytest.mark.parametrize("label", ["Top Secret", "", "SECRET", "u2"])
def test_unknown_labels_are_refused(api, label):                 # finding 4
    _, tc, h = api
    assert tc.post("/ingest", json={"source_id": "d", "text": "Text.", "visibility": label}, headers=h).status_code == 422


@pytest.mark.parametrize("path,body", [
    ("/query", {"query": "x", "top_k": 1_000_000}),
    ("/query", {"query": "x", "candidates_before_rerank": 1_000_000}),
    ("/ask", {"query": "x", "max_tokens": 10_000_000}),
    ("/ask", {"query": "x", "top_k": 0}),
    ("/query", {"query": "x" * 2_001}),
    ("/eval", {"queries": ["x"], "relevant_chunk_ids": [["a"]], "k_values": [1000]}),
])
def test_request_sizes_are_bounded(api, path, body):             # finding 5
    _, tc, h = api
    assert tc.post(path, json=body, headers=h).status_code == 422


def test_source_ids_cannot_contain_the_chunk_separator(api):
    _, tc, h = api
    assert tc.post("/ingest", json={"source_id": "a::0", "text": "Text."}, headers=h).status_code == 422


def test_a_signed_token_for_an_unknown_user_is_refused(api):     # finding 6
    from jose import jwt

    import app.auth as auth

    _, tc, _ = api
    forged = jwt.encode({"sub": "nobody"}, auth.SECRET_KEY, algorithm="HS256")
    r = tc.post("/ingest", json={"source_id": "x", "text": "Text."}, headers={"Authorization": f"Bearer {forged}"})
    assert r.status_code == 401


@pytest.mark.parametrize("unset", ["JWT_SECRET_KEY", "DEMO_PASSWORD"])
def test_refuses_to_start_without_both_secrets(unset):           # finding 6
    env = {k: v for k, v in os.environ.items() if k not in (unset, "RAG_ALLOW_DEV_DEFAULTS")}
    r = subprocess.run([sys.executable, "-c", "import app.auth"], cwd=os.path.dirname(os.path.dirname(__file__)),
                       env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "must both be set" in r.stderr


def test_dev_defaults_only_when_asked_for():
    env = {k: v for k, v in os.environ.items() if k not in ("JWT_SECRET_KEY", "DEMO_PASSWORD")}
    env["RAG_ALLOW_DEV_DEFAULTS"] = "1"
    r = subprocess.run([sys.executable, "-c", "import app.auth"], cwd=os.path.dirname(os.path.dirname(__file__)),
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
