"""The Library API (#44, #45): list, detail, download, edit and delete, by who may do what."""

import asyncio
from pathlib import Path

from api_helpers import as_user
from upload_harness import TEXT, Harness

from groundwork.domain.models import Access, Chunk, DocumentMeta
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.hybrid import HybridRetriever
from groundwork.retrieval.sparse import SparseCache


def upload(harness: Harness, user: str = "alice", name: str = "notes.txt", **form: str) -> str:
    content = TEXT + name.encode()
    response = harness.upload(content, name, user=user, **form)
    job = harness.job(response.json()["job_id"], user)
    assert job["status"] == "indexed", job
    doc_id: str = job["doc_id"]
    return doc_id


def titles(harness: Harness, user: str, **params: object) -> list[str]:
    response = as_user(harness.app, user).get("/api/documents", params=params)
    assert response.status_code == 200
    return [document["title"] for document in response.json()]


# --- #44: list, detail, download ---


def test_the_list_hides_others_documents_except_from_an_admin(harness: Harness) -> None:
    upload(harness, "alice", "alice.txt")
    upload(harness, "hana", "hana.txt", access_groups="hr")

    assert titles(harness, "alice") == ["alice.txt"]
    assert titles(harness, "hana") == ["hana.txt"]
    assert titles(harness, "admin") == ["alice.txt", "hana.txt"]


def test_the_list_filters_searches_sorts_and_pages(harness: Harness) -> None:
    upload(harness, name="b-runbook.md", doc_type="runbook", collection="ops")
    upload(harness, name="a-notes.txt", doc_type="notes")
    upload(harness, name="c-runbook.md", doc_type="runbook")

    assert titles(harness, "alice", doc_type="runbook") == ["b-runbook.md", "c-runbook.md"]
    assert titles(harness, "alice", collection="ops") == ["b-runbook.md"]
    assert titles(harness, "alice", q="RUNBOOK", sort="-title") == ["c-runbook.md", "b-runbook.md"]
    response = as_user(harness.app).get("/api/documents", params={"offset": 1, "limit": 1})
    assert [d["title"] for d in response.json()] == ["b-runbook.md"]
    assert response.headers["X-Total-Count"] == "3"


def test_mine_lists_only_the_users_uploads(harness: Harness) -> None:
    upload(harness, "alice", "alice.txt", access_groups="everyone")
    upload(harness, "hana", "hana.txt", access_groups="everyone")

    assert titles(harness, "alice", mine=True) == ["alice.txt"]
    assert titles(harness, "alice") == ["alice.txt", "hana.txt"]


def test_the_list_filters_by_access_group(harness: Harness) -> None:
    upload(harness, "hana", "shared.txt", access_groups="everyone")
    upload(harness, "hana", "hr.txt", access_groups="hr")
    upload(harness, "hana", "private.txt")

    assert titles(harness, "hana", access_group="hr") == ["hr.txt"]
    assert titles(harness, "hana", access_group=["hr", "everyone"]) == ["hr.txt", "shared.txt"]
    # A filter never reaches past the ACL.
    assert titles(harness, "alice", access_group="hr") == []


def test_the_list_filters_by_owner(harness: Harness) -> None:
    upload(harness, "alice", "alice.txt", access_groups="everyone")
    upload(harness, "hana", "hana.txt", access_groups="everyone")

    assert titles(harness, "alice", owner="hana") == ["hana.txt"]
    assert titles(harness, "alice", owner="alice", mine=True) == ["alice.txt"]
    assert titles(harness, "alice", owner="hana", mine=True) == []


def test_the_list_filters_by_date_and_undated_documents_never_match(harness: Harness) -> None:
    upload(harness, name="old.txt", doc_date="2024-03-01")
    upload(harness, name="new.txt", doc_date="2025-03-01")
    upload(harness, name="undated.txt")

    assert titles(harness, "alice", date_from="2025-01-01") == ["new.txt"]
    assert titles(harness, "alice", date_to="2025-01-01") == ["old.txt"]
    assert titles(harness, "alice", date_from="2024-01-01", date_to="2025-12-31") == [
        "new.txt",
        "old.txt",
    ]
    assert titles(harness, "alice", sort="-doc_date") == ["new.txt", "old.txt", "undated.txt"]


def test_the_list_gives_and_filters_by_format(harness: Harness) -> None:
    upload(harness, name="notes.md")
    upload(harness, name="page.htm")
    upload(harness, name="plain.TXT")

    listed = as_user(harness.app).get("/api/documents").json()

    assert {d["title"]: d["format"] for d in listed} == {
        "notes.md": "md",
        "page.htm": "html",
        "plain.TXT": "txt",
    }
    assert titles(harness, "alice", format="html") == ["page.htm"]
    assert titles(harness, "alice", format=["md", "txt"]) == ["notes.md", "plain.TXT"]


def test_the_facets_name_only_what_the_user_may_read(harness: Harness) -> None:
    upload(harness, "alice", "alice.md", collection="ops", doc_type="runbook")
    upload(harness, "hana", "pay.htm", collection="hr-files", doc_type="policy", access_groups="hr")
    upload(
        harness,
        "admin",
        "budget.txt",
        collection="money",
        doc_type="budget",
        access_groups="finance",
    )

    alice = as_user(harness.app, "alice").get("/api/library/facets")
    admin = as_user(harness.app, "admin").get("/api/library/facets").json()

    assert alice.status_code == 200
    assert alice.json() == {
        "collections": ["ops"],
        "doc_types": ["runbook"],
        "formats": ["md"],
        "access_groups": ["private:alice"],
        "owners": ["alice"],
    }
    assert admin == {
        "collections": ["hr-files", "money", "ops"],
        "doc_types": ["budget", "policy", "runbook"],
        "formats": ["html", "md", "txt"],
        "access_groups": ["finance", "hr", "private:alice"],
        "owners": ["admin", "alice", "hana"],
    }


def test_collections_are_listed_to_every_user_and_the_corpora_protected(
    harness: Harness,
) -> None:
    corpus_document(harness)
    upload(harness, "hana", "hr.txt", collection="hr-files", access_groups="hr")

    response = as_user(harness.app, "alice").get("/api/collections")

    assert response.status_code == 200
    assert response.json() == [
        {"id": "hr-files", "name": "hr-files", "description": None, "protected": False},
        {"id": "northwind", "name": "northwind", "description": None, "protected": True},
    ]
    assert as_user(harness.app, "nobody").get("/api/collections").status_code == 401


def test_the_detail_shows_indexes_jobs_and_rights(harness: Harness) -> None:
    doc_id = upload(harness)

    body = as_user(harness.app).get(f"/api/documents/{doc_id}").json()

    assert body["indexes"] == [harness.store.index.name]
    assert [job["status"] for job in body["jobs"]] == ["indexed"]
    assert body["jobs"][0]["filename"] == "notes.txt"
    assert (body["can_edit"], body["can_delete"], body["downloadable"]) == (True, True, True)


def test_a_reader_who_is_not_the_owner_cannot_change_it(harness: Harness) -> None:
    doc_id = upload(harness, "hana", access_groups="everyone")

    body = as_user(harness.app, "alice").get(f"/api/documents/{doc_id}").json()

    assert (body["can_edit"], body["can_delete"]) == (False, False)
    # The job is hana's: alice sees that there was one, not its file.
    assert body["jobs"][0]["filename"] is None


def test_another_users_private_document_is_not_found(harness: Harness) -> None:
    doc_id = upload(harness, "hana")

    for path in (f"/api/documents/{doc_id}", f"/api/documents/{doc_id}/file"):
        assert as_user(harness.app, "alice").get(path).status_code == 404
        assert as_user(harness.app, "admin").get(path).status_code == 200


def test_the_original_file_downloads(harness: Harness) -> None:
    doc_id = upload(harness, name="report.txt")

    response = as_user(harness.app).get(f"/api/documents/{doc_id}/file")

    assert response.status_code == 200
    assert response.content == TEXT + b"report.txt"
    assert 'filename="report.txt"' in response.headers["content-disposition"]


# --- #45: edit ---


def test_an_edit_changes_the_tags(harness: Harness) -> None:
    doc_id = upload(harness)

    response = as_user(harness.app).patch(
        f"/api/documents/{doc_id}", json={"title": "Field notes", "doc_date": "2025-03-01"}
    )

    assert response.status_code == 200
    assert (response.json()["title"], response.json()["doc_date"]) == (
        "Field notes",
        "2025-03-01",
    )
    assert response.json()["doc_type"] == "notes"


def test_a_new_group_takes_effect_on_the_next_search(harness: Harness) -> None:
    """Every API worker rebuilds BM25 once the generation moves, so sharing reaches all modes."""
    doc_id = upload(harness, "hana")
    hr_reader = Access.of({"hr"})
    assert harness.search("blacksmiths", 3, mode="sparse", access=hr_reader) == []
    generation = harness.generation()

    response = as_user(harness.app, "hana").patch(
        f"/api/documents/{doc_id}", json={"access_groups": ["hr"]}
    )

    assert response.json()["access_groups"] == ["hr"]
    assert harness.generation() == generation + 1
    for mode in ("dense", "sparse", "hybrid"):
        assert harness.search("blacksmiths", 3, mode=mode, access=hr_reader), mode
    assert titles(harness, "admin") == ["notes.txt"]


def test_groups_are_limited_to_the_editors_own(harness: Harness) -> None:
    doc_id = upload(harness)

    response = as_user(harness.app).patch(
        f"/api/documents/{doc_id}", json={"access_groups": ["finance"]}
    )

    assert response.status_code == 403


def test_only_the_owner_or_an_admin_may_edit(harness: Harness) -> None:
    doc_id = upload(harness, "hana", access_groups="everyone")

    by_alice = as_user(harness.app, "alice").patch(f"/api/documents/{doc_id}", json={"title": "x"})
    by_admin = as_user(harness.app, "admin").patch(f"/api/documents/{doc_id}", json={"title": "y"})

    assert by_alice.status_code == 404
    assert (by_admin.status_code, by_admin.json()["title"]) == (200, "y")


def test_an_edit_that_duplicates_a_document_is_refused(harness: Harness) -> None:
    upload(harness, "hana", access_groups="hr")
    private = upload(harness, "hana")

    response = as_user(harness.app, "hana").patch(
        f"/api/documents/{private}", json={"access_groups": ["hr"]}
    )

    assert response.status_code == 409


# --- #45: delete ---


def test_a_delete_by_a_non_owner_is_not_found(harness: Harness) -> None:
    doc_id = upload(harness, "hana", access_groups="everyone")

    response = as_user(harness.app, "alice").delete(f"/api/documents/{doc_id}")

    assert response.status_code == 404
    assert titles(harness, "alice") == ["notes.txt"]


def test_after_a_delete_nothing_returns_the_document(harness: Harness) -> None:
    doc_id = upload(harness)
    assert harness.search("blacksmiths", 3, mode="sparse")
    stored = list(harness.uploads_dir.iterdir())

    response = as_user(harness.app).delete(f"/api/documents/{doc_id}")

    assert response.status_code == 204
    for mode in ("dense", "sparse", "hybrid", "reranked"):
        assert harness.search("blacksmiths", 3, mode=mode) == [], mode
    assert titles(harness, "alice") == []
    assert as_user(harness.app).get(f"/api/documents/{doc_id}").status_code == 404
    assert all(not path.exists() for path in stored)


def test_a_file_another_document_still_names_is_kept(harness: Harness) -> None:
    private = upload(harness, "hana")
    upload(harness, "hana", access_groups="hr")

    as_user(harness.app, "hana").delete(f"/api/documents/{private}")

    assert len(list(harness.uploads_dir.iterdir())) == 1


def corpus_document(harness: Harness) -> str:
    """A document a corpus sync stored, readable by everyone."""
    meta = DocumentMeta(
        title="Handbook",
        collection_id="northwind",
        doc_type="policy",
        doc_date=None,
        filename="handbook.md",
        access_groups=("everyone",),
    )
    chunks = [Chunk("x", "x", "The handbook", (), None, 0, 1)]
    vectors = FakeEmbedder().embed_documents(["The handbook"])
    document = asyncio.run(
        harness.store.add_corpus_document(meta, "h", chunks, vectors, manifest_key="handbook")
    )
    assert document is not None
    asyncio.run(harness.store.publish())
    return document.doc_id


def test_nobody_edits_or_deletes_a_corpus_document_not_even_an_admin(harness: Harness) -> None:
    doc_id = corpus_document(harness)
    mine = upload(harness, "alice", collection="northwind")
    admin, alice = as_user(harness.app, "admin"), as_user(harness.app, "alice")

    detail = admin.get(f"/api/documents/{doc_id}").json()
    edit = admin.patch(f"/api/documents/{doc_id}", json={"title": "Renamed"})
    delete = admin.delete(f"/api/documents/{doc_id}")
    bulk = admin.post("/api/documents/delete", json={"doc_ids": [mine, doc_id]})

    assert (detail["can_edit"], detail["can_delete"]) == (False, False)
    assert (edit.status_code, delete.status_code, bulk.status_code) == (403, 403, 403)
    assert titles(harness, "admin") == ["Handbook", "notes.txt"]
    # Anyone else may not change it at all, so it is "not found" to them, as for any document
    # that is not theirs. An upload in the same collection is its owner's to delete.
    assert alice.patch(f"/api/documents/{doc_id}", json={"title": "x"}).status_code == 404
    assert alice.delete(f"/api/documents/{mine}").status_code == 204


def test_bulk_delete_reports_what_it_could_not_delete(harness: Harness) -> None:
    mine = upload(harness, "alice", "alice.txt", access_groups="everyone")
    hanas = upload(harness, "hana", "hana.txt", access_groups="everyone")

    response = as_user(harness.app, "alice").post(
        "/api/documents/delete", json={"doc_ids": [mine, hanas, "999"]}
    )

    assert response.json() == {"deleted": [mine], "not_found": [hanas, "999"]}
    assert titles(harness, "alice") == ["hana.txt"]


def test_deleting_cancels_the_files_unfinished_ingestion(harness: Harness) -> None:
    """The same file is queued again (a retry, say) when the document is deleted: the job is
    cancelled, so the document does not come back."""
    doc_id = upload(harness)
    [done] = asyncio.run(harness.jobs.list())
    again = asyncio.run(harness.jobs.enqueue(done.kind, done.payload, owner_id="alice"))

    as_user(harness.app).delete(f"/api/documents/{doc_id}")
    harness.work()

    job = asyncio.run(harness.jobs.get(again.job_id))
    assert job is not None and job.status == "cancelled"
    assert harness.count_chunks() == 0
    assert titles(harness, "alice") == []


def test_a_group_change_reaches_every_api_worker(harness: Harness, tmp_path: Path) -> None:
    """Two API workers, each with its own BM25 cache, both warm before the change (#43)."""
    doc_id = upload(harness, "hana")
    other_worker = HybridRetriever(
        FakeEmbedder(),
        harness.store,
        SparseCache(harness.store, tmp_path / "other-worker-bm25", check_seconds=0),
        candidates=20,
        rrf_k=60,
    )
    hr = Access.of({"hr"})

    def found(retriever: HybridRetriever) -> bool:
        return bool(asyncio.run(retriever.search("blacksmiths", 3, mode="sparse", access=hr)))

    assert not found(harness.retriever) and not found(other_worker)

    as_user(harness.app, "hana").patch(f"/api/documents/{doc_id}", json={"access_groups": ["hr"]})

    assert found(harness.retriever) and found(other_worker)


# --- M3b: an edit keeps the groups the editor isn't in ---


def test_an_edit_may_keep_groups_the_editor_is_not_in(harness: Harness) -> None:
    """The drawer offers only the editor's own groups and sends the others back unchanged."""
    doc_id = upload(harness, "hana")

    kept = as_user(harness.app, "admin").patch(
        f"/api/documents/{doc_id}", json={"access_groups": ["private:hana", "everyone"]}
    )
    added = as_user(harness.app, "admin").patch(
        f"/api/documents/{doc_id}", json={"access_groups": ["private:alice"]}
    )

    assert (kept.status_code, kept.json()["access_groups"]) == (200, ["everyone", "private:hana"])
    assert added.status_code == 403
