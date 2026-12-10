"""The lab's retrievers keep BM25 for the few indexes compared last, not for every one."""

from pathlib import Path
from typing import Any, cast

import pytest

from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.lab import SPARSE_CACHED, LabRetrievers
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import IndexInfo, window_spec


def index(index_id: int) -> IndexInfo:
    spec = window_spec(400, 60, "fake", FakeEmbedder().dimension)
    return IndexInfo(id=index_id, spec=spec, status="ready", generation=1, is_active=False)


@pytest.fixture
def lab(tmp_path: Path) -> LabRetrievers:
    settings = Settings(data_dir=tmp_path)
    # The pool is only used when a retriever searches.
    return LabRetrievers(settings, cast(Pool, cast(Any, object())), FakeEmbedder(), None)


def test_bm25_is_kept_for_the_indexes_compared_last(lab: LabRetrievers) -> None:
    assert SPARSE_CACHED == 4
    for index_id in range(1, 7):
        lab.retriever(index(index_id))
    lab.retriever(index(3))

    # 1 and 2 were compared longest ago; 3 was compared again last.
    assert lab.sparse_cached == (4, 5, 6, 3)


def test_a_forgotten_index_loses_its_bm25(lab: LabRetrievers) -> None:
    lab.retriever(index(1))
    lab.retriever(index(2))

    lab.forget(1)

    assert lab.sparse_cached == (2,)
