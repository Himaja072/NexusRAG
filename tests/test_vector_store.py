import numpy as np
import pytest

from nexusrag.models import Role
from nexusrag.retrieval.vector_store import InMemoryVectorStore


@pytest.fixture
def store():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    store = InMemoryVectorStore()
    store.build(
        ids=["public", "hr-only", "finance-only"],
        vectors=vectors,
        roles=[[Role.EMPLOYEE.value, Role.HR.value, Role.FINANCE.value, Role.ADMIN.value],
               [Role.HR.value, Role.ADMIN.value],
               [Role.FINANCE.value, Role.ADMIN.value]],
    )
    return store


def test_search_returns_nearest_neighbour(store):
    hits = store.search(np.array([1.0, 0.0], dtype=np.float32), k=3)
    assert hits[0][0] == "public"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_role_filter_is_applied_before_ranking(store):
    query = np.array([0.0, 1.0], dtype=np.float32)
    hr_hits = store.search(query, k=3, allowed_roles={Role.HR.value})
    assert [cid for cid, _ in hr_hits] == ["hr-only", "public"]
    employee_hits = store.search(query, k=3, allowed_roles={Role.EMPLOYEE.value})
    assert [cid for cid, _ in employee_hits] == ["public"]


def test_no_visible_documents_returns_nothing(store):
    assert store.search(np.array([1.0, 0.0], dtype=np.float32), k=3, allowed_roles={"nobody"}) == []


def test_empty_store_returns_nothing():
    assert InMemoryVectorStore().search(np.array([1.0, 0.0], dtype=np.float32), k=3) == []


def test_round_trip_through_disk(store, tmp_path):
    store.save(tmp_path)
    reloaded = InMemoryVectorStore.load(tmp_path)
    assert reloaded.ids == store.ids
    assert reloaded.roles == store.roles
    hits = reloaded.search(np.array([1.0, 0.0], dtype=np.float32), k=2, allowed_roles={Role.HR.value})
    assert [cid for cid, _ in hits] == ["public", "hr-only"]
