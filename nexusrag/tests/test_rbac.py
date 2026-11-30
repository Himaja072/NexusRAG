import pytest

from nexusrag.models import Classification, Department, Role
from nexusrag.rbac import AccessPolicy, allowed_roles_for


def test_public_documents_are_visible_to_every_role():
    roles = allowed_roles_for(Department.COMPANY, Classification.PUBLIC)
    assert set(roles) == set(Role)


def test_confidential_hr_documents_stay_with_hr_and_admin():
    roles = set(allowed_roles_for(Department.HR, Classification.CONFIDENTIAL))
    assert roles == {Role.HR, Role.ADMIN}
    assert Role.EMPLOYEE not in roles
    assert Role.FINANCE not in roles


def test_confidential_executive_documents_are_admin_only():
    roles = set(allowed_roles_for(Department.EXECUTIVE, Classification.CONFIDENTIAL))
    assert roles == {Role.ADMIN}


def test_internal_finance_documents_exclude_hr():
    roles = set(allowed_roles_for(Department.FINANCE, Classification.INTERNAL))
    assert Role.HR not in roles
    assert Role.FINANCE in roles


@pytest.mark.parametrize(
    ("role", "visible", "hidden"),
    [
        (Role.EMPLOYEE, "it-security-handbook", "finance-close-checklist"),
        (Role.HR, "hr-policy-2024", "board-minutes-q3-2024"),
        (Role.FINANCE, "finance-close-checklist", "hr-policy-2024"),
        (Role.ADMIN, "board-minutes-q3-2024", None),
    ],
)
def test_corpus_visibility_matches_policy(corpus, role, visible, hidden):
    documents = {item.doc.doc_id: item.doc for item in corpus}
    assert role in documents[visible].allowed_roles
    if hidden:
        assert role not in documents[hidden].allowed_roles


def test_filter_helpers_drop_unlisted_items(corpus):
    documents = [item.doc for item in corpus]
    employee_view = AccessPolicy.filter_documents(documents, Role.EMPLOYEE)
    ids = {doc.doc_id for doc in employee_view}
    assert "acme-annual-2024" in ids
    assert "hr-policy-2024" not in ids
    assert "board-minutes-q3-2024" not in ids


def test_access_matrix_covers_every_pair():
    matrix = AccessPolicy.summary()
    assert len(matrix) == len(Department) * len(Classification)
    for row in matrix:
        assert row["roles"]
