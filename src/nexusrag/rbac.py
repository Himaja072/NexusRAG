"""Role based access control.

Visibility is decided once, at ingestion time, and stored on every chunk. The
retrieval layer then *pre-filters* candidates by role, so restricted text never
enters the scoring, reranking, prompting or evaluation path.
"""

from __future__ import annotations

from nexusrag.models import Classification, Department, Role

# Confidential documents are scoped to the owning department. ``admin`` can read
# everything, which is what makes the leak tests meaningful for the other roles.
_CONFIDENTIAL_OWNERS: dict[Department, set[Role]] = {
    Department.HR: {Role.HR},
    Department.FINANCE: {Role.FINANCE},
    Department.ENGINEERING: {Role.EMPLOYEE},
    Department.EXECUTIVE: set(),
    Department.COMPANY: set(),
}


def allowed_roles_for(department: Department, classification: Classification) -> list[Role]:
    if classification == Classification.PUBLIC:
        roles = {Role.EMPLOYEE, Role.HR, Role.FINANCE, Role.ADMIN}
    elif classification == Classification.INTERNAL:
        roles = {Role.EMPLOYEE, Role.HR, Role.FINANCE, Role.ADMIN}
        if department == Department.HR:
            roles = {Role.EMPLOYEE, Role.HR, Role.ADMIN}
        elif department == Department.FINANCE:
            roles = {Role.EMPLOYEE, Role.FINANCE, Role.ADMIN}
    else:  # CONFIDENTIAL
        roles = set(_CONFIDENTIAL_OWNERS.get(department, set()))
        roles.add(Role.ADMIN)
    return sorted(roles, key=lambda r: r.value)


class AccessPolicy:
    """Filter helpers. Any candidate without an explicit role grant is dropped."""

    @staticmethod
    def is_visible(allowed_roles: list[Role], role: Role) -> bool:
        return role in allowed_roles

    @staticmethod
    def filter_chunks(chunks, role: Role):
        return [c for c in chunks if role in c.allowed_roles]

    @staticmethod
    def filter_documents(documents, role: Role):
        return [d for d in documents if role in d.allowed_roles]

    @staticmethod
    def summary() -> list[dict[str, object]]:
        rows = []
        for department in Department:
            for classification in Classification:
                rows.append(
                    {
                        "department": department.value,
                        "classification": classification.value,
                        "roles": [r.value for r in allowed_roles_for(department, classification)],
                    }
                )
        return rows
