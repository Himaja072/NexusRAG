"""Create demo users (data/users.json) with hashed passwords."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexusrag.auth import hash_password  # noqa: E402

USERS = [
    ("alice", "Alice (Employee)", "employee", "employee-demo"),
    ("hana", "Hana (HR Partner)", "hr", "hr-demo"),
    ("frank", "Frank (Finance Analyst)", "finance", "finance-demo"),
    ("admin", "Ada (Platform Admin)", "admin", "admin-demo"),
]


def main() -> None:
    payload = [
        {
            "username": username,
            "display_name": display_name,
            "role": role,
            "password_hash": hash_password(password),
        }
        for username, display_name, role, password in USERS
    ]
    path = ROOT / "data" / "users.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {path} with {len(payload)} users")


if __name__ == "__main__":
    main()
