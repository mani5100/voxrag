"""Create an account, or make an existing one an admin, in the Postgres database the service uses.

    cd services/rag
    uv run python -m scripts.create_user you@example.com --admin     # asks for the password
    uv run python -m scripts.create_user you@example.com --admin --promote  # existing account -> admin

The password is asked for interactively (never pass it on the command line: it would end up in
the shell history). Uses CHECKPOINT_DB_URL from the environment / .env.
"""

import argparse
import asyncio
import getpass
import sys

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.api.auth import PASSWORD_MAX, PASSWORD_MIN
from app.config import get_settings
from app.core.auth import hash_password
from app.core.users import EmailTaken, PostgresUserStore


async def main(email: str, admin: bool, promote: bool) -> int:
    url = get_settings().checkpoint_db_url
    if url == "memory":
        print("CHECKPOINT_DB_URL=memory: accounts aren't stored anywhere a script can reach.", file=sys.stderr)
        return 1
    async with AsyncConnectionPool(url, open=False, kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
        users = PostgresUserStore(pool)
        await users.setup()
        role = "admin" if admin else "user"
        if promote:
            found = await users.find_by_email(email)
            if found is None:
                print(f"No account for {email}.", file=sys.stderr)
                return 1
            await users.set_role(found[0].id, role)
            print(f"{found[0].email} is now {role}.")
            return 0
        password = getpass.getpass("Password: ")
        if not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
            print(f"The password must be {PASSWORD_MIN} to {PASSWORD_MAX} characters.", file=sys.stderr)
            return 1
        if getpass.getpass("Same password again: ") != password:
            print("The passwords don't match.", file=sys.stderr)
            return 1
        try:
            user = await users.create(email, hash_password(password), role)
        except EmailTaken:
            print(f"An account for {email} already exists (use --promote to change its role).", file=sys.stderr)
            return 1
        print(f"Created {user.email} ({user.role}).")
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("email")
    parser.add_argument("--admin", action="store_true", help="give the account the admin role")
    parser.add_argument("--promote", action="store_true", help="change an existing account's role instead")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.email, args.admin, args.promote)))
