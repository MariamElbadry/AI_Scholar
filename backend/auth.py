import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Conversation, User

ALGORITHM = "HS256"
TOKEN_DAYS = float(os.getenv("AI_SCHOLAR_TOKEN_DAYS", "7"))
SECRET_FILE = Path(__file__).resolve().parent / "data" / "jwt_secret.txt"
USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,32}$")

bearer_scheme = HTTPBearer(auto_error=False)
_secret = None
_dummy_hash = None


def get_secret():
    global _secret
    if _secret:
        return _secret

    _secret = os.getenv("AI_SCHOLAR_JWT_SECRET", "").strip()
    if not _secret and SECRET_FILE.exists():
        _secret = SECRET_FILE.read_text(encoding="utf-8").strip()
    if not _secret:
        _secret = secrets.token_urlsafe(48)
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        SECRET_FILE.write_text(_secret, encoding="utf-8")
    return _secret


def normalize_username(username: str) -> str:
    return username.strip().lower()


def validate_credentials(username: str, password: str):
    if not USERNAME_PATTERN.fullmatch(username):
        return "Username must be 3-32 characters: letters, digits, dot, dash or underscore."
    if len(password) < 6:
        return "Password must be at least 6 characters."
    if len(password.encode("utf-8")) > 72:
        return "Password is too long."
    return None


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    encoded = password.encode("utf-8")
    if len(encoded) > 72:
        return False
    try:
        return bcrypt.checkpw(encoded, password_hash.encode("ascii"))
    except ValueError:
        return False


def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user.id,
        "iat": now,
        "exp": now + timedelta(days=TOKEN_DAYS),
    }
    return jwt.encode(payload, get_secret(), algorithm=ALGORITHM)


def register_user(db: Session, username: str, password: str):
    is_first_user = db.query(User).count() == 0
    user = User(
        username=username,
        password_hash=hash_password(password),
        is_admin=is_first_user,
    )
    db.add(user)
    db.flush()

    # The first account (admin) keeps the chats created before accounts existed
    if is_first_user:
        db.query(Conversation).filter(Conversation.user_id.is_(None)).update(
            {Conversation.user_id: user.id},
            synchronize_session=False,
        )

    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, username: str, password: str):
    global _dummy_hash
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        # Same bcrypt cost as a real check, so unknown usernames are not faster
        if _dummy_hash is None:
            _dummy_hash = hash_password(secrets.token_urlsafe(16))
        verify_password(password, _dummy_hash)
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def unauthorized(detail: str = "Please log in to continue."):
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None:
        raise unauthorized()

    try:
        payload = jwt.decode(
            credentials.credentials,
            get_secret(),
            algorithms=[ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise unauthorized("Your session has expired. Please log in again.")
    except jwt.InvalidTokenError:
        raise unauthorized()

    user = db.get(User, payload["sub"])
    if user is None:
        raise unauthorized()
    return user
