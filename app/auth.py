"""
app/auth.py

JWT-based auth using OAuth2PasswordBearer — directly reused from
Log Anomaly Detection Platform's app/auth.py, since that pattern is
already proven working in production (see that project's own README).
Added specifically in response to this project's own incidents.md #6:
a live, public, unauthenticated /ingest endpoint was actually used by
an unknown third party within hours of deployment.

In production, replace the in-memory _FAKE_USERS_DB with a real users
table, and load SECRET_KEY from an environment variable / secrets
manager, never hardcode it.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel
import os

# Both secrets are required (red-team incident #18, finding 6): with either unset, the service
# used to start with values published in this file, so anyone could log in or forge a token.
# RAG_ALLOW_DEV_DEFAULTS=1 brings the old defaults back for local development only.
_DEV_DEFAULTS = os.environ.get("RAG_ALLOW_DEV_DEFAULTS") == "1"
SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or ("CHANGE_ME_dev_only_secret_key" if _DEV_DEFAULTS else None)
_DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD") or ("changeme123" if _DEV_DEFAULTS else None)
if not SECRET_KEY or not _DEMO_PASSWORD:
    raise RuntimeError(
        "JWT_SECRET_KEY and DEMO_PASSWORD must both be set (on Hugging Face: Space settings, "
        "Variables and secrets). For local development only, set RAG_ALLOW_DEV_DEFAULTS=1."
    )
# The reviewer account (incident #10): only it can mark a document as reviewed policy, which
# the /ask prompt then labels "policy library". Optional: with POLICY_TEAM_PASSWORD unset the
# account does not exist, and every document is labelled an unreviewed upload.
_POLICY_TEAM_PASSWORD = os.environ.get("POLICY_TEAM_PASSWORD") or ("changeme-policy" if _DEV_DEFAULTS else None)
REVIEWER = "reviewer"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

_FAKE_USERS_DB = {
    "analyst": {
        "username": "analyst",
        "hashed_password": pwd_context.hash(_DEMO_PASSWORD),
        "roles": set(),
    }
}
if _POLICY_TEAM_PASSWORD:
    _FAKE_USERS_DB["policy-team"] = {
        "username": "policy-team",
        "hashed_password": pwd_context.hash(_POLICY_TEAM_PASSWORD),
        "roles": {REVIEWER},
    }


def has_role(username: str, role: str) -> bool:
    return role in _FAKE_USERS_DB.get(username, {}).get("roles", set())


class Token(BaseModel):
    access_token: str
    token_type: str


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def authenticate_user(username: str, password: str):
    user = _FAKE_USERS_DB.get(username)
    if not user or not verify_password(password, user["hashed_password"]):
        return None
    return user


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None or username not in _FAKE_USERS_DB:  # a validly signed token must still name a user
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    return username
