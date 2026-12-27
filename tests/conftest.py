"""Both secrets are required at startup (app/auth.py). Tests run with throwaway values,
set before any test module imports the app."""

import os

os.environ.setdefault("JWT_SECRET_KEY", "test-only-jwt-secret-not-for-deployment")
os.environ.setdefault("DEMO_PASSWORD", "test-only-password")
