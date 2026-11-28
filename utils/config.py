import os
from typing import Optional

import streamlit as st


def get_secret(name: str) -> Optional[str]:
    """Return a secret from Streamlit secrets, falling back to environment variables (.env).

    Never raises: a missing or malformed secrets.toml simply falls through to os.environ.
    """
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value or os.environ.get(name) or None
