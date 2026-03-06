"""Test configuration and shared fixtures."""

import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv()


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: tests that call Azure services",
    )


@pytest.fixture(scope="session")
def gremlin_host():
    """Gremlin host from env — skip if not configured."""
    host = os.getenv("GREMLIN_HOST")
    if not host:
        pytest.skip("GREMLIN_HOST not set")
    return host


@pytest.fixture(scope="session")
def openai_endpoint():
    """Azure OpenAI endpoint from env."""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    if not endpoint:
        pytest.skip("AZURE_OPENAI_ENDPOINT not set")
    return endpoint
