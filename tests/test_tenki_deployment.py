import os

import pytest

from swerex.deployment.tenki import TenkiDeployment
from swerex.exceptions import DeploymentNotStartedError


@pytest.mark.cloud
@pytest.mark.slow
@pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") == "true", reason="Skipping cloud tests in github actions")
@pytest.mark.skipif(not os.getenv("TENKI_API_KEY"), reason="TENKI_API_KEY not set")
async def test_tenki_deployment():
    d = TenkiDeployment(startup_timeout=420, deployment_timeout=60 * 30)
    with pytest.raises(DeploymentNotStartedError):
        await d.is_alive()
    await d.start()
    try:
        assert await d.is_alive()
    finally:
        await d.stop()
