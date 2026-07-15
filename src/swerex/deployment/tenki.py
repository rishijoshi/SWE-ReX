import logging
import shlex
import time
import uuid
from typing import Any

from typing_extensions import Self

from swerex import PACKAGE_NAME, REMOTE_EXECUTABLE_NAME
from swerex.deployment.abstract import AbstractDeployment
from swerex.deployment.config import TenkiDeploymentConfig
from swerex.deployment.hooks.abstract import CombinedDeploymentHook, DeploymentHook
from swerex.exceptions import DeploymentNotStartedError
from swerex.runtime.abstract import IsAliveResponse
from swerex.runtime.remote import RemoteRuntime
from swerex.utils.log import get_logger
from swerex.utils.wait import _wait_until_alive

__all__ = ["TenkiDeployment"]


class TenkiDeployment(AbstractDeployment):
    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        **kwargs: Any,
    ):
        """Deployment for Tenki Cloud (https://tenki.cloud) disposable Linux microVMs.

        The deployment creates a Tenki sandbox, starts the SWE-ReX server inside it,
        and exposes it through a Tenki preview URL that the runtime connects to.
        It only starts when the ``start`` method is called.

        Args:
            logger: The logger to use.
            **kwargs: Keyword arguments forwarded to `TenkiDeploymentConfig`.
        """
        self._config = TenkiDeploymentConfig(**kwargs)
        self._runtime: RemoteRuntime | None = None
        self._sandbox: Any = None
        self._sandbox_id: str | None = None
        self.logger = logger or get_logger("rex-deploy")
        self._hooks = CombinedDeploymentHook()
        self._client: Any = None
        # Auth token for the SWE-ReX server (not the Tenki API key)
        self._auth_token: str | None = None

    def add_hook(self, hook: DeploymentHook):
        self._hooks.add_hook(hook)

    @classmethod
    def from_config(cls, config: TenkiDeploymentConfig) -> Self:
        return cls(**config.model_dump())

    def _init_client(self):
        """Initialize the Tenki client.

        If no API key is configured, the SDK falls back to the ``TENKI_API_KEY`` /
        ``TENKI_AUTH_TOKEN`` environment variables.
        """
        from tenki_sandbox import Client

        client_kwargs: dict[str, Any] = {}
        if self._config.api_key:
            client_kwargs["auth_token"] = self._config.api_key
        self._client = Client(**client_kwargs)

    def _sandbox_identifier(self) -> str | None:
        """Return the sandbox id, tolerating either an attribute or a method."""
        value = getattr(self._sandbox, "id", None)
        return value() if callable(value) else value

    def _resolve_ids(self) -> tuple[str, str]:
        """Resolve the workspace and project IDs to create the sandbox under.

        Uses the configured IDs if provided, otherwise falls back to the first
        workspace/project on the account (the SDK does not track a "current"
        project the way the CLI does).
        """
        ws_id = self._config.workspace_id
        proj_id = self._config.project_id
        if ws_id and proj_id:
            return ws_id, proj_id

        identity = self._client.who_am_i()
        workspaces = identity.workspaces
        if not workspaces:
            msg = "No Tenki workspaces available for this API key"
            raise RuntimeError(msg)
        workspace = next((w for w in workspaces if w.id == ws_id), workspaces[0]) if ws_id else workspaces[0]
        if not workspace.projects:
            msg = f"No Tenki projects available in workspace {workspace.id}"
            raise RuntimeError(msg)
        project = (
            next((p for p in workspace.projects if p.id == proj_id), workspace.projects[0])
            if proj_id
            else workspace.projects[0]
        )
        return workspace.id, project.id

    def _get_token(self) -> str:
        """Generate a unique authentication token for the SWE-ReX server."""
        return str(uuid.uuid4())

    def _get_command(self, *, token: str) -> str:
        """Command that starts the SWE-ReX server, detached, inside the sandbox.

        The default Tenki image ships python3 but not pip/pipx, so if the
        ``swerex-remote`` executable is not already present we install pipx via
        apt (passwordless sudo is available) and run swe-rex with it. The whole
        thing is detached with ``setsid`` so it keeps running after ``exec``
        returns.
        """
        rex_args = f"--port {self._config.port} --auth-token {token}"
        main_command = f"{REMOTE_EXECUTABLE_NAME} {rex_args}"
        fallback_commands = [
            "sudo apt-get update -y",
            "sudo apt-get install -y pipx",
            "pipx ensurepath",
            f"pipx run {PACKAGE_NAME} {rex_args}",
        ]
        fallback_script = " && ".join(fallback_commands)
        inner_command = f"{main_command} || ( {fallback_script} )"
        return f"setsid bash -c {shlex.quote(inner_command)} </dev/null >/tmp/swerex.log 2>&1 &"

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        """Checks if the runtime is alive.

        Raises:
            DeploymentNotStartedError: If the deployment was not started.
        """
        if self._runtime is None or self._sandbox is None:
            raise DeploymentNotStartedError()
        return await self._runtime.is_alive(timeout=timeout)

    async def _wait_until_alive(self, timeout: float):
        return await _wait_until_alive(self.is_alive, timeout=timeout, function_timeout=self._config.runtime_timeout)

    async def start(self):
        """Starts the runtime in a Tenki sandbox."""
        self._init_client()
        workspace_id, project_id = self._resolve_ids()
        self.logger.info(f"Creating Tenki sandbox in workspace {workspace_id}, project {project_id}...")

        create_kwargs: dict[str, Any] = {
            "name": f"swe-rex-{uuid.uuid4().hex[:8]}",
            "workspace_id": workspace_id,
            "project_id": project_id,
            "cpu_cores": self._config.cpu_cores,
            "memory_mb": self._config.memory_mb,
            # allow_inbound is required for the preview URL to be reachable
            "allow_inbound": True,
            # cost safety: kill the sandbox after this many seconds no matter what
            "max_duration": self._config.deployment_timeout,
        }
        if self._config.image:
            create_kwargs["image"] = self._config.image
        create_kwargs = {k: v for k, v in create_kwargs.items() if v is not None}

        self._sandbox = self._client.create(**create_kwargs)
        self._sandbox_id = self._sandbox_identifier()
        self.logger.info(f"Created Tenki sandbox with ID: {self._sandbox_id}")

        self._auth_token = self._get_token()
        command = self._get_command(token=self._auth_token)
        self.logger.info("Starting SWE-ReX server in Tenki sandbox...")
        result = self._sandbox.exec("bash", "-lc", command)
        if result.exit_code != 0:
            output = (result.stdout or b"").decode(errors="replace") + (result.stderr or b"").decode(errors="replace")
            await self.stop()
            msg = f"Failed to launch SWE-ReX server: {output}"
            raise RuntimeError(msg)

        exposed = self._sandbox.expose_port(self._config.port)
        host = exposed.url
        self.logger.info(f"SWE-ReX server exposed at {host}")

        self._runtime = RemoteRuntime(
            host=host,
            port=None,
            auth_token=self._auth_token,
            timeout=self._config.runtime_timeout,
            logger=self.logger,
        )

        t0 = time.time()
        try:
            await self._wait_until_alive(timeout=self._config.startup_timeout)
        except Exception:
            self._log_server_output()
            await self.stop()
            raise
        self.logger.info(f"Runtime started in {time.time() - t0:.2f}s")

    def _log_server_output(self):
        """Best-effort dump of the server log to aid debugging a failed start."""
        if self._sandbox is None:
            return
        try:
            log = self._sandbox.exec("bash", "-lc", "tail -n 50 /tmp/swerex.log 2>/dev/null")
            output = (log.stdout or b"").decode(errors="replace")
            if output.strip():
                self.logger.error(f"SWE-ReX server log (last 50 lines):\n{output}")
        except Exception as e:
            self.logger.debug(f"Could not read SWE-ReX server log: {e}")

    async def stop(self):
        """Stops the runtime and terminates the Tenki sandbox."""
        if self._runtime is not None:
            # Never let a failed runtime close (e.g. network hiccup) prevent us
            # from terminating the sandbox, which would leak a running microVM.
            try:
                await self._runtime.close()
            except Exception as e:
                self.logger.debug(f"Error closing runtime, continuing to terminate sandbox: {e}")
            self._runtime = None

        if self._sandbox is not None:
            try:
                self.logger.info(f"Terminating Tenki sandbox with ID: {self._sandbox_id}")
                self._sandbox.terminate()
            except Exception as e:
                self.logger.error(f"Failed to terminate Tenki sandbox: {e}")

        self._sandbox = None
        self._sandbox_id = None
        self._auth_token = None

        if self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            self._client = None

    @property
    def runtime(self) -> RemoteRuntime:
        """Returns the runtime if running.

        Raises:
            DeploymentNotStartedError: If the deployment was not started.
        """
        if self._runtime is None:
            raise DeploymentNotStartedError()
        return self._runtime
