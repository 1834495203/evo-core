"""Java-style Composition Root & Fluent Builder assembling ResearchKernel and its collaborators."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel

from .config import CoreConfig, ThinkingMode
from .core.compactor import ContextCompactor
from .core.kernel import ResearchKernel
from .core.literature_fetch import PaperContentFetcher
from .core.llm import ChatClient, LLMClientAdapterChatModel
from .core.services import (
    ExperimentService,
    LiteratureService,
    NotebookService,
    WorkspaceService,
)
from .domain.events import KernelEventListener
from .domain.ports import (
    CheckpointRepository,
    ExecutionBackend,
    LLMClient,
    PaperContentFetcherPort,
    ResearchRepository,
)
from .interfaces.tools import ResearchToolFactory
from .prompts import PromptCatalog
from .sandbox import build_backend
from .storage.checkpoint import RunCheckpointStore
from .storage.store import ResearchStore


class KernelBuilder:
    """Fluent IoC builder separating object graph construction from ResearchKernel business logic."""

    def __init__(self, config: CoreConfig) -> None:
        self._config = config
        self._chat_model: BaseChatModel | None = None
        self._aux_chat_model: BaseChatModel | None = None
        self._llm_client: LLMClient | None = None
        self._repository: ResearchRepository | None = None
        self._checkpoint_store: CheckpointRepository | None = None
        self._backend: ExecutionBackend | None = None
        self._paper_fetcher: PaperContentFetcherPort | None = None
        self._prompt_catalog: PromptCatalog | None = None
        self._event_listener: KernelEventListener | None = None
        self._callbacks: tuple[BaseCallbackHandler, ...] = ()

    def with_chat_model(self, chat_model: BaseChatModel) -> KernelBuilder:
        self._chat_model = chat_model
        return self

    def with_aux_chat_model(self, aux_chat_model: BaseChatModel) -> KernelBuilder:
        self._aux_chat_model = aux_chat_model
        return self

    def with_llm_client(self, llm_client: LLMClient) -> KernelBuilder:
        self._llm_client = llm_client
        return self

    def with_repository(self, repository: ResearchRepository) -> KernelBuilder:
        self._repository = repository
        return self

    def with_checkpoint_store(self, checkpoint_store: CheckpointRepository) -> KernelBuilder:
        self._checkpoint_store = checkpoint_store
        return self

    def with_backend(self, backend: ExecutionBackend) -> KernelBuilder:
        self._backend = backend
        return self

    def with_paper_fetcher(self, fetcher: PaperContentFetcherPort) -> KernelBuilder:
        self._paper_fetcher = fetcher
        return self

    def with_prompt_catalog(self, catalog: PromptCatalog) -> KernelBuilder:
        self._prompt_catalog = catalog
        return self

    def with_event_listener(self, listener: KernelEventListener) -> KernelBuilder:
        self._event_listener = listener
        return self

    def with_callbacks(self, callbacks: Sequence[BaseCallbackHandler]) -> KernelBuilder:
        self._callbacks = tuple(callbacks)
        return self

    def _resolve_models(self) -> tuple[BaseChatModel, BaseChatModel, str | None]:
        cfg = self._config
        if self._chat_model is not None:
            aux = self._aux_chat_model or self._chat_model
            extra_secret = self._llm_client.api_key if self._llm_client is not None else None
            return self._chat_model, aux, extra_secret

        if self._llm_client is not None:
            if isinstance(self._llm_client, ChatClient):
                primary = self._llm_client.for_model(internal_retries=0)
                aux = self._aux_chat_model or self._llm_client.for_model(
                    model=cfg.effective_aux_model(),
                    max_tokens=cfg.compactor.summary_max_output_tokens,
                    thinking_override=ThinkingMode.DISABLED,
                    internal_retries=cfg.max_retries,
                )
                return primary, aux, self._llm_client.api_key
            adapted = LLMClientAdapterChatModel(llm_client=self._llm_client, model_name=cfg.model)
            return adapted, self._aux_chat_model or adapted, self._llm_client.api_key

        creds = cfg.resolved_api_credentials()
        gateway = ChatClient(
            api_key=creds.api_key,
            base_url=creds.base_url,
            default_model=cfg.model,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_output_tokens,
            timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
            retry_policy=cfg.retry_policy,
        )
        primary = gateway.for_model(internal_retries=0)
        aux = self._aux_chat_model or gateway.for_model(
            model=cfg.effective_aux_model(),
            max_tokens=cfg.compactor.summary_max_output_tokens,
            thinking_override=ThinkingMode.DISABLED,
            internal_retries=cfg.max_retries,
        )
        return primary, aux, creds.api_key

    def build(self) -> ResearchKernel:
        cfg = self._config
        workspace_dir = Path(cfg.workspace).resolve()
        run_dir = Path(cfg.run_dir).resolve()
        workspace_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        chat_model, aux_chat_model, extra_secret = self._resolve_models()
        secrets = cfg.secrets_to_redact(extra_secret)

        repository = self._repository or ResearchStore(
            run_dir / "system",
            busy_timeout_seconds=cfg.runtime_policy.sqlite_busy_timeout_seconds,
            task_preview_chars=cfg.runtime_policy.study_event_preview_chars,
        )
        checkpoint_store = self._checkpoint_store or RunCheckpointStore(
            run_dir,
            secrets=secrets,
            min_redact_length=cfg.runtime_policy.min_secret_redact_length,
        )
        backend = self._backend or build_backend(
            cfg.sandbox,
            workspace=workspace_dir,
            executions_dir=run_dir / "executions",
            experiment_policy=cfg.experiment_policy,
        )
        prompt_catalog = self._prompt_catalog or PromptCatalog(cfg.prompts_dir)
        paper_fetcher = self._paper_fetcher or PaperContentFetcher(cfg.literature_policy)
        sandbox_policy = cfg.sandbox.to_policy(workspace_dir)

        workspace_service = WorkspaceService(
            workspace_dir,
            policy=cfg.workspace_policy,
            check_python_syntax=cfg.check_python_syntax,
        )
        notebook_service = NotebookService(
            repository,
            policy=cfg.notebook_policy,
        )
        literature_service = LiteratureService(
            repository,
            paper_fetcher,
            policy=cfg.literature_policy,
            workspace=workspace_dir,
        )
        experiment_service = ExperimentService(
            repository,
            backend,
            sandbox_policy,
            workspace_dir,
            policy=cfg.experiment_policy,
            max_experiments=cfg.budget.max_experiments,
        )
        tool_factory = ResearchToolFactory(
            repository=repository,
            workspace_service=workspace_service,
            experiment_service=experiment_service,
            notebook_service=notebook_service,
            literature_service=literature_service,
            workspace_policy=cfg.workspace_policy,
            experiment_policy=cfg.experiment_policy,
            literature_policy=cfg.literature_policy,
            max_output_chars=cfg.max_output_chars,
        )
        compactor = ContextCompactor(
            config=cfg.compactor,
            repository=repository,
            prompt_catalog=prompt_catalog,
        )

        return ResearchKernel(
            chat_model=chat_model,
            aux_chat_model=aux_chat_model,
            repository=repository,
            checkpoint_store=checkpoint_store,
            backend=backend,
            tool_factory=tool_factory,
            notebook_service=notebook_service,
            compactor=compactor,
            prompt_catalog=prompt_catalog,
            budget_config=cfg.budget,
            compactor_config=cfg.compactor,
            retry_policy=cfg.retry_policy,
            runtime_policy=cfg.runtime_policy,
            max_retries=cfg.max_retries,
            model_name=cfg.model,
            workspace_dir=workspace_dir,
            run_dir=run_dir,
            event_listener=self._event_listener,
            callbacks=self._callbacks,
        )
