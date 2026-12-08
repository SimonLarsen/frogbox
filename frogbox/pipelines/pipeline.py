import datetime
import re
import warnings
from abc import ABC
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from os import PathLike
from typing import Any, cast

import torch
from accelerate import Accelerator
from accelerate.tracking import MLflowTracker, WandBTracker
from PIL import Image
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset
from torchmetrics import Metric

from ..config import (
    Config,
    LossDefinition,
    MetricDefinition,
    ModelDefinition,
    ObjectDefinition,
    OptimizerDefinition,
    TrackerType,
    create_object_from_config,
    parse_log_interval,
)
from ..engines.engine import (
    Engine,
    Evaluator,
    EvaluatorFactory,
    Trainer,
    TrainerFactory,
)
from ..engines.events import MatchableEvent
from ..handlers.checkpoint import Checkpoint
from ..handlers.composite_loss_logger import CompositeLossLogger
from ..handlers.metric_logger import MetricLogger, MetricTransform
from ..handlers.optimizer_logger import OptimizerLogger
from .composite_loss import CompositeLoss
from .name_generation import generate_name


class Pipeline(ABC):
    """Pipeline abstract base class."""

    config: Config
    accelerator: Accelerator
    trainer: Trainer
    evaluator: Evaluator

    _models: dict[str, torch.nn.Module]
    _optimizers: dict[str, dict[str, torch.optim.Optimizer]]
    _schedulers: dict[str, dict[str, LRScheduler]]
    _losses: dict[str, CompositeLoss]
    _datasets: dict[str, Dataset]
    _loaders: dict[str, DataLoader]
    _metrics: dict[str, Metric]
    _metric_transforms: dict[str, MetricTransform]

    _run_name: str | None = None

    def __init__(
        self,
        config: Config,
        models: Mapping[str, ModelDefinition],
        losses: Mapping[str, Mapping[str, LossDefinition]],
        trainer: TrainerFactory,
        evaluator: EvaluatorFactory,
        checkpoint: str | PathLike | None = None,
        checkpoint_keys: Sequence[str] | None = None,
    ):
        """Create base pipeline."""
        self.config = config

        # Create accelerator
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=config.tracker,
        )

        self._setup_tracker()

        self._create_data_loaders(
            batch_size=config.batch_size,
            loader_workers=config.loader_workers,
            datasets=config.datasets,
            loaders=config.loaders,
        )
        self._create_models(models)
        self._create_losses(losses)
        self._create_metrics(config.metrics)

        self.trainer = trainer(
            self._models, self._optimizers, self._schedulers, self._losses
        )
        self.evaluator = evaluator(self._models)

        # Log trainer losses
        for name, loss in self._losses.items():
            CompositeLossLogger(
                loss=loss, log_function=self.log, prefix=f"loss/{name}/"
            ).attach(self.trainer)

        # Log learning rates
        for name1, optimizer_group in self._optimizers.items():
            for name2, optimizer in optimizer_group.items():
                OptimizerLogger(
                    optimizer=optimizer,
                    params=["lr"],
                    log_function=self.log,
                    prefix=f"optimizer/{name1}/{name2}/",
                ).attach(self.trainer)

        # Attach evaluator and log metrics
        if "val" in self._loaders:
            self.trainer.add_event_handler(
                event=self.log_interval,
                function=lambda: self.evaluator.run(
                    accelerator=self.accelerator,
                    loader=self._loaders["val"],
                    progress_label="val",
                ),
            )

            MetricLogger(
                metrics=self._metrics,
                transforms=self._metric_transforms,
                log_function=self.log,
                prefix="metrics/",
            ).attach(self.evaluator)
        else:
            warnings.warn(
                'No "val" dataset provided. Validation will not be performed.'
            )

        # Create and attach checkpoints
        to_save, to_unwrap = self._get_checkpoint_dict()
        output_folder = f"checkpoints/{self.run_name}"
        for ckpt_cfg in config.checkpoints:
            score_function = None
            if ckpt_cfg.metric is not None:
                score_function = partial(
                    lambda metric: metric.compute().item(),
                    metric=self._metrics[ckpt_cfg.metric],
                )

            checkpoint_handler = Checkpoint(
                accelerator=self.accelerator,
                config=self.config,
                to_save=to_save,
                output_folder=output_folder,
                global_step_function=lambda: self.trainer.iteration,
                score_function=score_function,
                score_name=ckpt_cfg.metric,
                score_mode=ckpt_cfg.mode,
                to_unwrap=to_unwrap,
                max_saved=ckpt_cfg.num_saved,
                filename_prefix=ckpt_cfg.filename_prefix,
            )
            self.trainer.add_event_handler(
                event=parse_log_interval(ckpt_cfg.interval),
                function=checkpoint_handler,
            )

        # Load checkpoint
        if checkpoint is not None:
            self._load_checkpoint(
                path=checkpoint,
                to_load=to_save,
                to_unwrap=to_unwrap,
                keys=checkpoint_keys,
            )

        # Install callbacks
        for cfg in config.callbacks:
            self.install_callback(
                event=parse_log_interval(cfg.interval),
                callback=create_object_from_config(cfg),
                engine=cfg.engine,
            )

    def _setup_tracker(self):
        init_kwargs = {}

        if self.config.tracker is not None:
            tracker_kwargs = {}
            if self.config.tracker_kwargs is not None:
                tracker_kwargs.update(self.config.tracker_kwargs)

            if self.config.tracker == TrackerType.WANDB:
                tracker_kwargs["name"] = self.run_name

            elif self.config.tracker == TrackerType.MLFLOW:
                import mlflow.config

                mlflow.config.enable_system_metrics_logging()
                mlflow.config.enable_async_logging(True)
                tracker_kwargs["run_name"] = self.run_name

            init_kwargs[self.config.tracker.value] = tracker_kwargs

        self.accelerator.init_trackers(
            project_name=self.config.project,
            config=self.config.model_dump(),
            init_kwargs=init_kwargs,
        )

    def _create_data_loaders(
        self,
        batch_size: int,
        loader_workers: int,
        datasets: Mapping[str, ObjectDefinition],
        loaders: Mapping[str, ObjectDefinition] | None = None,
    ):
        if loaders is None:
            loaders = {}

        self._datasets = {}
        self._loaders = {}

        with self.accelerator.local_main_process_first():
            for split in datasets:
                ds = create_object_from_config(datasets[split])
                self._datasets[split] = ds

                if split in loaders:
                    loader = create_object_from_config(
                        loaders[split],
                        dataset=ds,
                        batch_size=batch_size,
                        num_workers=loader_workers,
                    )
                else:
                    loader = DataLoader(
                        dataset=ds,
                        batch_size=batch_size,
                        num_workers=loader_workers,
                        shuffle=split == "train",
                        persistent_workers=split == "train",
                    )

                loader = self.accelerator.prepare(loader)
                self._loaders[split] = loader

    def _create_models(self, models: Mapping[str, ModelDefinition]):
        self._models = {}
        self._optimizers = {}
        self._schedulers = {}

        for model_name, model_cfg in models.items():
            model = create_object_from_config(model_cfg)
            model = self.accelerator.prepare(model)

            self._models[model_name] = model
            self._optimizers[model_name] = {}
            self._schedulers[model_name] = {}

            for optimizer_name, optimizer_cfg in model_cfg.optimizers.items():
                optimizer = self._create_optimizer(optimizer_cfg, model)

                scheduler = create_object_from_config(
                    optimizer_cfg.scheduler,
                    optimizer=optimizer,
                    max_iterations=self.max_iterations,
                )

                optimizer, scheduler = self.accelerator.prepare(optimizer, scheduler)
                self._optimizers[model_name][optimizer_name] = optimizer
                self._schedulers[model_name][optimizer_name] = scheduler

    def _create_optimizer(
        self,
        config: OptimizerDefinition,
        model: torch.nn.Module,
    ) -> torch.optim.Optimizer:
        params: Iterable[torch.nn.Parameter]
        if isinstance(config.parameters, str):
            regex = re.compile(config.parameters)
            params = [m for n, m in model.named_parameters() if regex.match(n)]
        elif isinstance(config.parameters, ObjectDefinition):
            get_params = create_object_from_config(config.parameters)
            params = get_params(model)
        else:
            params = list(model.parameters())

        return create_object_from_config(config, params=params)

    def _create_losses(self, losses: Mapping[str, Mapping[str, LossDefinition]]):
        self._losses = {}
        for name, cfg in losses.items():
            self._losses[name] = self._create_composite_loss(cfg)

    def _create_composite_loss(
        self,
        config: Mapping[str, LossDefinition],
    ) -> CompositeLoss:
        labels = []
        losses = []
        weights = []
        transforms = []
        for label, loss_cfg in config.items():
            labels.append(label)
            losses.append(create_object_from_config(loss_cfg))
            weights.append(loss_cfg.weight)
            if loss_cfg.transform is not None:
                transforms.append(create_object_from_config(loss_cfg.transform))
            else:
                transforms.append(None)

        loss_fn = CompositeLoss(
            labels=labels,
            losses=losses,
            weights=weights,
            transforms=transforms,
        ).to(self.device)
        return loss_fn

    def _create_metrics(
        self,
        config: Mapping[str, MetricDefinition],
    ) -> None:
        self._metrics = {}
        self._metric_transforms = {}
        for label, conf in config.items():
            self._metrics[label] = create_object_from_config(
                config=conf,
                sync_on_compute=False,
            ).to(self.device)

            if conf.transform is not None:
                self._metric_transforms[label] = create_object_from_config(
                    config=conf.transform,
                )

    def _get_checkpoint_dict(self) -> tuple[Mapping[str, Any], Sequence[str]]:
        to_save: dict[str, Any] = {"trainer": self.trainer}
        to_unwrap = [f"model_{name}" for name in self._models]
        for name, model in self._models.items():
            to_save[f"model_{name}"] = model
        for name1, optimizer_group in self._optimizers.items():
            for name2, optimizer in optimizer_group.items():
                to_save[f"optimizer_{name1}_{name2}"] = optimizer
        for name1, scheduler_group in self._schedulers.items():
            for name2, scheduler in scheduler_group.items():
                to_save[f"scheduler_{name1}_{name2}"] = scheduler
        return to_save, to_unwrap

    def _load_checkpoint(
        self,
        path: str | PathLike,
        to_load: Mapping[str, Any],
        to_unwrap: Sequence[str] | None = None,
        keys: Sequence[str] | None = None,
    ) -> None:
        """
        Load checkpoint from file.

        Attributes
        ----------
        path : path-like
            Path to checkpoint file.
        to_load : mapping
            Mapping with objects to load.
        to_unwrap : list of str
            Keys for objects to unwrap before loading.
        keys : list of str (optional)
            List of keys to filter.
        """
        if keys is None:
            keys = list(to_load.keys())
        to_load = {k: to_load[k] for k in keys}

        Checkpoint.load_checkpoint(
            accelerator=self.accelerator,
            path=path,
            to_load=to_load,
            to_unwrap=to_unwrap,
        )
        self.accelerator.wait_for_everyone()

    def install_callback(
        self,
        event: MatchableEvent,
        callback: Callable[["Pipeline"], None],
        engine: str = "trainer",
        only_main_process: bool = False,
        **kwargs,
    ) -> None:
        """
        Install callback in pipeline.

        Parameters
        ----------
        event : MatchableEvent
            Event to trigger callback.
        callback : callable
            Callback function.
            Should take a single argument `pipeline` and return nothing.
        engine : str
            Which engine to install callback in. Defaults to "trainer".
        only_main_process : bool
            Install only in main process. Only affects distributed setups.
        kwargs : keyword arguments
            Optional keyword arguments to be passed to callback.
        """
        if not only_main_process or self.accelerator.is_main_process:
            target = getattr(self, engine)
            if not isinstance(target, Engine):
                raise ValueError(
                    f"'{engine}' is not an engine. Cannot install callback."
                )

            target.add_event_handler(event, callback, self, **kwargs)

    def run(self) -> None:
        """Run pipeline."""
        try:
            self.trainer.run(
                accelerator=self.accelerator,
                loader=self._loaders["train"],
                max_epochs=self.config.max_epochs,
                progress_label="train",
            )
        except KeyboardInterrupt:
            self.print("Interrupted")
        finally:
            self.accelerator.end_training()

    def log(self, data: Mapping[str, Any]) -> None:
        """Log data to tracker(s)."""
        self.accelerator.log(dict(data), step=self.trainer.iteration)

    def log_images(self, key: str, images: Sequence[Image.Image]) -> None:
        "Log images to tracker(s)."
        step = self.trainer.iteration
        for tracker in self.accelerator.trackers:
            if isinstance(tracker, WandBTracker):
                tracker.log_images(values={key: images}, step=step)

            elif isinstance(tracker, MLflowTracker):
                if len(images) != 1:
                    raise RuntimeError("MLFlow only supports logging single images.")

                import mlflow

                mlflow.log_image(images[0], key=key, step=step)

            else:
                raise TypeError(
                    "log_images is not supported for" + tracker.__class__.__name__
                )

    def print(self, *args, **kwargs) -> None:
        """Drop in replacement of `print()` to only print once per server."""
        self.accelerator.print(*args, **kwargs)

    def gather_for_metrics(self, input_data, use_gather_object: bool = False):
        """
        Gathers `input_data` and potentially drops duplicates in the last
        batch if on a distributed system. Should be used for gathering the
        inputs and targets for metric calculation.

        Wrapper around [`Accelerator.gather_for_metrics`](https://huggingface.co/docs/accelerate/main/en/package_reference/accelerator#accelerate.Accelerator.gather_for_metrics).
        """
        return self.accelerator.gather_for_metrics(input_data, use_gather_object)

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    @property
    def is_main_process(self) -> bool:
        """True for one process only."""
        return self.accelerator.is_main_process

    @property
    def is_local_main_process(self) -> bool:
        """True for one process per server."""
        return self.accelerator.is_local_main_process

    @property
    def run_name(self) -> str:
        """Get name of current run."""
        if self._run_name is None:
            # Generate random name
            suffix = generate_name()
            now = datetime.datetime.now(datetime.timezone.utc)
            timestamp = now.strftime("%Y%m%d-%H%M")
            new_name = f"{timestamp}-{suffix}"

            # Gather names from all nodes and keep first one
            all_names = self.accelerator.gather_for_metrics(
                input_data=[new_name],
                use_gather_object=True,
            )
            self._run_name = cast(str, all_names[0])

        return self._run_name

    @property
    def log_interval(self) -> MatchableEvent:
        return parse_log_interval(self.config.log_interval)

    @property
    def max_iterations(self) -> int:
        mult = 1 if self.accelerator.split_batches else self.accelerator.num_processes
        return len(self._loaders["train"]) * self.config.max_epochs * mult
