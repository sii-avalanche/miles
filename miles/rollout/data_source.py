import abc
import copy
import hashlib
import json
import logging
import os
import random
from pathlib import Path

import torch

from miles.utils.data import Dataset
from miles.utils.function_registry import load_function
from miles.utils.processing_utils import load_processor, load_tokenizer
from miles.rollout.sample_mixer import extract_sample_domain, validate_sample_mixer_args
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


def compute_global_dataset_state_path(directory: str, *, rollout_id: int | None) -> str:
    return os.path.join(directory, f"rollout/global_dataset_state_dict_{rollout_id}.pt")


def apply_system_prompt(
    sample: Sample,
    system_prompt: list[dict] | None,
    seed: int,
    tokenizer,
) -> Sample:
    chat_template_fn = sample.metadata.pop("_apply_chat_template_fn", None)
    if chat_template_fn is None or system_prompt is None or sample.prompt == "":
        return sample
    digest = hashlib.sha256(f"{seed}_{sample.group_index}".encode()).hexdigest()
    chosen = system_prompt[int(digest, 16) % len(system_prompt)]
    sample.metadata["_messages_dict"] = [{"role": "system", "content": chosen["content"]}] + sample.metadata[
        "_messages_dict"
    ]
    sample.metadata["system_prompt_metadata"] = chosen["metadata"]
    sample.prompt = chat_template_fn(sample.metadata["_messages_dict"], tokenizer=tokenizer)
    return sample


class DataSource(abc.ABC):
    @abc.abstractmethod
    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        """
        Return num_samples samples
        """

    @abc.abstractmethod
    def add_samples(self, samples: list[list[Sample]]):
        """
        Add samples to the data source
        """

    @abc.abstractmethod
    def save(self, rollout_id):
        """
        Save the state of the data source
        """

    @abc.abstractmethod
    def load(self, rollout_id=None):
        """
        Load the state of the data source
        """

    def get_buffer_length(self) -> int | None:
        """Pending-sample backlog, or None for sources without a buffer."""
        return None


# TODO may further refactor data-loading part later
class RolloutDataSource(DataSource):
    def __init__(self, args):
        self.args = args

        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        self.seed = args.rollout_seed
        # TODO remove this
        self.metadata = {}
        self.system_prompt = None
        self.tokenizer = None
        if args.rollout_global_dataset:
            tokenizer = load_tokenizer(
                args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
            )
            processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

            # TODO move (during the refactor)
            if (d := args.dump_details) is not None:
                tokenizer.save_pretrained(Path(d) / "tokenizer")
                # Bespoke processors (e.g. Inkling's) are not ProcessorMixin and cannot serialise.
                if hasattr(processor, "save_pretrained"):
                    processor.save_pretrained(Path(d) / "processor")

            # Build a record-stream filter that wraps Dataset's read_file: the user
            # function `prefilter(args, record) -> bool` decides per record whether to
            # keep it; failing records are dropped and iteration continues.
            data_filter = None
            if args.data_prefilter_path is not None:
                prefilter_fn = load_function(args.data_prefilter_path)

                def data_filter(records):
                    for record in records:
                        if prefilter_fn(args, record):
                            yield record

            self.dataset = Dataset(
                args.prompt_data,
                tokenizer=tokenizer,
                processor=processor,
                max_length=args.rollout_max_prompt_len,
                prompt_key=args.input_key,
                multimodal_keys=args.multimodal_keys,
                label_key=args.label_key,
                metadata_key=args.metadata_key,
                tool_key=args.tool_key,
                apply_chat_template=args.apply_chat_template,
                apply_chat_template_kwargs=args.apply_chat_template_kwargs,
                seed=args.rollout_seed,
                data_filter=data_filter,
            )
            if self.args.rollout_shuffle:
                self.dataset.shuffle(self.epoch_id)

            self.tokenizer = tokenizer
        else:
            self.dataset = None

        if self.args.system_prompt_path is not None:
            with open(self.args.system_prompt_path, encoding="utf-8") as f:
                self.system_prompt = json.load(f)

        self._domain_key: str = getattr(self.args, "sample_mixer_domain_key", "task_domain")
        self._domain_samples: dict[str, list[Sample]] | None = None
        self._domain_offsets: dict[str, int] = {}
        self._domain_epochs: dict[str, int] = {}
        if self.dataset is not None and getattr(self.args, "sample_mixer_ratios", None) is not None:
            self._init_domain_partitions()

    def _init_domain_partitions(self) -> None:
        ratios = validate_sample_mixer_args(self.args)
        assert ratios is not None and self.dataset is not None
        buckets: dict[str, list[Sample]] = {domain: [] for domain in ratios}
        unexpected: set[str] = set()
        for sample in self.dataset.samples:
            domain = extract_sample_domain(sample, self._domain_key)
            if domain not in buckets:
                unexpected.add(domain)
            else:
                buckets[domain].append(sample)
        if unexpected:
            raise ValueError(
                f"Dataset contains unconfigured domains {sorted(unexpected)} "
                f"(configured --sample-mixer-ratios domains: {sorted(buckets)})"
            )
        empty = [domain for domain, items in buckets.items() if not items]
        if empty:
            raise ValueError(f"Configured --sample-mixer-ratios domains have 0 dataset samples: {empty}")
        self._domain_samples = buckets
        self._domain_offsets = {domain: 0 for domain in buckets}
        self._domain_epochs = {domain: 0 for domain in buckets}
        if self.args.rollout_shuffle:
            for domain in buckets:
                self._shuffle_domain_bucket(domain, epoch=0)

    def _shuffle_domain_bucket(self, domain: str, *, epoch: int) -> None:
        assert self._domain_samples is not None
        rng = random.Random(f"{self.seed}:{domain}:{epoch}")
        rng.shuffle(self._domain_samples[domain])

    def _build_groups(self, prompt_samples: list[Sample], *, epoch_override: int | None = None) -> list[list[Sample]]:
        samples = []
        for prompt_sample in prompt_samples:
            group = []
            epoch = (
                epoch_override
                if epoch_override is not None
                else (self.sample_group_index // len(self.dataset) if self.dataset is not None else None)
            )
            for _ in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                sample.epoch = epoch
                sample = apply_system_prompt(sample, self.system_prompt, self.seed, self.tokenizer)
                self.sample_index += 1
                group.append(sample)
            self.sample_group_index += 1
            samples.append(group)
        return samples

    def get_samples(self, num_samples):
        # TODO further improve code
        if self.dataset is not None:
            if self.sample_offset + num_samples <= len(self.dataset):
                prompt_samples = self.dataset.samples[self.sample_offset : self.sample_offset + num_samples]
                self.sample_offset += num_samples
            else:
                prompt_samples = self.dataset.samples[self.sample_offset :]
                num_samples -= len(prompt_samples)
                self.epoch_id += 1
                if self.args.rollout_shuffle:
                    self.dataset.shuffle(self.epoch_id)
                prompt_samples += self.dataset.samples[:num_samples]
                self.sample_offset = num_samples
        else:
            prompt_samples = [Sample() for _ in range(num_samples)]

        return self._build_groups(prompt_samples)

    def get_samples_for_domain(self, domain: str, num_samples: int = 1) -> list[list[Sample]]:
        if self._domain_samples is None:
            raise RuntimeError("get_samples_for_domain requires --sample-mixer-ratios with a global dataset")
        if domain not in self._domain_samples:
            raise ValueError(f"Unknown sample mixer domain {domain!r}; configured: {sorted(self._domain_samples)}")
        bucket = self._domain_samples[domain]
        remaining = num_samples
        groups: list[list[Sample]] = []
        while remaining > 0:
            offset = self._domain_offsets[domain]
            epoch = self._domain_epochs[domain]
            take = min(remaining, len(bucket) - offset)
            if take > 0:
                chunk = bucket[offset : offset + take]
                self._domain_offsets[domain] = offset + take
                groups.extend(self._build_groups(chunk, epoch_override=epoch))
                remaining -= take
            if self._domain_offsets[domain] >= len(bucket):
                self._domain_epochs[domain] = epoch + 1
                self._domain_offsets[domain] = 0
                if self.args.rollout_shuffle:
                    self._shuffle_domain_bucket(domain, epoch=self._domain_epochs[domain])
        return groups

    def add_samples(self, samples: list[list[Sample]]):
        raise RuntimeError(f"Cannot add samples to {self.__class__.__name__}. This is a read-only data source.")

    def save(self, rollout_id):
        if not self.args.rollout_global_dataset:
            return

        state_dict = {
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": self.metadata,
            "domain_offsets": dict(self._domain_offsets),
            "domain_epochs": dict(self._domain_epochs),
        }
        path = compute_global_dataset_state_path(self.args.save, rollout_id=rollout_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state_dict, path)

    def load(self, rollout_id=None):
        if not self.args.rollout_global_dataset:
            logger.warning("--disable-rollout-global-dataset: the dataset starts where a fresh run's would")
            return

        if self.args.load is None:
            logger.warning("no --load: the dataset starts where a fresh run's would")
            return

        path = compute_global_dataset_state_path(self.args.load, rollout_id=rollout_id)
        if not os.path.exists(path):
            logger.warning(f"no dataset state under {path}: the dataset starts where a fresh run's would")
            return

        logger.info(f"load metadata from {path}")
        logger.info(f"load metadata: {self.metadata}")
        state_dict = torch.load(path)
        self.sample_offset = state_dict.get("sample_offset", 0)
        self.epoch_id = state_dict.get("epoch_id", 0)
        self.sample_group_index = state_dict.get("sample_group_index", 0)
        self.sample_index = state_dict.get("sample_index", 0)
        self.metadata = state_dict.get("metadata", {})

        if self.args.rollout_global_dataset and self.args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)
        if getattr(self, "_domain_samples", None) is not None:
            saved_offsets = state_dict.get("domain_offsets") or {}
            saved_epochs = state_dict.get("domain_epochs") or {}
            for domain in self._domain_samples:
                self._domain_epochs[domain] = int(saved_epochs.get(domain, 0))
                self._domain_offsets[domain] = int(saved_offsets.get(domain, 0)) % len(self._domain_samples[domain])
                if self.args.rollout_shuffle:
                    self._shuffle_domain_bucket(domain, epoch=self._domain_epochs[domain])


class RolloutDataSourceWithBuffer(RolloutDataSource):
    def __init__(self, args):
        super().__init__(args)
        self.buffer = []
        self._domain_buffers: dict[str, list[list[Sample]]] = (
            {domain: [] for domain in self._domain_samples} if self._domain_samples is not None else {}
        )
        if self.args.buffer_filter_path is None:
            self.buffer_filter = pop_first
        else:
            self.buffer_filter = load_function(self.args.buffer_filter_path)

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        """
        Return num_samples samples
        """

        samples = self._get_samples_from_buffer(num_samples)
        num_samples -= len(samples)

        if num_samples == 0:
            return samples

        samples += super().get_samples(num_samples=num_samples)
        return samples

    def _get_samples_from_buffer(self, num_samples: int) -> list[list[Sample]]:
        if len(self.buffer) == 0 or num_samples == 0:
            return []

        samples = self.buffer_filter(self.args, None, self.buffer, num_samples)
        return samples

    def get_samples_for_domain(self, domain: str, num_samples: int = 1) -> list[list[Sample]]:
        domain_buf = self._domain_buffers.get(domain)
        samples: list[list[Sample]] = []
        if domain_buf:
            samples = self.buffer_filter(self.args, None, domain_buf, num_samples)
        remaining = num_samples - len(samples)
        if remaining > 0:
            samples += super().get_samples_for_domain(domain, remaining)
        return samples

    def add_samples(self, samples: list[list[Sample]]):
        """
        Add a sample group to buffer.
        """
        if not samples:
            return
        assert isinstance(samples, list), f"samples must be a list, got {type(samples)}"
        assert isinstance(samples[0], list), f"the elements of samples must be list, got {type(samples[0])}"
        for i in range(0, len(samples)):
            assert (
                len(samples[i]) == self.args.n_samples_per_prompt
            ), f"the length of the elements of samples must be equal to n_samples_per_prompt, got {len(samples[i])} != {self.args.n_samples_per_prompt}"
            group = samples[i]  # type: ignore
            if self._domain_samples is not None:
                domain = extract_sample_domain(group[0], self._domain_key)
                self._domain_buffers[domain].append(group)
            else:
                self.buffer.append(group)

    # TODO remove
    def update_metadata(self, metadata: dict):
        self.metadata.update(metadata)

    # TODO remove
    def get_metadata(self):
        return self.metadata

    def get_buffer_length(self):
        return len(self.buffer) + sum(len(buf) for buf in self._domain_buffers.values())


def pop_first(args, rollout_id, buffer: list[list[Sample]], num_samples: int) -> list[list[Sample]]:
    num_to_pop = min(len(buffer), num_samples)
    samples = buffer[:num_to_pop]
    del buffer[:num_to_pop]
    return samples
