from miles.ray.specs import inference, rollout, train
from miles.utils.arguments import parse_args
from miles.utils.workers.serving.utils import override_argv
from miles.utils.workers.types import DeployComponent
from miles.utils.workers.worker_spec import BaseWorkerSpec


def compute_specs(args) -> list[BaseWorkerSpec]:
    selector = DeployComponent(args.deploy_component)
    return [spec for spec in _compute_all_specs(args) if selector.selects(spec.deploy_component)]


def _compute_all_specs(args) -> list[BaseWorkerSpec]:
    external_rollout_only = args.debug_rollout_only and args.rollout_external
    return [
        rollout.spec_rollout_executor(args),
        inference.spec_inference_controller(args),
        *inference.specs_router(args),
        *inference.specs_inference_registration_reporter(args),
        inference.spec_session_server(args),
        *inference.specs_inference_engine(args),
        *(train.specs_trainer_controller(args) if not external_rollout_only else []),
        *(train.specs_trainer(args) if not external_rollout_only else []),
    ]


def compute_specs_from_argv(argv: list[str]) -> list[BaseWorkerSpec]:
    with override_argv(argv):
        return compute_specs(parse_args())
