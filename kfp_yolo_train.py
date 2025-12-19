from kfp import dsl
from kubernetes.client import (
    V1Volume,
    V1EmptyDirVolumeSource,
    V1VolumeMount,
)

PVC_NAME = "ultralytics-workspace"
NODE_NAME = "kubernetes-gpuworker1"


@dsl.pipeline(
    name="yolo11l-pose-training",
    description="YOLO11L Pose training with 12Gi /dev/shm (KFP v1)"
)
def yolo_training_pipeline():

    # ===== PVC =====
    workspace_volume = dsl.PipelineVolume(pvc=PVC_NAME)

    # ===== TRAIN STEP =====
    train_task = dsl.ContainerOp(
        name="yolo-train",
        image="nexus-repository.basir.local:12005/yolo-pytorch-training",
        command=["python", "train.py"],
    )

    # Mount PVC
    train_task.add_pvolumes({
        "/workspace": workspace_volume
    })

    # Working directory (KFP v1 way)
    train_task.container.working_dir = "/workspace/yolo"

    # ===== GPU =====
    train_task.set_gpu_limit(1)

    # ===== MEMORY (limits SHM to 12Gi) =====
    train_task.set_memory_request("12Gi")
    train_task.set_memory_limit("12Gi")

    # ===== NODE AFFINITY (local-path PVC) =====
    train_task.add_node_selector_constraint(
        "kubernetes.io/hostname",
        NODE_NAME
    )

    # ===== /dev/shm FIX (KFP v1 CORRECT WAY) =====
    train_task.add_volume(
        V1Volume(
            name="dshm",
            empty_dir=V1EmptyDirVolumeSource(
                medium="Memory"
            )
        )
    )

    train_task.add_volume_mount(
        V1VolumeMount(
            name="dshm",
            mount_path="/dev/shm"
        )
    )


from kfp import compiler

compiler.Compiler().compile(
    pipeline_func=yolo_training_pipeline,
    package_path="yolo_training_pipeline.yaml"
)
