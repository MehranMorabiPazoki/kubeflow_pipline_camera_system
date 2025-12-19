from kfp import dsl
from kubernetes.client import (
    V1Volume,
    V1EmptyDirVolumeSource,
    V1VolumeMount,
)

PVC_NAME = "mmaction-workspace"
DATASET_PVC = "action-recognition-dataset"
NODE_NAME = "kubernetes-gpuworker1"
IMAGE = "nexus-repository.basir.local:12004/kubeflownotebookswg/codeserver_mmlab:v1.9.2"

def add_shm(task, size="12Gi"):
    """Attach /dev/shm with explicit memory size"""
    task.add_volume(
        V1Volume(
            name="dshm",
            empty_dir=V1EmptyDirVolumeSource(
                medium="Memory",
                size_limit=size
            )
        )
    )
    task.add_volume_mount(
        V1VolumeMount(
            name="dshm",
            mount_path="/dev/shm"
        )
    )



def base_step(name,image, command):
    """Common container template"""
    op = dsl.ContainerOp(
        name=name,
        image=image,
        command=command,
    )
    op.execution_options.caching_strategy.max_cache_staleness = "P0D"
    # PVC
    op.add_pvolumes({
        "/workspace": dsl.PipelineVolume(pvc=PVC_NAME),
        "/workspace/action-recognition-dataset": dsl.PipelineVolume(pvc=DATASET_PVC)
    })

    op.add_pvolumes({
       
    })

    # Working directory
    op.container.working_dir = "/workspace/mmlab/mmaction2"

    # Node (important for local-path PVCs)
    op.add_node_selector_constraint(
        "kubernetes.io/hostname",
        NODE_NAME
    )

    return op


@dsl.pipeline(
    name="mmaction-full-pipeline",
    description="ETL → Training → Validation (Kubeflow v1)"
)
def mmaction_pipeline():
    # =======================
    # 1️⃣ Dwonload data from DataWarehouse (Dummy)
    # =======================
    dw_getdata = base_step(
        name="get_rawdata_from_DataWarehouse",
        image="python:3.10-slim",
        command=["bash", "-c", "echo 'Downloading  rawdata from D...' && sleep 5"]
    )
    # =======================
    # 1️⃣ EXTRACT (Dummy)
    # =======================
    extract = base_step(
        name="get_data_from_DataWarehouse",
        image="python:3.10-slim",
        command=["bash", "-c", "echo 'Extracting data...' && sleep 5"]
    )
    extract.after(dw_getdata)
    # =======================
    # 2️⃣ TRANSFORM (Dummy)
    # =======================
    transform = base_step(
        name="transform-data",
        image="python:3.10-slim",
        command=["bash", "-c", "echo 'Transforming data...' && sleep 5"]
    )
    transform.after(extract)

    # =======================
    # 3️⃣ LOAD (Dummy)
    # =======================
    load = base_step(
        name="load-data",
        image="python:3.10-slim",
        command=["bash", "-c", "echo 'Loading data...' && sleep 5"]
    )
    load.after(transform)

    # =======================
    # 4️⃣ TRAIN
    # =======================
    train = base_step(
        name="mmaction-train",
        image=IMAGE,
        command=[
            "bash",
            "-c",
            "pip install einops && python tools/train.py ./mmaction/configs/skeleton/posec3d/slowonly_r50_u48_240e_basir11_laser_xsub_limb_custom.py"
        ],
    )
    
    train.after(load)

    # GPU + Memory
    train.set_gpu_limit(1)
    train.set_memory_request("12Gi")
    train.set_memory_limit("12Gi")

    add_shm(train,size="12Gi")

    # =======================
    # 5️⃣ VALIDATION
    # =======================
    validate = base_step(
        name="mmaction-validate",
        image=IMAGE,
        command=[
            "bash",
            "-c",
            "pip install einops && python tools/test.py ./mmaction/configs/skeleton/posec3d/slowonly_r50_u48_240e_basir11_laser_xsub_limb_custom.py     ./work_dirs/slowonly_r50_u48_240e_basir11_laser_xsub_limb_custom/best_acc_top1_epoch_6.pth"
        ],
    )
    
    
    validate.after(train)
    validate.set_gpu_limit(1)
    validate.set_memory_request("12Gi")
    validate.set_memory_limit("12Gi")
    add_shm(validate,size="12Gi")


from kfp import compiler

compiler.Compiler().compile(
    pipeline_func=mmaction_pipeline,
    package_path="mmaction_training_fullpipeline.yaml"
)
