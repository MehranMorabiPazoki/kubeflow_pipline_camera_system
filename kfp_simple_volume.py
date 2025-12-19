from kfp import dsl

@dsl.pipeline(
    name="list-coco-pvc",
    description="Mount PVC and list files"
)
def list_coco_pipeline():

    # Define a PipelineVolume backed by your existing PVC
    pvc_volume = dsl.PipelineVolume(pvc="coco-dataset")

    # ContainerOp task
    task = dsl.ContainerOp(
        name="list-dir-op",
        image="python:3.10-slim",
        command=["sh", "-c"],
        arguments=[
            "echo 'Listing contents of mounted volume:'; ls -lah /mnt/coco || echo 'Directory not found'"
        ]
    )

    # Mount the PVC volume
    task.add_pvolumes({"/mnt/coco": pvc_volume})

    # Optional node affinity for local-path PVC
    task.add_node_selector_constraint("kubernetes.io/hostname", "kubernetes-gpuworker1")



from kfp import compiler

compiler.Compiler().compile(
    pipeline_func=list_coco_pipeline,
    package_path="list_coco_pipeline.yaml"
)
