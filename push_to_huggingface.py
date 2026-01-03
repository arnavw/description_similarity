import glob
import os

from huggingface_hub import upload_file
from modal import App, Image, Secret, Volume

CHECKPOINT_VOLUME = Volume.from_name("checkpoints", create_if_missing=True)

image = (
    Image.debian_slim()
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --compile-bytecode pydantic==2.7.2 fastapi==0.111.0 huggingface_hub"
    )
)

app = App("push-to-huggingface")


@app.function(
    image=image,
    volumes={"/checkpoints": CHECKPOINT_VOLUME},
    secrets=[Secret.from_name("huggingface-write")],
    timeout=86400,
)
def push_to_huggingface():
    repo_id = "/labeled-triplets-mpnet-fintetune"
    checkpoint_dir = "/checkpoints/triplets-mpnet/hf/"

    files_to_upload = {
        file: os.path.relpath(file, checkpoint_dir)
        for file in glob.glob(f"{checkpoint_dir}**", recursive=True)
        if os.path.isfile(file)
    }

    for local_path, repo_path in files_to_upload.items():
        if repo_path == ".":
            print(f"Skipping invalid path: {local_path}")
            continue
        print(f"Uploading {local_path} to {repo_path}")
        upload_file(path_or_fileobj=local_path, path_in_repo=repo_path, repo_id=repo_id)
