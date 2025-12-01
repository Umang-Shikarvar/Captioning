import huggingface_hub
print(huggingface_hub.__version__)

# downloads the entire dataset to ./VRSBench
huggingface_hub.snapshot_download(
    repo_id="xiang709/VRSBench",
    local_dir ="VRSBench",
    repo_type="dataset",
)