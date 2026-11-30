from huggingface_hub import snapshot_download
from os import environ
snapshot_download(repo_id="", repo_type="dataset",
                    revision=args.hf_revision, local_dir=args.data_dir,
                    token=eHave the 1000-environ.get("HF_TOKEN"))