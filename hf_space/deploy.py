"""One-command uploader to deploy the Gradio demo to Hugging Face Spaces.

Prerequisites:
    1. Create a free Access Token (Write role) at https://huggingface.co/settings/tokens
    2. Authenticate once via EITHER:
         huggingface-cli login
       OR set environment variable:
         $env:HF_TOKEN="hf_..."

Usage:
    python hf_space/deploy.py --repo-id <your-hf-username>/bank-marketing-mlp
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, whoami

ROOT = Path(__file__).resolve().parents[1]

# Minimal set of files needed for the live Gradio Space (zero raw dataset uploaded)
UPLOAD_FILES = [
    ("hf_space/app.py", "app.py"),
    ("hf_space/README.md", "README.md"),
    ("hf_space/requirements.txt", "requirements.txt"),
    ("app/demo.py", "app/demo.py"),
    ("configs/data.yaml", "configs/data.yaml"),
    ("configs/sample_client.json", "configs/sample_client.json"),
    ("configs/unseen_clients.json", "configs/unseen_clients.json"),
    ("models/final_mlp.keras", "models/final_mlp.keras"),
    ("models/preprocessor.joblib", "models/preprocessor.joblib"),
    ("models/threshold.json", "models/threshold.json"),
    ("experiments/evaluation/test/failure_cases.csv", "experiments/evaluation/test/failure_cases.csv"),
    ("src/__init__.py", "src/__init__.py"),
    ("src/data.py", "src/data.py"),
    ("src/predict.py", "src/predict.py"),
]


def deploy_space(repo_id: str, private: bool = False) -> str:
    """Create (if needed) and upload the minimal Gradio app to Hugging Face Spaces."""
    api = HfApi()
    user = whoami()["name"]
    print(f"[*] Authenticated as Hugging Face user: {user}")

    # Verify every required file exists before creating/uploading
    for local_rel, _ in UPLOAD_FILES:
        local_path = ROOT / local_rel
        if not local_path.exists():
            raise FileNotFoundError(f"Missing required Space file: {local_path}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=private,
        exist_ok=True,
    )
    print(f"[*] Space repository ready: https://huggingface.co/spaces/{repo_id}")

    for local_rel, remote_path in UPLOAD_FILES:
        api.upload_file(
            path_or_fileobj=str(ROOT / local_rel),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="space",
            commit_message=f"deploy: upload {remote_path}",
        )
        print(f"    uploaded {remote_path}")

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\n[*] Deployed successfully! Build status & live app: {url}")
    return url


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="e.g. your-username/bank-marketing-mlp")
    ap.add_argument("--private", action="store_true", help="Create a private Space instead of public")
    args = ap.parse_args()
    deploy_space(args.repo_id, private=args.private)


if __name__ == "__main__":
    main()
