from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from huggingface_hub import snapshot_download
from rag.embedding import MODEL_NAME


ROOT = Path(__file__).resolve().parent.parent

TARGET = ROOT / "artifacts" / "embedding_model"


def validate_model(directory):

    assert directory.is_dir()

    assert (directory / "modules.json").is_file()
    assert (directory / "config.json").is_file()

    assert any(
        (directory / name).is_file()
        for name in [
            "model.safetensors",
            "pytorch_model.bin"
        ]
    )

    assert not any(
        path.is_symlink()
        for path in directory.rglob("*")
    ), "Model export contains symbolic links"


def export_model():

    if TARGET.exists():

        validate_model(TARGET)

        print("Existing model export is valid")
        print("Target:", TARGET)
        return

    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_NAME,
            local_files_only=True
        )
    )

    TARGET.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with TemporaryDirectory(
        dir=TARGET.parent
    ) as temporary:

        staged = Path(temporary) / "model"

        shutil.copytree(
            snapshot,
            staged,
            symlinks=False
        )

        validate_model(staged)

        staged.rename(TARGET)

    size = sum(
        path.stat().st_size
        for path in TARGET.rglob("*")
        if path.is_file()
    )

    print("Model:", MODEL_NAME)
    print("Target:", TARGET)
    print("Size:", round(size / 1024 / 1024, 2), "MB")
    print("Symbolic links: NONE")
    print("===== EMBEDDING EXPORT SUCCESS =====")


if __name__ == "__main__":

    export_model()
