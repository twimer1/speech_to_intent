import pytest
from pathlib import Path

from speech_to_intent.training.train import (
    NUM_EPOCHS,
    RANDOM_SEED,
    find_latest_checkpoint,
    parse_args,
    resolve_resume_from,
)
from speech_to_intent.training.train import (
    NUM_EPOCHS,
    RANDOM_SEED,
    parse_args,
)


def test_parse_args_uses_default_epoch_count():
    args = parse_args([])

    assert args.epochs == NUM_EPOCHS


def test_parse_args_resume_defaults_to_false():
    args = parse_args([])

    assert args.resume is False


def test_parse_args_accepts_epoch_count():
    args = parse_args(
        [
            "--epochs",
            "12",
        ]
    )

    assert args.epochs == 12


def test_parse_args_accepts_resume_flag():
    args = parse_args(
        [
            "--resume",
        ]
    )

    assert args.resume is True


def test_parse_args_accepts_epochs_and_resume():
    args = parse_args(
        [
            "--epochs",
            "10",
            "--resume",
        ]
    )

    assert args.epochs == 10
    assert args.resume is True


def test_parse_args_rejects_noninteger_epoch_count():
    with pytest.raises(
        SystemExit,
    ):
        parse_args(
            [
                "--epochs",
                "abc",
            ]
        )


def test_parse_args_rejects_unknown_argument():
    with pytest.raises(
        SystemExit,
    ):
        parse_args(
            [
                "--unknown",
            ]
        )

def test_parse_args_uses_default_seed():
    args = parse_args([])

    assert args.seed == RANDOM_SEED


def test_parse_args_accepts_seed():
    args = parse_args(
        [
            "--seed",
            "54321",
        ]
    )

    assert args.seed == 54321


def test_parse_args_accepts_epochs_resume_and_seed():
    args = parse_args(
        [
            "--epochs",
            "10",
            "--resume",
            "--seed",
            "777",
        ]
    )

    assert args.epochs == 10
    assert args.resume is True
    assert args.seed == 777


def test_parse_args_rejects_noninteger_seed():
    with pytest.raises(
        SystemExit,
    ):
        parse_args(
            [
                "--seed",
                "abc",
            ]
        )


def test_parse_args_accepts_resume_from():
    args = parse_args(
        [
            "--resume-from",
            "models/runs/run_001",
        ]
    )

    assert args.resume is False
    assert args.resume_from == "models/runs/run_001"


def test_parse_args_rejects_resume_and_resume_from_together():
    with pytest.raises(
        SystemExit,
    ):
        parse_args(
            [
                "--resume",
                "--resume-from",
                "models/runs/run_001",
            ]
        )


def test_resolve_resume_from_checkpoint_file(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )
    repository_root.mkdir()

    checkpoint_path = (
        repository_root
        / "models"
        / "runs"
        / "run_001"
        / "checkpoints"
        / "best.pt"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
    )
    checkpoint_path.write_bytes(
        b"checkpoint"
    )

    resolved = resolve_resume_from(
        resume_from=checkpoint_path,
        repository_root=repository_root,
    )

    assert resolved == checkpoint_path.resolve()


def test_resolve_resume_from_run_directory(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )
    repository_root.mkdir()

    run_directory = (
        repository_root
        / "models"
        / "runs"
        / "run_001"
    )

    checkpoint_path = (
        run_directory
        / "checkpoints"
        / "latest.pt"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
    )
    checkpoint_path.write_bytes(
        b"checkpoint"
    )

    resolved = resolve_resume_from(
        resume_from=run_directory,
        repository_root=repository_root,
    )

    assert resolved == checkpoint_path.resolve()


def test_resolve_resume_from_checkpoints_directory(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )
    repository_root.mkdir()

    checkpoints_directory = (
        repository_root
        / "models"
        / "runs"
        / "run_001"
        / "checkpoints"
    )

    checkpoints_directory.mkdir(
        parents=True,
    )

    checkpoint_path = (
        checkpoints_directory
        / "latest.pt"
    )

    checkpoint_path.write_bytes(
        b"checkpoint"
    )

    resolved = resolve_resume_from(
        resume_from=checkpoints_directory,
        repository_root=repository_root,
    )

    assert resolved == checkpoint_path.resolve()


def test_resolve_resume_from_relative_path(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )
    repository_root.mkdir()

    checkpoint_path = (
        repository_root
        / "models"
        / "runs"
        / "run_001"
        / "checkpoints"
        / "latest.pt"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
    )
    checkpoint_path.write_bytes(
        b"checkpoint"
    )

    resolved = resolve_resume_from(
        resume_from=(
            "models/runs/run_001"
        ),
        repository_root=repository_root,
    )

    assert resolved == checkpoint_path.resolve()


def test_resolve_resume_from_rejects_invalid_path(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )
    repository_root.mkdir()

    with pytest.raises(
        FileNotFoundError,
        match="Could not resolve resume checkpoint",
    ):
        resolve_resume_from(
            resume_from=(
                "models/runs/missing"
            ),
            repository_root=repository_root,
        )


def test_find_latest_checkpoint_returns_newest_valid_run(
    tmp_path: Path,
):
    runs_root = (
        tmp_path / "runs"
    )
    runs_root.mkdir()

    older = (
        runs_root
        / "2026-09-17_120000_000001"
        / "checkpoints"
    )
    newer = (
        runs_root
        / "2026-09-17_130000_000001"
        / "checkpoints"
    )

    older.mkdir(
        parents=True,
    )
    newer.mkdir(
        parents=True,
    )

    older_checkpoint = (
        older / "latest.pt"
    )
    newer_checkpoint = (
        newer / "latest.pt"
    )

    older_checkpoint.write_bytes(
        b"older"
    )
    newer_checkpoint.write_bytes(
        b"newer"
    )

    result = find_latest_checkpoint(
        runs_root
    )

    assert result == newer_checkpoint


def test_find_latest_checkpoint_skips_run_without_checkpoint(
    tmp_path: Path,
):
    runs_root = (
        tmp_path / "runs"
    )
    runs_root.mkdir()

    valid_run = (
        runs_root
        / "2026-09-17_120000_000001"
        / "checkpoints"
    )
    valid_run.mkdir(
        parents=True,
    )

    valid_checkpoint = (
        valid_run / "latest.pt"
    )
    valid_checkpoint.write_bytes(
        b"checkpoint"
    )

    (
        runs_root
        / "2026-09-17_130000_000001"
    ).mkdir()

    result = find_latest_checkpoint(
        runs_root
    )

    assert result == valid_checkpoint


def test_find_latest_checkpoint_rejects_missing_runs_directory(
    tmp_path: Path,
):
    with pytest.raises(
        FileNotFoundError,
        match="Runs directory does not exist",
    ):
        find_latest_checkpoint(
            tmp_path / "missing"
        )