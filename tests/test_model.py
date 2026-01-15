from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from paper_quine import model
from paper_quine.model import DeterministicPaperLM, decode_paper
from paper_quine.verify import main as verify_main
from paper_quine.verify import run_llm_live

REFERENCE_LATEX = Path("src/paper_quine/paper.tex")
EXPECTED_PAPER_DIGEST = (
    Path("src/paper_quine/data/paper.sha256").read_text(encoding="utf-8").strip()
)


def test_decode_matches_reference() -> None:
    decoded = decode_paper()
    expected = REFERENCE_LATEX.read_bytes()
    assert decoded == expected
    assert hashlib.sha256(decoded).hexdigest() == EXPECTED_PAPER_DIGEST


def test_model_rejects_wrong_seed() -> None:
    model = DeterministicPaperLM()
    with pytest.raises(ValueError):
        model.greedy_decode(seed=b"WRONG")


def test_llm_live_runner(tmp_path: Path) -> None:
    output_path = tmp_path / "paper.tex"
    exit_code = run_llm_live(output_path)
    assert exit_code == 0
    assert output_path.read_bytes() == REFERENCE_LATEX.read_bytes()


def test_artifact_rebuilds_tracked_files(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    output_root = tmp_path / "rebuild"
    artifact_script = repo_root / "src/paper_quine/paper.tex"

    subprocess.run(
        [sys.executable, "-B", str(artifact_script), "--output", str(output_root)],
        check=True,
        cwd=repo_root,
    )

    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root)
    for raw_path in tracked.split(b"\x00"):
        if not raw_path:
            continue
        rel_path = raw_path.decode("utf-8")
        expected_path = repo_root / rel_path
        if expected_path.is_symlink():
            expected = subprocess.check_output(
                ["git", "show", f"HEAD:{rel_path}"],
                cwd=repo_root,
            )
        else:
            expected = expected_path.read_bytes()
        actual_path = output_root / rel_path
        assert actual_path.is_file(), rel_path
        assert actual_path.read_bytes() == expected


def test_model_reports_digest() -> None:
    model_instance = DeterministicPaperLM()
    assert model_instance.paper_sha256 == EXPECTED_PAPER_DIGEST
    assert np.allclose(  # noqa: SLF001
        model_instance._output_weight,
        np.eye(model.VOCAB_SIZE, dtype=np.float32),  # noqa: SLF001
    )


def test_cli_main_llm_live(tmp_path: Path) -> None:
    output_path = tmp_path / "paper.tex"
    exit_code = verify_main(["--llm-live", "--output", str(output_path)])
    assert exit_code == 0


def test_cli_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = verify_main([])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Paper quine verification tooling" in captured.out


def test_load_weights_detects_missing_resource(monkeypatch: pytest.MonkeyPatch) -> None:
    original_get_data = model.pkgutil.get_data

    def fake_get_data(package: str, resource: str) -> bytes | None:
        if resource == model._WEIGHTS_RESOURCE:  # noqa: SLF001
            return None
        return original_get_data(package, resource)

    monkeypatch.setattr(model.pkgutil, "get_data", fake_get_data)

    with pytest.raises(model.WeightLoadError):
        model._load_weights()  # noqa: SLF001


def test_load_weights_detects_digest_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    original_loader = model._load_resource  # type: ignore[attr-defined]

    def fake_loader(path: str) -> bytes:
        data = original_loader(path)
        if path == model._WEIGHTS_DIGEST_RESOURCE:  # noqa: SLF001
            return b"deadbeef\n"
        return data

    monkeypatch.setattr(model, "_load_resource", fake_loader)

    with pytest.raises(model.WeightLoadError):
        model._load_weights()  # noqa: SLF001


def test_hidden_state_is_one_hot() -> None:
    lm = DeterministicPaperLM()
    vector = lm._hidden_state(42)  # noqa: SLF001
    assert vector.shape == (model.VOCAB_SIZE,)
    assert np.count_nonzero(vector) == 1
    assert vector[42] == pytest.approx(1.0)
