"""Offline CPU unit tests for GSM-Symbolic multi-architecture evaluation helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.eval.eval_phase2_suite import aggregate_plan_report
from dlm.train.train_codi import evaluate_codi
from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
from dlm.train.train_phase2_colar import evaluate_phase2_colar
from dlm.train.train_phase2_token_mtp import evaluate_phase2_token_mtp
from scripts import eval_gsm_symbolic as egs


class _FakeTok:
    def __init__(self, texts: list[str]):
        self._texts = texts

    def batch_decode(self, pred_ids, skip_special_tokens: bool = True) -> list[str]:
        return [self._texts[int(x[0].item())] for x in pred_ids]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(str(i) for i in ids)


class _FakeLLM:
    config = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=2, hidden_size=16)


class _FakeCodec:
    cfg = SimpleNamespace(chunk_strategy="compute_aware", chunk_local_decode=True, R=5, max_cot_len=64)

    def unstandardize(self, z):
        return z

    def decode_chunk_ids_and_text(self, flat_z, tok):
        n = int(flat_z.shape[0])
        return [[1] for _ in range(n)], ["" for _ in range(n)]


class _FakeModel:
    def __init__(self, texts: list[str], mode: str):
        self.llm = _FakeLLM()
        self.tokenizer = _FakeTok(texts)
        self.codec = _FakeCodec()
        self.codec_tokenizer = self.tokenizer
        self.max_cot_len = 64
        self.R = 5
        self.generate_from_eot = True
        self._mode = mode
        self._cursor = 0

    def eval(self):
        return self

    def train(self):
        return self

    def _next_ids(self, n: int):
        ids = torch.tensor([[self._cursor + i] for i in range(n)], dtype=torch.long)
        n_lat = torch.tensor([[self._cursor + i + 2] for i in range(n)], dtype=torch.long)
        kv = torch.full((n,), 32, dtype=torch.long)
        self._cursor += n
        return ids, n_lat, kv

    def codi_generate(self, questions, max_new_tokens=32):
        return self._next_ids(len(questions))

    def mtp_generate(self, questions, **kwargs):
        return self._next_ids(len(questions))

    def latent_generate(self, questions, **kwargs):
        ids, n_lat, kv = self._next_ids(len(questions))
        if self._mode == "colar":
            return ids, n_lat
        z_seq = torch.zeros((len(questions), 1, 4))
        return ids, n_lat, z_seq, kv


def test_eval_gsm_symbolic_grouping_and_diagnostics(tmp_path: Path):
    f = tmp_path / "test.jsonl"
    raw = [
        {"id": 0, "instance": 0, "original_id": 10, "question": "Q0?", "answer": "#### 5"},
        {"id": 1, "instance": 0, "original_id": 20, "question": "Q1?", "answer": "#### 6"},
        {"id": 0, "instance": 1, "original_id": 10, "question": "Q2?", "answer": "#### 7"},
        {"id": 1, "instance": 1, "original_id": 20, "question": "Q3?", "answer": "#### 8"},
    ]
    f.write_text("\n".join(json.dumps(r) for r in raw) + "\n")
    exs, meta, sha = egs.load_gsm_symbolic_with_meta(local_path=str(f))
    assert len(exs) == 4 and len(sha) == 64

    rows = [
        {"answer_correct": True, "raw_pred": "Answer:5", "extracted": "5"},
        {"answer_correct": True, "raw_pred": "Answer:6", "extracted": "6"},
        {"answer_correct": False, "raw_pred": "", "extracted": ""},
        {"answer_correct": False, "raw_pred": "Answer:bad", "extracted": "bad"},
    ]
    gs = egs.summarize_gsm_symbolic_groups(rows, meta)
    assert gs["per_instance"]["n_groups"] == 2
    assert math.isclose(gs["per_instance"]["mean"], 0.5)
    assert math.isclose(gs["per_instance"]["std_ddof0"], 0.5)
    assert math.isclose(gs["per_instance"]["std_ddof1"], math.sqrt(0.5))
    assert gs["per_template"]["n_groups"] == 2
    assert math.isclose(gs["per_template"]["mean"], 0.5)

    diag = egs.compute_prediction_diagnostics(rows, is_baseline=False)
    assert diag["exact_decimal_parsed"] == 2
    assert diag["empty_gen_count"] == 1
    assert math.isclose(diag["empty_gen_rate"], 0.25)

    base_diag = egs.compute_prediction_diagnostics(
        [{"pred_text": "step\n#### $1,234.50"}, {"pred_text": "   "}],
        is_baseline=True,
    )
    assert base_diag["exact_decimal_parsed"] == 1 and base_diag["empty_gen_count"] == 1

    with pytest.raises(ValueError, match="Row/meta length mismatch"):
        egs.summarize_gsm_symbolic_groups(rows[:2], meta)


def test_detect_model_family_all_architectures(tmp_path: Path):
    def _mk(name: str) -> Path:
        d = tmp_path / name
        d.mkdir()
        return d

    d_codi = _mk("codi")
    torch.save({"cfg": {"recipe": "faithful"}}, d_codi / "codi_final.pt")
    assert egs.detect_model_family(d_codi) == "codi"

    d_colar = _mk("colar")
    torch.save({"cfg": {"system": "colar"}}, d_colar / "colar_final.pt")
    assert egs.detect_model_family(d_colar) == "colar"

    d_mtp = _mk("mtp")
    torch.save({"cfg": {"c": 5}}, d_mtp / "mtp_final.pt")
    assert egs.detect_model_family(d_mtp) == "mtp"

    d_cg = _mk("rb")
    torch.save({"cfg": {"codec_ckpt": "outputs/route_b_codec_s0/codec_final.pt"}}, d_cg / "colar_codec_gen_final.pt")
    assert egs.detect_model_family(d_cg) == "codec_gen"

    d_cot = _mk("cot")
    (d_cot / "ckpt_final").mkdir()
    (d_cot / "metrics.json").write_text(json.dumps({"mode": "cot"}))
    assert egs.detect_model_family(d_cot) == "baseline_cot"

    d_nocot = _mk("nocot")
    (d_nocot / "ckpt_final").mkdir()
    (d_nocot / "metrics.json").write_text(json.dumps({"mode": "no_cot"}))
    assert egs.detect_model_family(d_nocot) == "baseline_nocot"

    with pytest.raises(FileNotFoundError):
        egs.detect_model_family(_mk("empty"))


@pytest.mark.parametrize(
    "fn_name,eval_fn,preds",
    [
        ("codi", evaluate_codi, ["The answer is: 4", "The answer is: 99", "The answer is: 12"]),
        ("colar", evaluate_phase2_colar, ["###Answer:4", "###Answer:99", "###Answer:12"]),
        ("codec_gen", evaluate_codec_colar_gen, ["###Answer:4", "###Answer:99", "###Answer:12"]),
        ("mtp", evaluate_phase2_token_mtp, ["###Answer:4", "###Answer:99", "###Answer:12"]),
    ],
)
def test_evaluators_save_preds_path_parity(tmp_path: Path, fn_name: str, eval_fn, preds: list[str]):
    exs = [
        GSM8KExample(question=f"Q{i}?", steps=[], answer=ans, prompt=f"Question: Q{i}?\nSolution:\n", target=f"#### {ans}")
        for i, ans in enumerate(["4", "7", "12"])
    ]
    out_p = tmp_path / f"{fn_name}.jsonl"
    m_with = eval_fn(_FakeModel(preds, fn_name), exs, batch_size=2, save_preds_path=str(out_p))
    m_without = eval_fn(_FakeModel(preds, fn_name), exs, batch_size=2)
    assert math.isclose(m_with["answer_accuracy"], m_without["answer_accuracy"])
    assert math.isclose(m_with["answer_accuracy"], 2.0 / 3.0)
    rows = [json.loads(ln) for ln in out_p.read_text().splitlines() if ln.strip()]
    assert [r["idx"] for r in rows] == [0, 1, 2]
    assert [r["answer_correct"] for r in rows] == [True, False, True]
    assert [r["n_latent_forward"] for r in rows] == [2, 3, 4]


def test_aggregate_report_and_nullable_cfg_helpers(tmp_path: Path):
    d = tmp_path / "full_p2a_colar_c1_c5_cp6_s0"
    d.mkdir()
    torch.save({"cfg": {"system": "colar_c1", "c": 5, "seed": 0}}, d / "colar_final.pt")
    (d / "metrics_gsm8k.json").write_text(json.dumps({"answer_accuracy": 0.14, "mean_n_latent_forward": 6.0}))
    (d / "metrics_ood.json").write_text(
        json.dumps(
            {
                "svamp": {"answer_accuracy": 0.3},
                "gsm_hard": {"answer_accuracy": 0.1},
                "multiarith": {"answer_accuracy": 0.4},
                "gsm_symbolic": {"answer_accuracy": 0.25},
            }
        )
    )
    rep = aggregate_plan_report(tmp_path)
    assert "GSM-Sym=25.00%" in rep
    assert egs._resolve_max_q_len({"max_q_len": None}) == 512
    assert egs._resolve_max_q_len({"max_q_len": 128}) == 128
    assert egs._resolve_max_lat_fwd({"max_n_latent_forward": None}, default_r=1) == 160
