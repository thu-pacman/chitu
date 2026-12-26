"""Unit tests for sampler.py covering mtp_size=1/3 with topk/topp/temperature, frequency penalty, and grammar."""

from concurrent.futures import Future

import pytest
import torch
import numpy as np

from chitu.sampling.sampler import (
    Sampler,
    DraftBatch,
    TaskSampleState,
    AppendTokenOps,
    FrequencyPenaltyOps,
    TOKEN_BLOCK_SIZE,
)
from chitu.task import Task, SampleParams, PackedTasks, PackedTasksResult
from chitu.ops.sampling import apply_bitmask
from chitu.global_vars import get_global_args

# ---- helpers ----


def _make_done_future(result):
    fut = Future()
    fut.set_result(result)
    return fut


def _make_task(sample_params, grammar=None, num_new_tokens=0, prompt_len=0):
    """Create a minimal Task with controlled sample_params and grammar."""
    task = Task.__new__(Task)
    task.sample_params = sample_params
    task.grammar_params = object() if grammar is not None else None
    task.grammar_future = _make_done_future(grammar) if grammar is not None else None
    task._test_standard_tokens = None
    task._test_flag = False
    task.has_output = lambda: True
    task.num_new_tokens = num_new_tokens
    task.task_type = 1
    task.task_id = f"test_{id(task)}"
    task.prompt_len = prompt_len
    task.prefix_tokens = [0] * prompt_len
    task.next_tokens = []
    task.req = None
    return task


def _make_sample_params(temperature=0.8, top_p=0.9, top_k=50, frequency_penalty=0.0):
    return SampleParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        frequency_penalty=frequency_penalty,
    )


def _make_packed_tasks(tasks):
    pt = PackedTasks.__new__(PackedTasks)
    pt.tasks = tasks
    pt.output_tasks = [t for t in tasks if t.has_output()]
    pt.return_logprobs = False
    pt._test_flag = any(t._test_flag for t in tasks)
    pt.task_type = tasks[0].task_type
    pt.num_tasks = len(tasks)
    pt.generated_result = None
    pt.generated_result_device = None
    return pt


def _setup_draft_sampling_params(sampler, bs, temperature=1.0, top_k=50, top_p=0.9):
    """Set draft sampling params so _verify_mtp_mixed can compute p'."""
    device = torch.device("cpu")
    sampler.draft_temperatures = torch.full(
        (bs,), temperature, dtype=torch.float32, device=device
    )
    sampler.draft_top_ks = torch.full((bs,), top_k, dtype=torch.int32, device=device)
    sampler.draft_top_ps = torch.full((bs,), top_p, dtype=torch.float32, device=device)
    sampler.max_top_k_samples = top_k


def _sparse_from_full(full, K=50):
    """Convert a full-vocab (bs, n_drafts, V) proposal tensor to a sparse
    (probs, token_ids) pair by keeping the top-K values per row."""
    bs, n_drafts, V = full.shape
    probs = torch.zeros(bs, n_drafts, K)
    token_ids = torch.zeros(bs, n_drafts, K, dtype=torch.int64)
    for b in range(bs):
        for d in range(n_drafts):
            vals, idxs = torch.topk(full[b, d], k=K)
            probs[b, d] = vals
            token_ids[b, d] = idxs
    return probs, token_ids


# ---- fixtures ----


@pytest.fixture(autouse=True)
def _set_mtp_size(monkeypatch, global_args):
    """Reset mtp_size to 1 for each test; individual tests override as needed."""
    # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
    monkeypatch.setitem(get_global_args().infer, "mtp_size", 1)


@pytest.fixture(autouse=True)
def _patch_tokenizer_info(monkeypatch, global_args):
    """Patch tokenizer info with mock so sampler can access required fields."""
    import chitu.sampling.sampler as sm

    V = global_args.models.vocab_size
    MockInfo = type("MockInfo", (), {"vocab_size": V})
    monkeypatch.setattr(sm, "get_tokenizer_info", lambda: MockInfo)


@pytest.fixture
def sampler():
    return Sampler()


# ========================================================
#  mtp_size=1 — top-k / top-p / temperature
# ========================================================


class TestMTP1Sampling:
    def test_argmax_temperature_zero(self, sampler):
        sampler.mtp_size = 1
        logits = torch.tensor([[1.0, 2.0, 0.5], [0.1, 0.2, 3.0]], dtype=torch.float32)
        tasks = [
            _make_task(_make_sample_params(temperature=0, top_k=1, top_p=1.0)),
            _make_task(_make_sample_params(temperature=0, top_k=1, top_p=1.0)),
        ]
        pt = _make_packed_tasks(tasks)
        result = sampler.sample(logits, pt)
        assert result.tokens[0, 0].item() == 1
        assert result.tokens[1, 0].item() == 2

    def test_topk_sampling(self, sampler):
        sampler.mtp_size = 1
        logits = torch.tensor([[10.0, 2.0, 0.5]], dtype=torch.float32)
        tasks = [_make_task(_make_sample_params(temperature=0, top_k=2, top_p=1.0))]
        pt = _make_packed_tasks(tasks)
        result = sampler.sample(logits, pt)
        assert result.tokens[0, 0].item() == 0

    def test_topp_sampling(self, sampler, global_args):
        sampler.mtp_size = 1
        torch.manual_seed(42)
        V = global_args.models.vocab_size
        logits = torch.randn(1, V, dtype=torch.float32)
        logits[0, 0] = 100.0
        tasks = [_make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.1))]
        pt = _make_packed_tasks(tasks)
        result = sampler.sample(logits, pt)
        assert result.tokens[0, 0].item() == 0


# ========================================================
#  mtp_size=1 — frequency penalty
# ========================================================


class TestMTP1FrequencyPenalty:
    def test_frequency_penalty_skips_when_empty(self, sampler):
        sampler.mtp_size = 1
        state = TaskSampleState(
            task=_make_task(_make_sample_params(frequency_penalty=0.5)),
            sample_params=_make_sample_params(frequency_penalty=0.5),
            enable_frequency_penalty=True,
            output_len=0,
        )
        logits = torch.tensor([[3.0, 5.0]], dtype=torch.float32)
        ops = FrequencyPenaltyOps(logits)
        state.apply_frequency_penalty(0, ops, output_len=0)
        assert ops.indices == []

    def test_frequency_penalty_with_tokens(self, sampler):
        sampler.mtp_size = 1
        state = TaskSampleState(
            task=_make_task(_make_sample_params(frequency_penalty=0.5)),
            sample_params=_make_sample_params(frequency_penalty=0.5),
            enable_frequency_penalty=True,
            output_len=2,
        )
        state.token_blocks = [
            torch.tensor([5, 8] + [0] * (TOKEN_BLOCK_SIZE - 2), dtype=torch.int64)
        ]
        logits = torch.full((1, 128), 3.0, dtype=torch.float32)
        ref = logits.clone()
        ops = FrequencyPenaltyOps(logits)
        state.apply_frequency_penalty(0, ops)
        ops.execute()
        assert logits[0, 8].item() == pytest.approx(ref[0, 8].item() - 0.5)
        assert logits[0, 5].item() == pytest.approx(ref[0, 5].item() - 0.5)


# ========================================================
#  mtp_size=1 — grammar constraint
# ========================================================


class TestMTP1Grammar:
    def test_grammar_constrains_logits(self, sampler, global_args):
        sampler.mtp_size = 1
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        compiler = GrammarCompiler(tok_info)
        tag = StructuralTag(format=ConstStringFormat(value="42"))
        grammar = compiler.compile_grammar(Grammar.from_structural_tag(tag))

        logits = torch.full((1, V), 10.0, dtype=torch.float32)
        logits[0, 0] = 100.0
        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
        )
        pt = _make_packed_tasks([task])
        result = sampler.sample(logits, pt)
        assert result.tokens.shape == (1, 1)
        assert (
            result.tokens[0, 0].item() != 0
        ), "grammar should have prevented token 0 from being selected"


# ========================================================
#  mtp_size=3 — frequency penalty
# ========================================================


class TestMTP3FrequencyPenalty:
    def test_per_position_effective_len(self, sampler):
        sampler.mtp_size = 3
        state = TaskSampleState(
            task=_make_task(_make_sample_params(frequency_penalty=0.5)),
            sample_params=_make_sample_params(frequency_penalty=0.5),
            enable_frequency_penalty=True,
            output_len=10,
        )
        state.token_blocks = [
            torch.tensor(list(range(TOKEN_BLOCK_SIZE)), dtype=torch.int64)
        ]
        logits = torch.full((1, 128), 3.0, dtype=torch.float32)
        ops = FrequencyPenaltyOps(logits)
        state.apply_frequency_penalty(0, ops, output_len=10)
        ops.execute()
        assert logits[0, 0].item() == pytest.approx(2.5)
        assert logits[0, 9].item() == pytest.approx(2.5)
        assert logits[0, 10].item() == pytest.approx(3.0)

    def test_per_depth_different_effective_len(self, sampler):
        sampler.mtp_size = 3
        state = TaskSampleState(
            task=_make_task(_make_sample_params(frequency_penalty=0.5)),
            sample_params=_make_sample_params(frequency_penalty=0.5),
            enable_frequency_penalty=True,
            output_len=10,
        )
        state.token_blocks = [
            torch.tensor(list(range(TOKEN_BLOCK_SIZE)), dtype=torch.int64)
        ]
        logits = torch.full((1, 128), 1.0, dtype=torch.float32)

        ops0 = FrequencyPenaltyOps(logits)
        state.apply_frequency_penalty(0, ops0, output_len=10)
        ops0.execute()
        assert logits[0, 0].item() == pytest.approx(0.5)
        assert logits[0, 10].item() == pytest.approx(1.0)

        logits2 = torch.full((1, 128), 1.0, dtype=torch.float32)
        ops1 = FrequencyPenaltyOps(logits2)
        state.apply_frequency_penalty(0, ops1, output_len=11)
        ops1.execute()
        assert logits2[0, 10].item() == pytest.approx(0.5)
        assert logits2[0, 11].item() == pytest.approx(1.0)


# ========================================================
#  mtp_size=3 — grammar constraint
# ========================================================


class TestMTP3Grammar:
    def test_traverse_draft_tree_mask_shape(self, sampler, global_args):
        """traverse_draft_tree fills all depth rows; depth-0 constrained by grammar."""
        sampler.mtp_size = 3
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        compiler = GrammarCompiler(tok_info)
        tag = StructuralTag(format=ConstStringFormat(value="42"))
        grammar = compiler.compile_grammar(Grammar.from_structural_tag(tag))

        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
        )
        state = TaskSampleState.from_task(task)
        state.token_blocks = [torch.zeros(TOKEN_BLOCK_SIZE, dtype=torch.int64)]

        draft_tokens_list = [[50, 60]]
        logits = torch.full((1, 3, V), 10.0, dtype=torch.float32)
        logits[0, 0, 42] = 15.0
        logits_flat = logits.view(3, -1).clone()

        sampler._apply_grammar_bitmask(logits_flat, [state], 3, draft_tokens_list)

        assert not torch.isfinite(logits_flat[0, 0]).item(), "token 0 should be masked"
        assert torch.isfinite(logits_flat[0, 42]).item(), "token 42 should be allowed"
        assert not torch.isfinite(
            logits_flat[0, 43]
        ).item(), "token 43 should be masked"
        assert torch.argmax(logits_flat[0]).item() == 42

    def test_traverse_draft_tree_does_not_touch_matcher(self, sampler, global_args):
        sampler.mtp_size = 3
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        compiler = GrammarCompiler(tok_info)
        tag = StructuralTag(format=ConstStringFormat(value="42"))
        grammar = compiler.compile_grammar(Grammar.from_structural_tag(tag))

        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
        )
        state = TaskSampleState.from_task(task)
        state.token_blocks = [torch.zeros(TOKEN_BLOCK_SIZE, dtype=torch.int64)]

        draft_tokens_list = [[50, 60]]
        logits = torch.full((1, 3, V), 10.0, dtype=torch.float32)
        logits_flat = logits.view(3, -1).clone()

        sampler._apply_grammar_bitmask(logits_flat, [state], 3, draft_tokens_list)

        assert not state.matcher.is_terminated(), "matcher should not be terminated"
        assert torch.isfinite(logits_flat[0, 42]).item(), "token 42 should be finite"
        assert not torch.isfinite(logits_flat[0, 0]).item(), "token 0 should be -inf"

    def test_unfilled_draft_tree_rows_are_not_applied(self, sampler, global_args):
        """Only the rows traverse_draft_tree actually filled may be applied.

        A draft token the grammar rejects is written as an all-zero row and
        every row below it keeps allocate_token_bitmask()'s allow-all
        initialiser. Applying those rows would sample those depths with no
        grammar constraint at all (allow-all) or from an all -inf row (token 0
        on the greedy path, NaN on the mixed one).
        """
        sampler.mtp_size = 3
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        compiler = GrammarCompiler(tok_info)
        grammar = compiler.compile_grammar(
            Grammar.from_structural_tag(
                StructuralTag(format=ConstStringFormat(value="42"))
            )
        )
        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
        )
        state = TaskSampleState.from_task(task)
        state.token_blocks = [torch.zeros(TOKEN_BLOCK_SIZE, dtype=torch.int64)]

        # draft [4, 60]: "4" is accepted, "60" is rejected -> rows 0/1 carry a
        # real mask, row 2 (below the rejected node) is left allow-all
        logits_flat = torch.full((3, V), 10.0, dtype=torch.float32)
        sampler._apply_grammar_bitmask(logits_flat, [state], 3, [[4, 60]])
        assert not torch.isfinite(logits_flat[0, 0]).item(), "row 0 must be masked"
        assert torch.isfinite(logits_flat[0, 4]).item(), "row 0 allows '4'"
        assert not torch.isfinite(logits_flat[1, 0]).item(), "row 1 must be masked"
        assert torch.isfinite(logits_flat[1, 2]).item(), "row 1 allows '2'"
        assert torch.isfinite(
            logits_flat[2]
        ).all(), "row 2 was never filled by traverse_draft_tree and must not be applied"

        # draft [60, 4]: the first draft node is rejected -> only row 0 is filled
        logits_flat = torch.full((3, V), 10.0, dtype=torch.float32)
        sampler._apply_grammar_bitmask(logits_flat, [state], 3, [[60, 4]])
        assert not torch.isfinite(logits_flat[0, 0]).item(), "row 0 must be masked"
        assert torch.isfinite(logits_flat[0, 4]).item(), "row 0 allows '4'"
        assert torch.isfinite(
            logits_flat[1]
        ).all(), "row 1 is the rejected node's empty row and must not be applied"
        assert torch.isfinite(
            logits_flat[2]
        ).all(), "row 2 was never filled by traverse_draft_tree and must not be applied"


# ========================================================
#  update_results
# ========================================================


class TestUpdateResults:
    def test_update_results_updates_state(self, sampler):
        sampler.mtp_size = 1
        task = _make_task(_make_sample_params())
        state = TaskSampleState.from_task(task)
        state.token_blocks = [torch.zeros(TOKEN_BLOCK_SIZE, dtype=torch.int64)]
        sampler.states[task.task_id] = state

        tokens = torch.tensor([[42]])
        result = PackedTasksResult(tokens=tokens, accept_indices=None, synced=True)
        pt = _make_packed_tasks([task])
        pt.generated_result = result
        sampler.update_results(pt)

        assert state.output_len == 1
        assert state.token_blocks[0][0].item() == 42


# ========================================================
#  TaskSampleState
# ========================================================


class TestTaskSampleState:
    def test_from_task_no_grammar(self):
        task = _make_task(
            _make_sample_params(frequency_penalty=0.0),
            num_new_tokens=5,
            prompt_len=0,
        )
        task.prefix_tokens = [1, 2, 3, 4, 5]
        state = TaskSampleState.from_task(task)
        assert state.matcher is None
        assert state.output_len == 5
        assert not state.enable_frequency_penalty

    def test_from_task_with_frequency_penalty(self):
        task = _make_task(
            _make_sample_params(frequency_penalty=0.8),
            num_new_tokens=3,
            prompt_len=2,
        )
        task.prefix_tokens = [0, 0, 10, 20, 30]
        state = TaskSampleState.from_task(task)
        assert state.enable_frequency_penalty
        assert state.output_len == 3
        assert len(state.token_blocks) == 1

    def test_from_task_replays_output_tokens_without_prompt(self, sampler, global_args):
        """A metadata-rebuilt Decode task carries no prompt tokens.

        Every Decode metadata config ships include_tokens=False, so on the
        rank that samples such a task prefix_tokens holds only the output
        generated so far (see the first-token update_response_sync in
        PDScheduler). Slicing at prompt_len drops them and leaves the
        matcher at the grammar initial state -- i.e. no constraint at all.
        """
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        sampler.mtp_size = 1
        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        grammar = GrammarCompiler(tok_info).compile_grammar(
            Grammar.from_structural_tag(
                StructuralTag(format=ConstStringFormat(value="42"))
            )
        )

        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
            prompt_len=128,
        )
        task.prefix_tokens = [4]  # "4" already sampled; prompt never shipped

        state = TaskSampleState.from_task(task)
        assert state.output_len == 1, "the output tokens must be replayed"

        logits = torch.full((1, V), 10.0, dtype=torch.float32)
        logits[0, 4] = 100.0  # unconstrained argmax, legal only at the start
        result = sampler.sample(logits, _make_packed_tasks([task]))
        assert result.tokens[0, 0].item() == 2, (
            "after '4' the grammar only allows '2'; picking 4 means the "
            "matcher was left at the initial state"
        )

    def test_from_task_does_not_replay_prompt_tokens(self, sampler, global_args):
        """When the prompt is present, only the part after prompt_len replays."""
        from xgrammar import Grammar, GrammarCompiler, TokenizerInfo, StructuralTag
        from xgrammar.structural_tag import ConstStringFormat

        sampler.mtp_size = 1
        V = global_args.models.vocab_size
        tok_info = TokenizerInfo([str(i) for i in range(V)], stop_token_ids=V - 1)
        grammar = GrammarCompiler(tok_info).compile_grammar(
            Grammar.from_structural_tag(
                StructuralTag(format=ConstStringFormat(value="42"))
            )
        )

        task = _make_task(
            _make_sample_params(temperature=0, top_k=1, top_p=1.0),
            grammar=grammar,
            prompt_len=128,
        )
        task.prefix_tokens = [4] * 128  # prompt only, nothing generated yet

        state = TaskSampleState.from_task(task)
        assert state.output_len == 0

        logits = torch.full((1, V), 10.0, dtype=torch.float32)
        logits[0, 2] = 100.0
        result = sampler.sample(logits, _make_packed_tasks([task]))
        assert (
            result.tokens[0, 0].item() == 4
        ), "prompt tokens must never be replayed into the matcher"

    def test_append_tokens_extends_blocks(self):
        task = _make_task(_make_sample_params())
        task.prefix_tokens = []
        task.prompt_len = 0
        state = TaskSampleState.from_task(task)
        state.token_blocks = [torch.zeros(TOKEN_BLOCK_SIZE, dtype=torch.int64)]

        tokens = [10, 20, 30]
        ops = AppendTokenOps()
        state.append_tokens(ops, tokens)
        ops.execute()

        assert state.token_blocks[0][0].item() == 10
        assert state.token_blocks[0][1].item() == 20
        assert state.token_blocks[0][2].item() == 30

    @pytest.mark.parametrize("num_blocks", [1, 2, 3])
    def test_from_task_rebuilds_full_blocks_for_block_aligned_output(
        self, global_args, monkeypatch, num_blocks
    ):
        """Rebuilding the state of a task whose output length is a multiple of
        TOKEN_BLOCK_SIZE (e.g. after a KV-cache eviction) must still produce
        blocks of exactly TOKEN_BLOCK_SIZE tokens, so that the penalty counts
        each output token once and later appends land in the right block."""
        monkeypatch.setattr("chitu.sampling.sampler.get_op_device", lambda: "cpu")
        num_tokens = num_blocks * TOKEN_BLOCK_SIZE
        vocab_size = num_tokens + 2
        task = _make_task(_make_sample_params(frequency_penalty=1.0), prompt_len=0)
        task.prefix_tokens = list(range(1, num_tokens + 1))

        state = TaskSampleState.from_task(task)
        assert state.output_len == num_tokens
        assert [len(b) for b in state.token_blocks] == [TOKEN_BLOCK_SIZE] * num_blocks

        logits = torch.zeros(1, vocab_size)
        ops = FrequencyPenaltyOps(logits=logits)
        state.apply_frequency_penalty(0, ops)
        ops.execute()
        expected = torch.zeros(vocab_size)
        expected[1 : num_tokens + 1] = -1.0
        torch.testing.assert_close(logits[0], expected)

        # The next output token starts a new block instead of overwriting
        # (or being hidden behind) padding of the rebuilt blocks.
        ops = AppendTokenOps()
        state.append_tokens(ops, [num_tokens + 1])
        ops.execute()
        state.output_len += 1
        assert len(state.token_blocks) == num_blocks + 1

        logits = torch.zeros(1, vocab_size)
        ops = FrequencyPenaltyOps(logits=logits)
        state.apply_frequency_penalty(0, ops)
        ops.execute()
        expected[num_tokens + 1] = -1.0
        torch.testing.assert_close(logits[0], expected)


# ========================================================
#  PackedTasksResult
# ========================================================


class TestPackedTasksResult:
    def test_accepted_tokens_no_draft(self):
        tokens = torch.tensor([[42], [7], [99]])
        result = PackedTasksResult(tokens=tokens, accept_indices=None, synced=True)
        assert result.accepted_tokens == [[42], [7], [99]]

    def test_accepted_tokens_with_draft(self):
        tokens = torch.tensor([[10, 20, 30], [1, 2, 3]])
        accept_indices = torch.tensor([1, 0])
        result = PackedTasksResult(
            tokens=tokens, accept_indices=accept_indices, synced=True
        )
        assert result.accepted_tokens == [[10, 20], [1]]


# ========================================================
#  compute_mtp_acceptance — pure-function unit tests
# ========================================================


class TestComputeMtpAcceptance:
    """Test chitu.ops.sampling.compute_mtp_acceptance."""

    @staticmethod
    def _make_dists(bs, n_drafts, token_probs_at):
        """Create sparse q, p pairs with one-hot mass at the given positions."""
        q_probs = torch.zeros(bs, n_drafts, 4)
        q_token_ids = torch.zeros(bs, n_drafts, 4, dtype=torch.int64)
        p_probs = torch.zeros(bs, n_drafts, 4)
        p_token_ids = torch.zeros(bs, n_drafts, 4, dtype=torch.int64)
        for idx, (q_pos, p_pos) in enumerate(token_probs_at):
            b, d = divmod(idx, n_drafts)
            q_probs[b, d, 0] = 1.0
            q_token_ids[b, d, 0] = q_pos
            p_probs[b, d, 0] = 1.0
            p_token_ids[b, d, 0] = p_pos
        return (
            q_probs.reshape(bs * n_drafts, -1),
            q_token_ids.reshape(bs * n_drafts, -1),
            p_probs,
            p_token_ids,
        )

    def test_all_non_greedy_deterministic_accept(self):
        """q_d >= p_d → accept_prob clamped to 1.0 → always accepted."""
        from chitu.ops.sampling import compute_mtp_acceptance

        bs, n_drafts = 2, 2
        q_probs, q_token_ids, p_probs, p_token_ids = self._make_dists(
            bs, n_drafts, [(5, 5)] * (bs * n_drafts)
        )
        draft_tokens = torch.full((bs, n_drafts), 5, dtype=torch.int64)
        exact_match = torch.ones(bs, n_drafts, dtype=torch.bool)
        greedy_mask = torch.tensor([False, False])

        accepted, accept_indices = compute_mtp_acceptance(
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            exact_match,
            greedy_mask,
        )

        assert accepted.all()
        assert (accept_indices == n_drafts).all()

    def test_all_non_greedy_deterministic_reject(self):
        """q_d = 0 → accept_prob = 0.0 → always rejected."""
        from chitu.ops.sampling import compute_mtp_acceptance

        bs, n_drafts = 1, 3
        q_probs, q_token_ids, p_probs, p_token_ids = self._make_dists(
            bs, n_drafts, [(3, 7)] * (bs * n_drafts)
        )
        draft_tokens = torch.full((bs, n_drafts), 7, dtype=torch.int64)
        exact_match = torch.ones(bs, n_drafts, dtype=torch.bool)
        greedy_mask = torch.tensor([False])

        accepted, accept_indices = compute_mtp_acceptance(
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            exact_match,
            greedy_mask,
        )

        assert not accepted.any()
        assert (accept_indices == 0).all()

    def test_all_greedy_uses_exact_match(self):
        """Greedy should use exact_match regardless of q/p distributions."""
        from chitu.ops.sampling import compute_mtp_acceptance

        bs, n_drafts = 2, 2
        mtp_size = n_drafts + 1
        q_probs, q_token_ids, p_probs, p_token_ids = self._make_dists(
            bs, n_drafts, [(5, 5)] * (bs * n_drafts)
        )
        draft_tokens = torch.full((bs, n_drafts), 5, dtype=torch.int64)
        exact_match = torch.tensor([[True, True], [True, False]])
        greedy_mask = torch.tensor([True, True])

        accepted, accept_indices = compute_mtp_acceptance(
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            exact_match,
            greedy_mask,
        )

        assert accepted[0].all()
        assert accepted[1, 0].item() is True
        assert accepted[1, 1].item() is False
        assert accept_indices[0].item() == mtp_size - 1
        assert accept_indices[1].item() == 1

    def test_mixed_batch(self):
        """Greedy follows exact_match; non-greedy follows probabilistic."""
        from chitu.ops.sampling import compute_mtp_acceptance

        bs, n_drafts = 2, 2
        mtp_size = n_drafts + 1
        q_probs, q_token_ids, p_probs, p_token_ids = self._make_dists(
            bs, n_drafts, [(3, 7), (3, 7), (5, 5), (5, 5)]
        )
        draft_tokens = torch.tensor([[7, 7], [5, 5]], dtype=torch.int64)
        exact_match = torch.ones(bs, n_drafts, dtype=torch.bool)
        greedy_mask = torch.tensor([True, False])

        accepted, accept_indices = compute_mtp_acceptance(
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            exact_match,
            greedy_mask,
        )

        assert accepted[0].all()
        assert accept_indices[0].item() == mtp_size - 1
        assert accepted[1].all()
        assert accept_indices[1].item() == mtp_size - 1

    def test_accept_indices_boundary(self):
        """accept_indices: all accepted → n_drafts; first rejection at d → d."""
        from chitu.ops.sampling import compute_mtp_acceptance

        bs, n_drafts = 3, 3
        q_probs, q_token_ids, p_probs, p_token_ids = self._make_dists(
            bs,
            n_drafts,
            [
                (5, 5),
                (5, 5),
                (5, 5),
                (3, 7),
                (3, 7),
                (3, 7),
                (3, 7),
                (3, 7),
                (3, 7),
            ],
        )
        draft_tokens = torch.tensor(
            [[5, 5, 5], [7, 7, 7], [7, 7, 7]], dtype=torch.int64
        )
        exact_match = torch.ones(bs, n_drafts, dtype=torch.bool)
        greedy_mask = torch.tensor([False, False, False])

        _, accept_indices = compute_mtp_acceptance(
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            exact_match,
            greedy_mask,
        )

        assert accept_indices[0].item() == n_drafts
        assert accept_indices[1].item() == 0
        assert accept_indices[2].item() == 0


# ========================================================
#  filter_logits_top_k_top_p — pure-function unit tests
# ========================================================


class TestFilterLogitsTopKTopP:
    """Test chitu.ops.sampling.filter_logits_top_k_top_p."""

    def test_topk_truncation(self, global_args):
        from chitu.ops.sampling import filter_logits_top_k_top_p

        V = global_args.models.vocab_size
        logits = torch.randn(2, V)
        logits[0, 7] = 100.0
        logits[1, 3] = 100.0
        top_ks = torch.tensor([3, 3])
        top_ps = torch.tensor([1.0, 1.0])

        probs, token_ids = filter_logits_top_k_top_p(
            logits, top_ks, top_ps, max_top_k=8
        )
        assert probs.shape == (2, 8)
        assert token_ids.shape == (2, 8)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2))

    def test_topk_1_deterministic(self, global_args):
        from chitu.ops.sampling import filter_logits_top_k_top_p

        V = global_args.models.vocab_size
        logits = torch.tensor([[1.0, 2.0, 0.5], [0.1, 0.2, 3.0]])
        top_ks = torch.tensor([1, 1])
        top_ps = torch.tensor([1.0, 1.0])
        probs, token_ids = filter_logits_top_k_top_p(
            logits, top_ks, top_ps, max_top_k=2
        )
        assert probs.shape == (2, 2)
        assert probs[0, 0].item() == 1.0
        assert token_ids[0, 0].item() == 1
        assert probs[1, 0].item() == 1.0
        assert token_ids[1, 0].item() == 2

    def test_topp_filtering(self, global_args):
        from chitu.ops.sampling import filter_logits_top_k_top_p

        V = global_args.models.vocab_size
        logits = torch.zeros(2, V)
        logits[0, 5] = 3.0
        logits[0, 10] = 2.0
        logits[1, 3] = 3.0
        logits[1, 7] = 2.0
        top_ks = torch.tensor([10, 10])
        top_ps = torch.tensor([0.5, 1.0])
        probs, token_ids = filter_logits_top_k_top_p(
            logits, top_ks, top_ps, max_top_k=8
        )
        assert probs[0, 0].item() > 0.59
        assert probs[0, 1].item() == 0.0
        assert probs[1, 0].item() > 0.59
        assert probs[1, 1].item() > 0

    def test_topk_filter_top_p_zero(self, global_args):
        """top_p=0 keeps only the top token; its mass renormalizes to 1.0."""
        from chitu.ops.sampling import filter_logits_top_k_top_p

        V = global_args.models.vocab_size
        logits = torch.ones(1, V)
        top_ks = torch.tensor([2])
        top_ps = torch.tensor([0.0])
        probs, token_ids = filter_logits_top_k_top_p(
            logits, top_ks, top_ps, max_top_k=4
        )
        assert probs.shape == (1, 4)
        assert probs[0, 0].item() == pytest.approx(1.0, abs=1e-6)
        assert probs[0, 1].item() == 0.0

    def test_topp_renormalizes_surviving_mass(self):
        """Surviving rows are renormalized into a conditional distribution."""
        from chitu.ops.sampling import filter_logits_top_k_top_p

        logits = torch.full((1, 16), -100.0)
        logits[0, 5] = 1.0
        logits[0, 10] = 1.0
        top_ks = torch.tensor([10])
        top_ps = torch.tensor([0.5])
        probs, _ = filter_logits_top_k_top_p(logits, top_ks, top_ps, max_top_k=8)
        # Two equal-logit tokens dominate; top-p=0.5 keeps exactly both, so
        # after renormalization each holds half of the surviving mass.
        assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
        assert probs[0, 0].item() == pytest.approx(0.5, abs=1e-3)
        assert probs[0, 1].item() == pytest.approx(0.5, abs=1e-3)
        assert probs[0, 2].item() == 0.0


# ========================================================
#  gumbel_max_sample — pure-function unit test
# ========================================================


class TestGumbelMaxSample:
    """Test chitu.ops.sampling.gumbel_max_sample."""

    def test_one_hot_deterministic(self):
        from chitu.ops.sampling import gumbel_max_sample

        probs = torch.tensor([[0.0, 1.0, 0.0], [0.8, 0.0, 0.0]])
        token_ids = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int64)
        result = gumbel_max_sample(probs, token_ids)
        assert result[0].item() == 20
        assert result[1].item() == 40

    def test_uniformish(self):
        from chitu.ops.sampling import gumbel_max_sample

        probs = torch.ones(10, 50)
        token_ids = torch.arange(50, dtype=torch.int64).unsqueeze(0).expand(10, -1)
        result = gumbel_max_sample(probs, token_ids)
        assert result.shape == (10,)
        assert result.min() >= 0
        assert result.max() < 50


class TestSampleDraftTokens:
    """Sampler.sample_draft_tokens returns (token, p') where p' is a sparse
    (probs, token_ids) top-k pair = the exact distribution the draft was sampled
    from (verify consumes it directly, without a full-vocab scatter)."""

    def test_all_greedy_returns_onehot_proposal(self, sampler, global_args):
        """All-greedy fast path: p' is a one-slot one-hot at the draft token.

        Acceptance for a greedy row is exact match and never reads p', but the proposal still comes
        back. An absent proposal would make the verify rebuild the draft rows on the host, which is
        the round trip the sync-free decode path avoids.
        """
        sampler.all_greedy = True
        V = global_args.models.vocab_size
        logits = torch.randn(2, V)
        token, p_prime = sampler.sample_draft_tokens(logits)

        assert p_prime is not None
        probs, token_ids = p_prime
        assert probs.shape == (2, 1)
        assert torch.all(probs == 1.0)
        assert torch.equal(token_ids[:, 0], token)
        assert torch.equal(token, torch.argmax(logits, dim=-1))

    def test_non_greedy_returns_sampling_distribution(self, sampler, global_args):
        """Non-greedy: p' is the filtered proposal carrying the sampled token."""
        sampler.all_greedy = False
        V = global_args.models.vocab_size
        bs = 2
        logits = torch.full((bs, V), -1.0)
        logits[0, 5] = 3.0
        logits[1, 7] = 2.0
        _setup_draft_sampling_params(sampler, bs)  # temp=1.0, top_k=50, top_p=0.9
        sampler.draft_greedy_mask = torch.zeros(bs, dtype=torch.bool)

        token, p_prime = sampler.sample_draft_tokens(logits)

        assert p_prime is not None
        probs, token_ids = p_prime
        assert probs.shape == (bs, 50)
        assert token_ids.shape == (bs, 50)
        # p' is renormalized over the surviving support: each row is a proper
        # conditional distribution (sums to 1); the sampled token keeps its mass.
        assert torch.allclose(
            probs.sum(dim=-1),
            torch.ones(bs, dtype=probs.dtype, device=probs.device),
            atol=1e-5,
        )
        assert bool((probs.sum(dim=-1) > 0).all())
        for b in range(bs):
            # the sampled token must come from the proposal distribution
            assert bool((probs[b][token_ids[b] == token[b]] > 0).any())

    def test_mixed_batch_greedy_row_onehot(self, sampler, global_args):
        """Mixed batch: greedy row keeps argmax and p' degenerates to one-hot at it."""
        sampler.all_greedy = False
        V = global_args.models.vocab_size
        bs = 2
        logits = torch.full((bs, V), -1.0)
        logits[0, 5] = 3.0
        logits[1, 7] = 2.0
        # SampleParams normalizes temperature=0 -> (temperature=1, top_k=1).
        sampler.draft_temperatures = torch.tensor([1.0, 1.0], dtype=torch.float32)
        sampler.draft_top_ks = torch.tensor([1, 50], dtype=torch.int32)
        sampler.draft_top_ps = torch.tensor([1.0, 0.9], dtype=torch.float32)
        sampler.max_top_k_samples = 50
        sampler.draft_greedy_mask = torch.tensor([True, False])

        token, p_prime = sampler.sample_draft_tokens(logits)

        assert token[0].item() == 5  # greedy row: argmax
        assert p_prime is not None
        probs, token_ids = p_prime
        assert probs.shape == (bs, 50)
        # greedy row: p' degenerates to a one-hot at its argmax
        active0 = probs[0] > 0
        assert active0.sum().item() == 1
        assert token_ids[0][active0].item() == 5
        assert probs[0][active0].item() == pytest.approx(1.0, abs=1e-6)
        assert probs[1].sum().item() == pytest.approx(1.0, abs=1e-5)
        assert bool((probs[1][token_ids[1] == token[1]] > 0).any())


# ========================================================
#  resample_mtp_rejected — pure-function unit tests
# ========================================================


class TestResampleMtpRejected:
    """Test chitu.ops.sampling.resample_mtp_rejected (vectorized, Gumbel-max)."""

    @staticmethod
    def _make_q_reduced(bs, mtp_size, token_positions, K=8):
        """Create q_probs (bs*mtp_size, K), q_token_ids (bs*mtp_size, K) with one-hot mass."""
        N = bs * mtp_size
        q_probs = torch.zeros(N, K)
        q_token_ids = torch.zeros(N, K, dtype=torch.int64)
        for b in range(bs):
            for d in range(mtp_size):
                tid = token_positions[b][d]
                if tid >= 0:
                    row = b * mtp_size + d
                    q_probs[row, 0] = 1.0
                    q_token_ids[row, 0] = tid
        return q_probs, q_token_ids

    @staticmethod
    def _make_p_sparse(bs, n_drafts, positions, K=8):
        """Create a sparse p (probs, token_ids) with one-hot mass at (b, d) positions."""
        p_probs = torch.zeros(bs, n_drafts, K)
        p_token_ids = torch.zeros(bs, n_drafts, K, dtype=torch.int64)
        for b in range(bs):
            for d in range(n_drafts):
                tid = positions[b][d]
                if tid >= 0:
                    p_probs[b, d, 0] = 1.0
                    p_token_ids[b, d, 0] = tid
        return p_probs, p_token_ids

    def test_greedy_skipped(self):
        """Greedy requests: accepted draft positions emit the draft token."""
        from chitu.ops.sampling import resample_mtp_rejected

        bs, mtp_size = 2, 3
        n_drafts = mtp_size - 1
        K = 8
        tokens = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int64)
        q_probs = torch.zeros(bs * mtp_size, K)
        q_token_ids = torch.zeros(bs * mtp_size, K, dtype=torch.int64)
        p_probs, p_token_ids = self._make_p_sparse(bs, n_drafts, [[-1, -1], [-1, -1]])
        draft_tokens = torch.tensor([[10, 20], [40, 50]], dtype=torch.int64)
        accept_indices = torch.tensor([0, 1], dtype=torch.int64)
        greedy_mask = torch.tensor([True, True])

        result = resample_mtp_rejected(
            tokens,
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            accept_indices,
            greedy_mask,
            mtp_size,
        )
        # b=0: no accepted depth → positions 0,1 unchanged (pos 2 stays as-is)
        assert result[0, 0].item() == 10
        assert result[0, 1].item() == 20
        assert result[0, 2].item() == 30
        # b=1: depth 0 accepted → emit draft token 40 at position 0
        assert result[1, 0].item() == 40
        assert result[1, 1].item() == 50
        assert result[1, 2].item() == 60

    def test_rejection_resample_to_deterministic_token(self):
        """Rejection writes to positions 0..n_drafts-1 (same positions as drafts)."""
        from chitu.ops.sampling import resample_mtp_rejected

        bs, mtp_size = 2, 3
        n_drafts = mtp_size - 1
        K = 8
        tokens = torch.tensor([[10, 99, 30], [40, 99, 60]], dtype=torch.int64)

        # b=0: rejected at draft depth 0 → writes to tokens[0, 0]
        q_probs = torch.zeros(bs * mtp_size, K)
        q_token_ids = torch.zeros(bs * mtp_size, K, dtype=torch.int64)
        q_probs[0, 0] = 1.0  # row = 0*3 + 0 = position 0 (verified against draft[0])
        q_token_ids[0, 0] = 42

        p_probs, p_token_ids = self._make_p_sparse(bs, n_drafts, [[10, -1], [-1, -1]])
        draft_tokens = torch.tensor([[10, 20], [40, 50]], dtype=torch.int64)
        accept_indices = torch.tensor([0, 1], dtype=torch.int64)
        greedy_mask = torch.tensor([False, True])

        result = resample_mtp_rejected(
            tokens.clone(),
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            accept_indices,
            greedy_mask,
            mtp_size,
        )

        # b=0: draft depth 0 rejected → tokens[0, 0] resampled to 42
        assert result[0, 0].item() == 42
        assert result[0, 1].item() == 99
        assert result[0, 2].item() == 30
        # Greedy b=1: depth 0 accepted → position 0 emits draft 40
        assert result[1, 0].item() == 40
        assert result[1, 1].item() == 99
        assert result[1, 2].item() == 60

    def test_bonus_token_selection(self):
        """All accepted → bonus token (tokens[:, n_drafts]) kept as-is from _sample_mtp."""
        from chitu.ops.sampling import resample_mtp_rejected

        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1
        K = 8
        tokens = torch.tensor([[10, 20, 99]], dtype=torch.int64)

        q_probs = torch.zeros(bs * mtp_size, K)
        q_token_ids = torch.zeros(bs * mtp_size, K, dtype=torch.int64)

        p_probs, p_token_ids = self._make_p_sparse(bs, n_drafts, [[-1, -1]])
        draft_tokens = torch.tensor([[20, 99]], dtype=torch.int64)
        accept_indices = torch.tensor([n_drafts], dtype=torch.int64)
        greedy_mask = torch.tensor([False])

        result = resample_mtp_rejected(
            tokens.clone(),
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            accept_indices,
            greedy_mask,
            mtp_size,
        )

        # position 0: accepted depth 0 → draft 20
        assert result[0, 0].item() == 20
        # position 1: accepted depth 1 → draft 99
        assert result[0, 1].item() == 99
        # position 2 (n_drafts, bonus): kept as-is from _sample_mtp
        assert result[0, n_drafts].item() == 99

    def test_mixed_greedy_non_greedy(self):
        """Mixed batch: non-greedy resampled, greedy accepted drafts emitted."""
        from chitu.ops.sampling import resample_mtp_rejected

        bs, mtp_size = 2, 3
        n_drafts = mtp_size - 1
        K = 8
        tokens = torch.tensor([[10, 99, 30], [40, 99, 60]], dtype=torch.int64)

        # b=0 non-greedy: rejected at draft depth 0 → writes to tokens[0, 0]
        q_probs = torch.zeros(bs * mtp_size, K)
        q_token_ids = torch.zeros(bs * mtp_size, K, dtype=torch.int64)
        q_probs[0, 0] = 1.0  # row = 0*3 + 0 = position 0
        q_token_ids[0, 0] = 5

        p_probs, p_token_ids = self._make_p_sparse(bs, n_drafts, [[10, -1], [-1, -1]])
        draft_tokens = torch.tensor([[10, 20], [40, 50]], dtype=torch.int64)
        accept_indices = torch.tensor([0, 1], dtype=torch.int64)
        greedy_mask = torch.tensor([False, True])

        result = resample_mtp_rejected(
            tokens.clone(),
            q_probs,
            q_token_ids,
            p_probs,
            p_token_ids,
            draft_tokens,
            accept_indices,
            greedy_mask,
            mtp_size,
        )

        assert result[0, 0].item() == 5  # non-greedy resampled at position 0
        assert result[0, 1].item() == 99
        assert result[1, 0].item() == 40  # greedy accepted draft at position 0
        assert result[1, 1].item() == 99


# ========================================================
#  _sample_mtp — integration tests
# ========================================================


class TestSampleMTP:
    """Test Sampler._sample_mtp with per-request temperature dispatch."""

    @pytest.fixture(autouse=True)
    def _set_mtp3(self, monkeypatch, global_args):
        # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
        monkeypatch.setitem(get_global_args().infer, "mtp_size", 3)

    def test_all_greedy_argmax(self, sampler, global_args):
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs = 2
        mtp_size = 3
        N = bs * mtp_size
        logits = torch.zeros(N, V)
        for i in range(N):
            logits[i, 10 + i] = 10.0

        tasks = [
            _make_task(_make_sample_params(temperature=0, top_k=1)),
            _make_task(_make_sample_params(temperature=0, top_k=1)),
        ]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, out_logits, _ = sampler._sample_mtp(logits, states, mtp_size)

        assert tokens.shape == (bs * mtp_size,)
        for i in range(N):
            assert tokens[i].item() == 10 + i
        assert out_logits is logits

    def test_non_greedy_temperature_applied(self, sampler, global_args):
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs = 1
        mtp_size = 3
        N = bs * mtp_size
        logits = torch.zeros(N, V)
        logits[:, 0] = 100.0
        logits[:, 7] = 1.0

        tasks = [_make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, out_logits, _ = sampler._sample_mtp(logits, states, mtp_size)

        assert out_logits.shape == (N, V)
        for i in range(N):
            assert tokens[i].item() == 0

    def test_mixed_greedy_and_non_greedy(self, sampler, global_args):
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs = 2
        mtp_size = 3
        N = bs * mtp_size
        logits = torch.zeros(N, V)
        logits[0, 10] = 100.0
        logits[1, 20] = 100.0
        logits[2, 30] = 100.0
        logits[3, 40] = 100.0
        logits[4, 50] = 100.0
        logits[5, 60] = 100.0

        tasks = [
            _make_task(_make_sample_params(temperature=0, top_k=1)),
            _make_task(_make_sample_params(temperature=1.0, top_k=50)),
        ]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, out_logits, _ = sampler._sample_mtp(logits, states, mtp_size)

        assert tokens[0].item() == 10
        assert tokens[1].item() == 20
        assert tokens[2].item() == 30
        assert tokens[3].item() == 40
        assert tokens[4].item() == 50
        assert tokens[5].item() == 60


# ========================================================
#  _verify_tokens — integration tests
# ========================================================


class TestVerifyTokensMTP:
    """Test Sampler._verify_tokens with explicit draft inputs."""

    @pytest.fixture(autouse=True)
    def _set_mtp3(self, monkeypatch, global_args):
        # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
        monkeypatch.setitem(get_global_args().infer, "mtp_size", 3)

    def test_all_greedy_exact_match(self, sampler, global_args):
        """All greedy: exact-match fast path, accept_indices from match."""
        sampler.mtp_size = 3
        sampler.all_greedy = True
        V = global_args.models.vocab_size
        bs, mtp_size = 2, 3
        # tokens[:, :n_drafts]==draft: [7,3]==[7,3], [9,2]==[9,2]; tokens[:,2] is bonus (ignored)
        tokens_flat = torch.tensor([7, 3, 0, 9, 2, 0], dtype=torch.int64)
        logits_flat = torch.randn(bs * mtp_size, V)

        draft_tokens = torch.tensor([[7, 3], [9, 2]], dtype=torch.int64)

        tasks = [
            _make_task(_make_sample_params(temperature=0, top_k=1)),
            _make_task(_make_sample_params(temperature=0, top_k=1)),
        ]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, logits, accept_indices = sampler._verify_tokens(
            logits_flat,
            tokens_flat,
            mtp_size,
            return_logits=False,
            states=states,
            draft_tokens=draft_tokens,
        )

        assert tokens.shape == (bs, mtp_size)
        assert accept_indices.shape == (bs,)
        assert accept_indices[0].item() == mtp_size - 1
        assert accept_indices[1].item() == mtp_size - 1

    def test_all_greedy_partial_match(self, sampler, global_args):
        """All greedy: first draft mismatch → accept_indices=first_mismatch."""
        sampler.mtp_size = 3
        sampler.all_greedy = True
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        # tokens[:n_drafts]=[7,99] vs draft=[7,3] → [True,False] → accept=1
        tokens_flat = torch.tensor([7, 99, 0], dtype=torch.int64)
        logits_flat = torch.randn(bs * mtp_size, V)

        draft_tokens = torch.tensor([[7, 3]], dtype=torch.int64)

        tasks = [_make_task(_make_sample_params(temperature=0, top_k=1))]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, logits, accept_indices = sampler._verify_tokens(
            logits_flat,
            tokens_flat,
            mtp_size,
            return_logits=False,
            states=states,
            draft_tokens=draft_tokens,
        )

        assert accept_indices[0].item() == 1

    def test_states_none_falls_back_to_greedy(self, sampler, global_args):
        """states=None → all treated as greedy (backward compatible)."""
        sampler.mtp_size = 3
        sampler.all_greedy = True
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        # tokens[:n_drafts]=[7,3] vs draft=[7,3] → all True → accept=2
        tokens_flat = torch.tensor([7, 3, 0], dtype=torch.int64)
        logits_flat = torch.randn(bs * mtp_size, V)
        draft_tokens = torch.tensor([[7, 3]], dtype=torch.int64)

        tokens, logits, accept_indices = sampler._verify_tokens(
            logits_flat,
            tokens_flat,
            mtp_size,
            return_logits=False,
            states=None,
            draft_tokens=draft_tokens,
        )

        assert accept_indices.shape == (bs,)
        assert accept_indices[0].item() == mtp_size - 1

    def test_return_logits_selects_accepted_depth(self, sampler, global_args):
        """return_logits=True: logits indexed at accept_indices."""
        sampler.mtp_size = 3
        sampler.all_greedy = True
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        logits_flat = torch.randn(bs * mtp_size, V)
        logits_flat[0, 0] = 1.0
        logits_flat[1, 0] = 2.0
        logits_flat[2, 0] = 3.0
        tokens_flat = torch.tensor([7, 3, 0], dtype=torch.int64)
        draft_tokens = torch.tensor([[7, 3]], dtype=torch.int64)

        tasks = [_make_task(_make_sample_params(temperature=0, top_k=1))]
        states = [TaskSampleState.from_task(t) for t in tasks]

        tokens, logits, accept_indices = sampler._verify_tokens(
            logits_flat,
            tokens_flat,
            mtp_size,
            return_logits=True,
            states=states,
            draft_tokens=draft_tokens,
        )

        assert accept_indices[0].item() == mtp_size - 1
        assert logits.shape == (bs, V)
        assert logits[0, 0].item() == 3.0


# ========================================================
#  _verify_mtp_mixed — end-to-end integration tests
# ========================================================


class TestVerifyMtpMixed:
    """Test Sampler._verify_mtp_mixed end-to-end with explicit draft inputs."""

    @pytest.fixture(autouse=True)
    def _set_mtp3(self, monkeypatch, global_args):
        # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
        monkeypatch.setitem(get_global_args().infer, "mtp_size", 3)

    def test_non_greedy_rejection_resample(self, sampler, global_args):
        """Non-greedy: draft rejected, token resampled from residual."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[:, :, 42] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[42, 42, 42]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.9))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        # q has mass on 42 everywhere (≠ draft 10,20) → q_d ≈ 0 → all rejected at depth 0
        assert accept_indices[0].item() == 0
        assert out_tokens[0, 0].item() == 42
        assert out_tokens[0, 1].item() == 42

    def test_non_greedy_accept_bonus(self, sampler, global_args):
        """Non-greedy: all drafts accepted → bonus token from q[last] kept as-is."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        # Target: mass on draft tokens 10, 99 at depths 0, 1 (= positions 0,1)
        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 10] = 100.0
        logits[0, 1, 99] = 100.0
        logits[0, 2, 99] = 100.0  # bonus position

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 99] = 1.0

        draft_tokens = torch.tensor([[10, 99]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 99, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.9))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts
        # Bonus token at position 2 kept as-is from _sample_mtp (value 0)
        assert out_tokens[0, 2].item() == 0
        assert out_tokens[0, 0].item() == 10
        assert out_tokens[0, 1].item() == 99

    def test_mixed_batch_end_to_end(self, sampler, global_args):
        """Mixed batch: greedy + non-greedy, each follows its own path."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 2, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        # Greedy b=0: q at depths 0,1 matches draft tokens 10,20
        logits[0, 0, 10] = 100.0
        logits[0, 1, 20] = 100.0
        # Non-greedy b=1: q at depth 0 has mass on 42 (≠ draft 10), depth 1 on 20 (= draft 20)
        logits[1, 0, 42] = 100.0
        logits[1, 1, 20] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0
        draft_logits[1, 0, 10] = 1.0
        draft_logits[1, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20], [10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 20, 0], [42, 20, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([True, False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=0, top_k=1, top_p=1.0))
            ),
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.9))
            ),
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts
        assert accept_indices[1].item() == 0
        # b=1: position 0 (= draft[0]) rejected, resampled to 42
        assert out_tokens[1, 0].item() == 42
        # b=1: position 1 (= draft[1]): q=1.0 on 20, p'=1.0 on 20 → accepted → draft[1]=20
        assert out_tokens[1, 1].item() == 20

    def test_frequency_penalty_plus_rejection(self, sampler, global_args):
        """Verify frequency penalty doesn't interfere with rejection logic."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[:, :, :] = 0.1
        logits[0, 0, 42] = 100.0
        logits[0, 1, 20] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 20, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.9))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0
        assert out_tokens[0, 0].item() == 42  # draft[0] rejected, pos 0 resampled to 42
        assert out_tokens[0, 1].item() == 20  # draft[1] accepted (q_d=1.0, p_d=1.0)


class TestFixedWidthDraftWithUnrestrictedTarget:
    def test_bounded_draft_preserves_full_target_distribution(
        self, sampler, monkeypatch
    ):
        _patch_cpu_create_tensor(monkeypatch)
        sampler.mtp_size = 2
        sampler.max_top_k_samples = 2
        trials = 20000
        target = torch.tensor([0.1, 0.15, 0.2, 0.25, 0.2, 0.1])
        vocab_size = len(target)
        state = sampler._get_states(
            [_make_task(_make_sample_params(temperature=1, top_k=-1, top_p=1))]
        )[0]
        states = [state] * trials
        torch.manual_seed(42)
        generator = torch.Generator().manual_seed(7)
        draft, (probs, ids) = Sampler.sample_draft_token(
            torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0]]).repeat(trials, 1),
            torch.ones(trials),
            torch.full((trials,), vocab_size, dtype=torch.int32),
            torch.ones(trials),
            torch.zeros(trials, dtype=torch.bool),
            sampler.max_top_k_samples,
            generator,
        )
        assert probs.shape == (trials, 2)
        logits = target.log().repeat(trials * 2, 1)
        tokens, scaled_logits, target_distribution = sampler._sample_mtp(
            logits, states, 2
        )

        def unexpected_refilter(*args, **kwargs):
            pytest.fail("MTP verification refiltered the sampled target distribution")

        monkeypatch.setattr(sampler, "_filter_mtp_target", unexpected_refilter)
        tokens, _, _ = sampler._verify_tokens(
            scaled_logits,
            tokens,
            2,
            False,
            states=states,
            target_distribution=target_distribution,
            draft_tokens=draft[:, None],
            draft_probs=(probs[:, None, :], ids[:, None, :]),
        )
        for position in (0, 1):
            empirical = torch.bincount(tokens[:, position], minlength=vocab_size)
            torch.testing.assert_close(
                empirical.float() / trials, target, atol=0.02, rtol=0
            )

    def test_greedy_batch_keeps_graph_inputs(self, sampler, monkeypatch):
        import chitu.sampling.sampler as sm

        _patch_cpu_create_tensor(monkeypatch)
        monkeypatch.setattr(sm, "get_op_device", lambda: "cpu")
        tasks = _make_packed_tasks([_make_task(_make_sample_params(temperature=0))])
        sampler.prepare_draft_sample_params(tasks)
        assert sampler.draft_params_match(1)
        logits = torch.tensor([[1.0, 3.0, 2.0]])
        token, _ = Sampler.sample_draft_token(logits, *sampler.draft_sample_params(), 2)
        assert token.tolist() == [1]

    def test_positive_top_k_preserves_target_params(self, sampler):
        sampler.max_top_k_samples = 2
        task = _make_task(_make_sample_params(top_k=8))
        state = sampler._get_states([task])[0]
        assert state.sample_params.top_k == 8
        assert task.sample_params.top_k == 8


class TestRejectionSamplingRenormalization:
    """Regression: top-p filtered probs are renormalized, so MTP rejection
    sampling reproduces the renormalized target q.

    Guarded bug: filter_logits_top_k_top_p used to return UNnormalized probs.
    Gumbel-max sampling (scale-invariant) effectively drew from probs/sum, but
    compute_mtp_acceptance / resample_mtp_rejected compared raw probs -> the
    output drifted from the target by sum(p)/sum(q). The logits below leave
    sum(q)=0.65 vs sum(p)=0.91 after top-p, so the broken version lands ~0.15
    off on each surviving token -- far outside the 0.02 tolerance.
    """

    def test_output_matches_renormalized_target(self):
        from chitu.ops.sampling import (
            compute_mtp_acceptance,
            filter_logits_top_k_top_p,
            gumbel_max_sample,
            resample_mtp_rejected,
        )

        V = 6
        mtp_size = 2
        n_drafts = mtp_size - 1
        top_p = 0.6

        q_logits = torch.tensor([[-1.597, 0.246, 0.747, 2.417, 2.096, 2.32]])
        p_logits = torch.tensor([[-0.608, 0.076, -0.206, 2.421, 2.789, -1.245]])

        top_ks = torch.tensor([V], dtype=torch.int32)
        top_ps = torch.tensor([top_p], dtype=torch.float32)
        q_probs, q_token_ids = filter_logits_top_k_top_p(
            q_logits, top_ks, top_ps, max_top_k=V
        )
        p_probs, p_token_ids = filter_logits_top_k_top_p(
            p_logits, top_ks, top_ps, max_top_k=V
        )

        # The fix: each surviving row is a proper distribution.
        assert q_probs.sum(-1).item() == pytest.approx(1.0, abs=1e-5)
        assert p_probs.sum(-1).item() == pytest.approx(1.0, abs=1e-5)

        torch.manual_seed(0)
        n_trials = 200_000

        # Independent trials: the draft is sampled from the proposal p and
        # verified against the target q through the production ops.
        p_probs_t = p_probs.repeat(n_trials, 1)
        p_token_ids_t = p_token_ids.repeat(n_trials, 1)
        draft = gumbel_max_sample(p_probs_t, p_token_ids_t).unsqueeze(-1)

        q_all_probs = q_probs.repeat(mtp_size * n_trials, 1)
        q_all_token_ids = q_token_ids.repeat(mtp_size * n_trials, 1)
        q_draft_probs = q_probs.repeat(n_drafts * n_trials, 1)
        q_draft_token_ids = q_token_ids.repeat(n_drafts * n_trials, 1)
        p_probs_3d = p_probs.repeat(n_trials, n_drafts, 1)
        p_token_ids_3d = p_token_ids.repeat(n_trials, n_drafts, 1)

        tokens = torch.zeros(n_trials, mtp_size, dtype=torch.int64)
        exact_match = torch.zeros(n_trials, n_drafts, dtype=torch.bool)
        greedy_mask = torch.zeros(n_trials, dtype=torch.bool)

        _, accept_indices = compute_mtp_acceptance(
            q_draft_probs,
            q_draft_token_ids,
            p_probs_3d,
            p_token_ids_3d,
            draft,
            exact_match,
            greedy_mask,
        )
        out = resample_mtp_rejected(
            tokens,
            q_all_probs,
            q_all_token_ids,
            p_probs_3d,
            p_token_ids_3d,
            draft,
            accept_indices,
            greedy_mask,
            mtp_size,
        )

        empirical = torch.bincount(out[:, 0], minlength=V).float() / n_trials
        # q_probs is indexed by top-k rank, not token id: scatter to token-id
        # space before comparing with the empirical id-indexed histogram.
        target = torch.zeros(V, dtype=torch.float32)
        target.scatter_add_(0, q_token_ids[0], q_probs[0])
        assert torch.allclose(
            empirical, target, atol=0.02
        ), "emitted {} != target {}".format(empirical.tolist(), target.tolist())


# ========================================================
#  Edge-case & correctness tests for MTP rejection sampling
# ========================================================


class TestMTPRejectionEdgeCases:
    """Edge cases that probe potential bugs in the MTP rejection pipeline."""

    @pytest.fixture(autouse=True)
    def _set_mtp3(self, monkeypatch, global_args):
        # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
        monkeypatch.setitem(get_global_args().infer, "mtp_size", 3)

    # ---- position invariance ----

    def test_tokens_pos0_never_modified(self, sampler, global_args):
        """tokens[:,0] is verified against draft[0] but written via accept/reject mask."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 99] = 100.0  # depth 0: mass on 99 ≠ draft[0]=10
        logits[0, 1, 88] = 100.0  # depth 1: mass on 88 ≠ draft[1]=20

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[7, 10, 20]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        _, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        # tokens[0] verified against draft[0]: 7 vs 10 → rejected, resampled to 99
        assert out_tokens[0, 0].item() == 99

    def test_bonus_pos_never_compared_against_draft(self, sampler, global_args):
        """tokens[:, n_drafts] (bonus) is never compared against draft_tokens."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 10] = 100.0  # depth 0: matches draft[0]
        logits[0, 1, 42] = 100.0  # depth 1: ≠ draft[1]=20
        logits[0, 2, 20] = 100.0  # bonus: NOT compared

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 42, 20]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        # depth 0: 10==10 → accepted. depth 1: 42≠20 → rejected
        assert accept_indices[0].item() == 1
        assert out_tokens[0, 0].item() == 10  # accepted → draft token
        assert out_tokens[0, 1].item() == 42  # rejected → resampled
        # bonus position unchanged
        assert out_tokens[0, 2].item() == 20

    def test_all_drafts_rejected(self, sampler, global_args):
        """Every draft token is rejected → all resampled from target distribution."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 77] = 100.0
        logits[0, 1, 88] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[77, 88, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0
        assert out_tokens[0, 0].item() == 77  # draft[0] rejected, pos 0 resampled
        assert out_tokens[0, 1].item() == 88  # draft[1] not resolved, stays as sampled

    def test_topk_1_with_temperature(self, sampler, global_args):
        """top_k=1: q is one-hot, so the mixed kernel accepts only an exact draft.

        NOTE: `top_k == 1` IS greedy (`SampleParams.is_greedy`), so `sample()`
        dispatches such a batch to the exact-match fast path. This test drives
        `_verify_mtp_mixed` directly (explicit `greedy_mask`) to pin down the
        rejection-sampling arithmetic for a one-hot q.
        """
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 42] = 100.0
        logits[0, 1, 20] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs, top_k=1)

        tokens = torch.tensor([[42, 20, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=1, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0
        assert out_tokens[0, 0].item() == 42  # draft[0] rejected at pos 0

    def test_topp_very_low_excludes_most_tokens(self, sampler, global_args):
        """top_p=0.01: only the most dominant token survives filtering."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 42] = 100.0  # depth 0 = draft[0] verification
        logits[0, 1, 88] = 100.0  # depth 1 = draft[1] verification

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs, top_p=0.01)

        tokens = torch.tensor([[10, 88, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.01))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0
        assert out_tokens[0, 0].item() == 42  # draft[0] rejected, pos 0 resampled

    def test_very_flat_distribution(self, sampler, global_args):
        """High temperature → nearly uniform distribution."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.ones(bs, mtp_size, V) * 0.01

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs, temperature=100.0)

        tokens = torch.tensor([[0, 10, 20]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=100.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0
        assert out_tokens.shape == (bs, mtp_size)

    def test_accept_prob_exactly_one(self, sampler, global_args):
        """q_d == p_d → accept_prob=1.0 → always accepted."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 10] = 100.0  # depth 0 (= draft[0])
        logits[0, 1, 20] = 100.0  # depth 1 (= draft[1])

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 20, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts
        assert out_tokens[0, 0].item() == 10
        assert out_tokens[0, 1].item() == 20

    def test_accept_prob_zero_when_q_d_zero(self, sampler, global_args):
        """q_d=0 → accept_prob=0 → always rejected."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 42] = 100.0
        logits[0, 2, 42] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[0, 10, 20]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == 0

    def test_residual_sum_zero_falls_back_to_q(self, sampler, global_args):
        """When q ≈ p everywhere (residual_sum == 0), fall back to sampling from q."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 42] = 100.0  # depth 0 = draft[0]
        logits[0, 1, 88] = 100.0  # depth 1 = draft[1]

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 42] = 1.0
        draft_logits[0, 1, 88] = 1.0

        draft_tokens = torch.tensor([[42, 88]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[42, 88, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts

    def test_bonus_token_from_correct_position(self, sampler, global_args):
        """Bonus token (position n_drafts) kept as-is from _sample_mtp."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 10] = 100.0  # depth 0 = draft[0]
        logits[0, 1, 99] = 100.0  # depth 1 = draft[1]

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 99] = 1.0

        draft_tokens = torch.tensor([[10, 99]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 99, 11]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts
        assert out_tokens[0, 2].item() == 11  # bonus kept as-is from _sample_mtp

    def test_batch_mixed_topk_values(self, sampler, global_args):
        """Requests with different top_k values in same batch."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 2, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, 10] = 100.0
        logits[0, 1, 20] = 100.0
        logits[1, 0, 42] = 100.0
        logits[1, 1, 20] = 100.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0
        draft_logits[0, 1, 20] = 1.0
        draft_logits[1, 0, 10] = 1.0
        draft_logits[1, 1, 20] = 1.0

        draft_tokens = torch.tensor([[10, 20], [10, 20]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[10, 20, 0], [42, 20, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False, False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            ),
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=1, top_p=1.0))
            ),
        ]

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert accept_indices[0].item() == n_drafts
        assert accept_indices[1].item() == 0
        assert out_tokens[1, 0].item() == 42

    def test_non_greedy_ignores_exact_match(self, sampler, global_args):
        """Non-greedy: uses rand < min(1, q/p), NOT exact_match."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 1, 3
        n_drafts = mtp_size - 1

        logits = torch.zeros(bs, mtp_size, V)
        logits[0, 0, :] = float("-inf")
        logits[0, 0, 10] = 1.0
        logits[0, 0, 42] = 1.0

        draft_logits = torch.zeros(bs, n_drafts, V)
        draft_logits[0, 0, 10] = 1.0

        draft_tokens = torch.tensor([[10, 0]], dtype=torch.int64)
        _setup_draft_sampling_params(sampler, bs)

        tokens = torch.tensor([[42, 0, 0]], dtype=torch.int64)
        greedy_mask = torch.tensor([False])
        states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=1.0))
            )
        ]

        n_accepted = 0
        n_trials = 200
        for _ in range(n_trials):
            accept_indices, _ = sampler._verify_mtp_mixed(
                tokens.clone(),
                logits,
                draft_tokens,
                _sparse_from_full(draft_logits),
                greedy_mask,
                mtp_size,
                states,
            )
            if accept_indices[0].item() > 0:
                n_accepted += 1

        assert (
            50 < n_accepted < 150
        ), f"Expected ~100 acceptances out of 200, got {n_accepted}"

    def test_large_batch_stress(self, sampler, global_args):
        """Large batch (16 requests) should not have out-of-bounds or index errors."""
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        bs, mtp_size = 16, 3
        n_drafts = mtp_size - 1

        torch.manual_seed(42)
        logits = torch.randn(bs, mtp_size, V)
        draft_logits = torch.randn(bs, n_drafts, V)
        tokens = torch.randint(0, V, (bs, mtp_size))

        draft_tokens = torch.randint(0, V, (bs, n_drafts))
        _setup_draft_sampling_params(sampler, bs)

        greedy_mask = torch.zeros(bs, dtype=torch.bool)
        greedy_mask[:8] = True

        g_states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=0, top_k=1, top_p=1.0))
            )
            for _ in range(8)
        ]
        ng_states = [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=50, top_p=0.9))
            )
            for _ in range(8)
        ]
        states = g_states + ng_states

        accept_indices, out_tokens = sampler._verify_mtp_mixed(
            tokens,
            logits,
            draft_tokens,
            _sparse_from_full(draft_logits),
            greedy_mask,
            mtp_size,
            states,
        )

        assert out_tokens.shape == (bs, mtp_size)
        assert accept_indices.shape == (bs,)


# ========================================================
#  the step's draft rows, batch-wide (DraftBatch)
# ========================================================


class TestDraftBatchRows:
    """The batch-wide draft rows have to be the per-task rows, seen once.

    `update_draft_results` keeps the step's draft as one `DraftBatch`, which the verify
    of that same step reads in place; it used to read the per-task state, so the two
    forms have to agree on everything the verify consumes -- including the sparse
    proposal rows, whose columns past a task's own top_k are zero probability either way.
    """

    @pytest.fixture(autouse=True)
    def _set_mtp3(self, monkeypatch, global_args):
        # Please always use `setitem` rather than `setattr` on `OmegaConf` objects.
        monkeypatch.setitem(get_global_args().infer, "mtp_size", 3)

    @staticmethod
    def _states(sampler):
        """Two tasks asking for different top_k (3 and 5, the sampler's width)."""
        sampler.max_top_k_samples = 5
        return [
            TaskSampleState.from_task(
                _make_task(_make_sample_params(temperature=1.0, top_k=top_k, top_p=0.9))
            )
            for top_k in (3, 5)
        ]

    @staticmethod
    def _step_rows(states):
        """A step's draft rows: the anchors, the drafts, and p' five wide.

        Task 0's proposal has mass in its first 3 columns and task 1's in all 5, the
        shape `filter_logits_top_k_top_p` returns -- masked columns are zero probability
        but still carry a real vocab id.
        """
        probs = torch.tensor(
            [
                [[0.5, 0.3, 0.2, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0, 0.0]],
                [[0.25, 0.25, 0.25, 0.25, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        token_ids = torch.tensor(
            [
                [[7, 8, 9, 100, 101], [11, 12, 150, 151, 152]],
                [[1, 2, 3, 4, 199], [21, 190, 191, 192, 193]],
            ],
            dtype=torch.int64,
        )
        next_tokens = torch.tensor([[50, 7, 8], [60, 1, 2]], dtype=torch.int64)
        return probs, token_ids, next_tokens

    def test_batch_rows_reproduce_the_per_task_rows(self, sampler, global_args):
        sampler.mtp_size = 3
        states = self._states(sampler)
        probs, token_ids, next_tokens = self._step_rows(states)
        for i, (state, top_k) in enumerate(zip(states, (3, 5))):
            # The per-task form: the row at the task's own top-k width.
            state.draft_probs = (probs[i, :, :top_k], token_ids[i, :, :top_k])
            state.draft_tokens = next_tokens[i].tolist()

        per_task = sampler._rebuild_mtp_draft_inputs(states, torch.device("cpu"))

        sampler._draft_batch = DraftBatch(
            task_ids=[state.task.task_id for state in states],
            next_tokens=next_tokens,
            probs=probs,
            token_ids=token_ids,
        )
        batch_wise = sampler._rebuild_mtp_draft_inputs(states, torch.device("cpu"))

        # The drafted rows are the anchor plus the drafts, both ways.
        assert torch.equal(per_task[0], batch_wise[0])
        assert torch.equal(
            per_task[0], torch.tensor([[7, 8], [1, 2]], dtype=torch.int64)
        )
        # p' agrees on its mass; the two forms differ only in the vocab ids of
        # the zero-probability padding columns, which no lookup can read.
        assert torch.equal(per_task[1][0], batch_wise[1][0])
        assert torch.equal(per_task[1][1][probs > 0], batch_wise[1][1][probs > 0])

        # ... and so does the verify that consumes them.
        V = global_args.models.vocab_size
        logits = torch.zeros(2, 3, V)
        logits[:, :, 42] = 100.0
        tokens = torch.full((2, 3), 42, dtype=torch.int64)
        greedy_mask = torch.tensor([False, False])
        torch.manual_seed(0)
        accept_a, out_a = sampler._verify_mtp_mixed(
            tokens, logits, per_task[0], per_task[1], greedy_mask, 3, states
        )
        torch.manual_seed(0)
        accept_b, out_b = sampler._verify_mtp_mixed(
            tokens, logits, batch_wise[0], batch_wise[1], greedy_mask, 3, states
        )
        assert torch.equal(out_a, out_b)
        assert torch.equal(accept_a, accept_b)

    def test_greedy_batch_builds_the_same_one_hot(self, sampler):
        """A batch whose draft returned no proposal: one-hot, both ways."""
        sampler.mtp_size = 3
        states = self._states(sampler)
        _, _, next_tokens = self._step_rows(states)
        for i, state in enumerate(states):
            state.draft_probs = None
            state.draft_tokens = next_tokens[i].tolist()

        per_task = sampler._rebuild_mtp_draft_inputs(states, torch.device("cpu"))
        sampler._draft_batch = DraftBatch(
            task_ids=[state.task.task_id for state in states],
            next_tokens=next_tokens,
        )
        batch_wise = sampler._rebuild_mtp_draft_inputs(states, torch.device("cpu"))

        assert torch.equal(per_task[0], batch_wise[0])
        # Without a stored proposal, the per-task fallback uses width 1.
        # The batch path creates a one-hot proposal at the configured sampler width.
        # Compare the represented distributions rather than tensor shapes;
        # _prepare pads proposals to the width required by verify.
        for probs, token_ids in (per_task[1], batch_wise[1]):
            assert probs[:, :, 0].tolist() == [[1.0, 1.0], [1.0, 1.0]]
            assert token_ids[:, :, 0].tolist() == [[7, 8], [1, 2]]

    def test_rows_are_refused_for_a_different_batch(self, sampler):
        """The rows are positional: a batch that moved is not this one's."""
        sampler.mtp_size = 3
        states = self._states(sampler)
        probs, token_ids, next_tokens = self._step_rows(states)
        batch = DraftBatch(
            task_ids=[state.task.task_id for state in states],
            next_tokens=next_tokens,
            probs=probs,
            token_ids=token_ids,
        )
        sampler._draft_batch = batch
        ids = [state.task.task_id for state in states]

        assert sampler.draft_batch_for(ids) is batch
        assert sampler.draft_batch_for(reversed(ids)) is None
        assert sampler.draft_batch_for(ids[:1]) is None
        assert sampler.draft_batch_for([]) is None
        # A batch it does not describe falls back to the per-task state, which
        # sample() uses to rebuild draft inputs when batch membership or order differs.
        one = sampler._rebuild_mtp_draft_inputs(states[:1], torch.device("cpu"))
        assert one[0].shape == (1, 2)

    def test_update_draft_results_keeps_the_step_on_device(self, sampler):
        """`update_draft_results` stores one batch, and copies it once."""
        sampler.mtp_size = 3
        sampler.max_top_k_samples = 5
        tasks = [_make_task(_make_sample_params(top_k=5)) for _ in range(2)]
        pt = _make_packed_tasks(tasks)
        pt.generated_result = None  # the sync event needs CUDA; not this test
        pt.generated_result_device = PackedTasksResult(
            torch.zeros(2, 3, dtype=torch.int64)
        )
        next_tokens = torch.tensor([[50, 7, 8], [60, 1, 2]], dtype=torch.int64)
        probs, token_ids, _ = self._step_rows(self._states(sampler))

        sampler.update_draft_results(pt, next_tokens, (probs, token_ids))

        batch = sampler.draft_batch_for([task.task_id for task in tasks])
        assert batch is not None
        for i, task in enumerate(tasks):
            state = sampler.states[task.task_id]
            assert state.next_tokens_device.tolist() == next_tokens[i].tolist()
            assert torch.equal(state.draft_probs[0], probs[i])
        # The batch owns its copy: the draft rewrites its own buffers on the
        # next replay, so the rows the verify will read must not follow them.
        probs.zero_()
        token_ids.zero_()
        assert batch.probs.sum().item() > 0
        assert batch.token_ids.sum().item() > 0

    def test_update_results_reads_the_batch_once(self, sampler):
        sampler.mtp_size = 1
        tasks = [_make_task(_make_sample_params()) for _ in range(2)]
        pt = _make_packed_tasks(tasks)
        pt.generated_result = PackedTasksResult(
            tokens=torch.tensor([[42], [43]]),
            accept_indices=None,
            next_tokens=torch.tensor([[42, 7, 8], [43, 1, 2]], dtype=torch.int64),
            synced=True,
        )

        sampler.update_results(pt)

        rows = [[42, 7, 8], [43, 1, 2]]
        for i, task in enumerate(tasks):
            assert task.next_tokens == rows[i]


def _patch_cpu_create_tensor(monkeypatch):
    """Use ordinary CPU tensors instead of pinned host staging in these tests."""
    import chitu.sampling.sampler as sm

    def plain(data, device, dtype=None, sync_free=True):
        return torch.tensor(data, dtype=dtype, device=device)

    monkeypatch.setattr(sm, "create_tensor", plain)


class TestTopKNormalization:
    @pytest.mark.parametrize(
        "temperature,top_k,is_greedy",
        [(0, -1, True), (0.7, 1, True), (0.7, -1, False), (0.7, 0, True)],
    )
    def test_sampling_parameters(self, global_args, temperature, top_k, is_greedy):
        params = _make_sample_params(temperature=temperature, top_k=top_k)
        vocab_size = global_args.models.vocab_size
        assert params.is_greedy == is_greedy
        assert params.resolved_top_k(vocab_size) == min(params.top_k, vocab_size)

    @pytest.mark.parametrize(
        "top_k,expected", [(-2, 5), (-1, 5), (0, 1), (1, 1), (3, 3), (5, 5), (8, 5)]
    )
    def test_top_k_bounds(self, global_args, monkeypatch, top_k, expected):
        monkeypatch.setitem(global_args.infer, "max_top_k_samples", 5)
        params = _make_sample_params(temperature=0.7, top_k=top_k)
        assert params.top_k == expected
        assert params.is_greedy == (expected == 1)

    def test_disabled_top_k_still_honours_top_p(
        self, sampler, global_args, monkeypatch
    ):
        """A negative top-k samples within the configured cap and top-p nucleus."""
        _patch_cpu_create_tensor(monkeypatch)
        sampler.mtp_size = 1
        torch.manual_seed(0)
        logits = torch.full((1, global_args.models.vocab_size), -10.0)
        logits[0, 3] = 1.0
        logits[0, 7] = 0.9
        params = _make_sample_params(temperature=1.0, top_k=-1, top_p=0.6)
        drawn = set()
        for _ in range(60):
            tasks = _make_packed_tasks([_make_task(params)])
            drawn.add(sampler.sample(logits.clone(), tasks).tokens[0, 0].item())
        assert drawn == {3, 7}

    @pytest.mark.parametrize("top_k", [-1, 1000])
    def test_disabled_or_oversized_top_k_proposal_survives_batch_change(
        self, sampler, global_args, monkeypatch, top_k
    ):
        import chitu.sampling.sampler as sm

        _patch_cpu_create_tensor(monkeypatch)
        monkeypatch.setattr(sm, "get_op_device", lambda: "cpu")
        sampler.mtp_size = 3
        V = global_args.models.vocab_size
        unrestricted = _make_task(_make_sample_params(top_k=top_k))
        restricted = _make_task(_make_sample_params(top_k=5))
        tasks = _make_packed_tasks([unrestricted, restricted])
        sampler.prepare_draft_sample_params(tasks)
        torch.manual_seed(7)
        tokens, proposal = sampler.sample_draft_tokens(torch.randn(2, V))
        probs, ids = proposal
        draft_probs = probs[:, None, :].repeat(1, 2, 1)
        draft_ids = ids[:, None, :].repeat(1, 2, 1)
        next_tokens = tokens[:, None].repeat(1, 3)
        tasks.generated_result_device = PackedTasksResult(tokens=next_tokens)
        sampler.update_draft_results(tasks, next_tokens, (draft_probs, draft_ids))

        # Reorder the batch between draft and verification; all candidates of
        # the actual proposal must survive storage and reconstruction.
        states = sampler._get_states([restricted, unrestricted])
        assert states[0].draft_probs[0].shape[-1] == 5
        assert states[1].draft_probs[0].shape[-1] == min(V, sampler.max_top_k_samples)
        _, (rebuilt_probs, rebuilt_ids), _ = sampler._rebuild_mtp_draft_inputs(
            states, torch.device("cpu")
        )
        torch.testing.assert_close(rebuilt_probs[1], draft_probs[0])
        torch.testing.assert_close(rebuilt_ids[1], draft_ids[0])
        torch.testing.assert_close(rebuilt_probs[0, :, :5], draft_probs[1, :, :5])
        assert torch.count_nonzero(rebuilt_probs[0, :, 5:]) == 0


@pytest.mark.parametrize(
    "depth,target_k,draft_k",
    [(1, 1, 1), (2, 50, 50), (3, 13, 50), (4, 127, 13), (5, 129, 50), (8, 256, 256)],
)
def test_mtp_acceptance_triton_matches_torch(depth, target_k, draft_k):
    from chitu.ops import sampling

    if not sampling.has_triton_impl or not torch.cuda.is_available():
        pytest.skip("requires Triton on a CUDA-compatible device")

    batch = 16
    torch.manual_seed(97)
    q = torch.rand(batch * depth, target_k, device="cuda")
    p = torch.rand(batch, depth, draft_k, device="cuda")
    qi = torch.randint(0, 19, q.shape, device="cuda")
    pi = torch.randint(0, 19, p.shape, device="cuda")
    draft = torch.randint(0, 23, (batch, depth * 2), device="cuda")[:, ::2]
    exact = torch.rand(batch, depth, device="cuda") < 0.5
    greedy = torch.rand(batch, device="cuda") < 0.5
    # The first two requests cover 0/0 and positive/0 in probabilistic mode.
    q[:depth] = 0
    q[depth : 2 * depth, 0] = 1
    qi[depth : 2 * depth, 0] = draft[1]
    p[:2] = 0
    greedy[:2] = False
    args = (q, qi, p, pi, draft, exact, greedy)
    assert sampling.compute_mtp_acceptance.resolve_impl(*args) == "triton"
    for seed in (17, 23, 41):
        torch.manual_seed(seed)
        got = sampling.compute_mtp_acceptance(*args)
        next_draw = torch.rand(1, device="cuda")
        torch.manual_seed(seed)
        expected = sampling.compute_mtp_acceptance(*args, impl="torch")
        for actual, reference in zip(got, expected):
            assert torch.equal(actual, reference)
        assert torch.equal(next_draw, torch.rand(1, device="cuda"))


@pytest.mark.parametrize(
    "depth,target_k,draft_k",
    [(1, 1, 1), (2, 50, 50), (3, 13, 50), (4, 127, 13), (5, 129, 50), (8, 256, 256)],
)
def test_mtp_resample_triton_matches_torch(depth, target_k, draft_k):
    from chitu.ops import sampling

    if not sampling.has_triton_impl or not torch.cuda.is_available():
        pytest.skip("requires Triton on a CUDA-compatible device")

    torch.manual_seed(97)
    batch = 16
    mtp = depth + 1
    target = torch.rand(batch * mtp, target_k, device="cuda")
    target_ids = torch.randint(0, 17, target.shape, device="cuda")
    proposal = torch.rand(batch, depth, draft_k, device="cuda")
    proposal_ids = torch.randint(0, 17, proposal.shape, device="cuda")
    tokens = torch.randint(0, 17, (batch, mtp), device="cuda")
    drafts = torch.randint(0, 17, (batch, depth * 2), device="cuda")[:, ::2]
    rejected = torch.arange(batch, device="cuda") % mtp
    greedy = torch.arange(batch, device="cuda") % 3 == 2
    # A full overlap makes residual mass zero; fallback samples from the target.
    target[:mtp] = 0
    target[:mtp, 0] = 1
    proposal[0] = 0
    proposal[0, :, 0] = 1
    proposal_ids[0, :, 0] = target_ids[:depth, 0]
    args = (
        tokens,
        target,
        target_ids,
        proposal,
        proposal_ids,
        drafts,
        rejected,
        greedy,
        mtp,
    )
    assert sampling.resample_mtp_rejected.resolve_impl(*args) == "triton"
    for seed in (17, 23, 41):
        torch.manual_seed(seed)
        actual = sampling.resample_mtp_rejected(*args)
        next_draw = torch.rand(1, device="cuda")
        torch.manual_seed(seed)
        expected = sampling.resample_mtp_rejected(*args, impl="torch")
        assert torch.equal(actual, expected)
        assert torch.equal(next_draw, torch.rand(1, device="cuda"))


@pytest.mark.parametrize("k", [1, 7, 50, 65])
def test_uniform_top_k_matches_per_row_limits(k):
    from chitu.ops.sampling import filter_logits_top_k_top_p

    logits = torch.randn(4, 65)
    top_ps = torch.tensor([0.1, 0.7, 0.9, 1.0])
    explicit = filter_logits_top_k_top_p(logits, torch.full((4,), k), top_ps, k)
    uniform = filter_logits_top_k_top_p(logits, None, top_ps, k)
    for actual, expected in zip(uniform, explicit):
        assert torch.equal(actual, expected)
