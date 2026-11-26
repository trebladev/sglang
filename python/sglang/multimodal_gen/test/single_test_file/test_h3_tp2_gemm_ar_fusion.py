"""TP2 GEMM+all-reduce fusion on the MiniMax-H3 image epilogue.

One GPU cannot open the peer mapping, so this compares, on two ranks:

* a single GEMM plus ``indexed_gate_bf16_sum2_`` against ``RowParallelLinear``
  followed by the unfused gate (bitwise, including an output above the 32 MiB
  custom-allreduce cap);
* the split-M copy-engine pipeline against that single GEMM (ranks agree, and
  the result stays within a bf16 rounding of the single GEMM);
* a tiny image denoise loop with peer partials off and on.

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_h3_tp2_gemm_ar_fusion.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import torch

from sglang.multimodal_gen.runtime.platforms import current_platform

_WORLD = 2
# Split-M changes which cuBLAS tile a row is accumulated with. One bf16 ulp
# of an O(1) activation is ~2**-7; a couple of ulps is the accepted slack.
_PIPELINE_ATOL = 2**-6


def _worker() -> int:
    import torch.distributed as dist

    from sglang.kernels.ops.diffusion import indexed_gate_bf16_, indexed_gate_bf16_sum2_
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
        TP_PEER_PARTIALS,
        staged_partials,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.linear import RowParallelLinear

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    maybe_init_distributed_environment_and_model_parallel(tp_size=_WORLD, sp_size=1)

    if not torch.cuda.can_device_access_peer(rank, 1 - rank):
        print("SKIP no peer-to-peer access between the two devices", flush=True)
        dist.destroy_process_group()
        return 0

    failures: list[str] = []
    # (rows, hidden, local K, request pipeline). 4096 x 5376 bf16 is 44 MiB,
    # above the diffusion custom-allreduce cap, so the reference is NCCL.
    cases = (
        (128, 5376, 256, False),
        (3069, 5376, 256, True),
        (4096, 5376, 2048, False),
        (4096, 5376, 2048, True),
        (8192, 5376, 1024, True),
    )
    for rows, hidden, k_local, pipeline in cases:
        shared = torch.Generator(device="cuda").manual_seed(7)
        mine = torch.Generator(device="cuda").manual_seed(100 + rank)

        def randn(*shape, generator):
            return torch.randn(
                *shape, dtype=torch.bfloat16, device="cuda", generator=generator
            )

        layer = RowParallelLinear(
            k_local * _WORLD,
            hidden,
            bias=False,
            input_is_parallel=True,
            params_dtype=torch.bfloat16,
        ).cuda()
        layer.weight.copy_(randn(hidden, k_local, generator=mine) / k_local**0.5)
        hidden_in = randn(rows, k_local, generator=mine)
        residual = randn(rows, hidden, generator=shared)
        gate = randn(3, hidden, generator=shared)
        indices = torch.randint(0, 3, (rows,), device="cuda", generator=shared)

        reduced, _ = layer(hidden_in)
        ref = indexed_gate_bf16_(residual.clone(), gate, reduced, indices)
        pair = staged_partials(layer, hidden_in, residual, pipeline=pipeline)
        where = f"rows={rows} pipeline={pipeline}"
        if pair is None:
            failures.append(f"declined {where}")
            continue
        partial0, partial1 = pair if rank == 0 else (pair[1], pair[0])
        got = indexed_gate_bf16_sum2_(
            residual.clone(), gate, partial0, partial1, indices
        )
        if got is None:
            failures.append(f"kernel declined {where}")
            continue
        summed = (partial0.float() + partial1.float()).to(torch.bfloat16)
        diff = (got.float() - ref.float()).abs().max().item()
        sum_diff = (summed.float() - reduced.float()).abs().max().item()
        pipelined = pipeline and rows >= 3072
        if pipelined:
            if diff > _PIPELINE_ATOL or sum_diff > _PIPELINE_ATOL:
                failures.append(f"pipeline {where} gate={diff} sum={sum_diff}")
        elif not torch.equal(got, ref) or not torch.equal(summed, reduced):
            failures.append(f"exact {where} gate={diff} sum={sum_diff}")

        gathered = [torch.empty_like(got) for _ in range(_WORLD)]
        dist.all_gather(gathered, got.contiguous())
        if rank == 0 and not torch.equal(gathered[0], gathered[1]):
            failures.append(f"ranks disagree {where}")

    if not TP_PEER_PARTIALS.inited or not TP_PEER_PARTIALS.calls:
        failures.append(
            f"peer partials never engaged (inited={TP_PEER_PARTIALS.inited} "
            f"failed={TP_PEER_PARTIALS.failed})"
        )

    denoise_diff = _tiny_image_denoise(rank)
    if denoise_diff is not None:
        failures.append(denoise_diff)

    # the denoise toggle must not leak into a later caller in this process
    envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS = True

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(
            f"H3_TP2_GEMM_AR {'FAIL' if verdict.item() else 'PASS'} "
            f"(calls={TP_PEER_PARTIALS.calls})",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


def _build_cuda_tiny_model(
    *, hidden: int, heads: int, head_dim: int, ffn: int
) -> torch.nn.Module:
    import dataclasses

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
        MiniMaxH3DiTConfig,
    )
    from sglang.multimodal_gen.runtime.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTModel
    from sglang.multimodal_gen.test.unit.test_minimax_h3_image_multi_gpu import (
        TEXT_DIM,
        _randn,
    )

    arch = dataclasses.replace(
        MiniMaxH3DiTArchConfig(),
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=hidden,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        ffn_hidden_size=ffn,
        text_dim=TEXT_DIM,
        timestep_input_dim=16,
        time_embed_hidden_size=32,
        time_embed_dim=16,
        adaln_out_features=18 * hidden,
        final_adaln_out_features=2 * hidden,
        rope_inv_freq_len=16,
        qkv_checkpoint_grouped=False,
    )
    model = MiniMaxH3DiTModel(MiniMaxH3DiTConfig(arch_config=arch), hf_config={}).eval()
    with torch.no_grad():
        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                name = f"{module_name}.{param_name}" if module_name else param_name
                shape = list(param.shape)
                if isinstance(module, ColumnParallelLinear):
                    shape[0] *= _WORLD
                elif isinstance(module, RowParallelLinear) and param_name == "weight":
                    shape[1] *= _WORLD
                values = _randn(name, *shape, scale=0.05)
                if name.endswith("norm.weight") or name.endswith("norm_q.weight"):
                    values = values + 1.0
                values = values.to(param.dtype)
                loader = getattr(param, "weight_loader", None)
                if loader is None:
                    param.copy_(values)
                else:
                    loader(param, values)
        length = model.rope.inv_freq.numel()
        model.rope.inv_freq.copy_(
            1.0 / (10000 ** (torch.arange(0, 2 * length, 2).float() / (2 * length)))
        )
    return model.cuda()


def _tiny_image_denoise(rank: int) -> str | None:
    """One-layer image loop, peer partials off then on.

    Exact quality keeps a single GEMM. Lossless mounts the fused norm; the tiny
    sequence stays under the split-M threshold, so that path is also one GEMM.
    """
    from sglang.kernels.ops.diffusion import MINIMAX_H3_NORM_MODULATE
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
        TP_PEER_PARTIALS,
    )
    from sglang.multimodal_gen.runtime.layers.attention.selector import (
        global_force_attn_backend_context_manager,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        minimax_h3_image_denoise_loop,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.test.unit.test_minimax_h3_image_multi_gpu import (
        SIGMAS,
        _case_inputs,
    )

    # head_dim 64 is a width the fused QK-norm kernel accepts; the CPU tiny
    # arch's 16 is not. hidden = heads * head_dim, and heads splits across TP2.
    model = _build_cuda_tiny_model(hidden=128, heads=2, head_dim=64, ffn=256)
    positive, initial_rows, anchors = _case_inputs("t2i")

    def run() -> torch.Tensor:
        with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
            return minimax_h3_image_denoise_loop(
                model=model,
                positive=positive,
                initial_video_rows=initial_rows,
                keyframe_cond_rows=anchors,
                sigmas=SIGMAS,
                device=torch.device("cuda"),
            ).detach()

    envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS = False
    run()
    ref_a = run()
    ref_b = run()
    noise = (ref_a.float() - ref_b.float()).abs().max().item()
    envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS = True
    calls = TP_PEER_PARTIALS.calls
    got = run()
    if TP_PEER_PARTIALS.calls == calls or not TP_PEER_PARTIALS.inited:
        return "denoise never engaged peer partials"
    err = (got.float() - ref_b.float()).abs().max().item()
    if err > noise:
        return f"exact denoise err={err} run_noise={noise}"

    if not MINIMAX_H3_NORM_MODULATE.mount(model):
        return "norm fusion did not mount"
    envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS = False
    lossless_ref = run()
    envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS = True
    lossless = run()
    MINIMAX_H3_NORM_MODULATE.unmount(model)
    lossless_err = (lossless.float() - lossless_ref.float()).abs().max().item()
    # Tiny sequences stay under the pipeline threshold, so the fused norm path
    # is one GEMM and should match the all-reduce byte for byte.
    if lossless_err != 0:
        return f"lossless denoise err={lossless_err}"
    if rank == 0:
        print(
            f"denoise exact_err={err} run_noise={noise} lossless_err={lossless_err}",
            flush=True,
        )
    return None


class TestH3Tp2GemmAllReduceFusion(unittest.TestCase):
    def test_chunk_bounds_cover_the_image_row_counts(self):
        from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
            _chunk_bounds,
        )

        for rows in (3072, 4096, 8000, 8192, 16640, 21000):
            bounds = _chunk_bounds(rows)
            self.assertEqual(bounds[0], 0)
            self.assertEqual(bounds[-1], rows)
            self.assertGreaterEqual(len(bounds), 3)
            self.assertTrue(all(b % 256 == 0 for b in bounds[:-1]))
            self.assertTrue(all(b > a for a, b in zip(bounds, bounds[1:])))
            self.assertGreaterEqual(bounds[-1] - bounds[-2], 256)

    def test_tp2_partials_match_the_unfused_epilogue(self):
        if not current_platform.is_cuda():
            self.skipTest("TP peer partials are unavailable on this platform")
        if torch.cuda.device_count() < _WORLD:
            self.skipTest(f"needs {_WORLD} GPUs")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={_WORLD}",
                "--master-port=29641",
                __file__,
                "--worker",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        print(proc.stdout[-4000:])
        if proc.returncode != 0:
            print(proc.stderr[-4000:], file=sys.stderr)
        if "SKIP" in proc.stdout:
            self.skipTest(proc.stdout)
        self.assertEqual(proc.returncode, 0, "H3 TP2 GEMM+all-reduce fusion diverged")
        self.assertIn("H3_TP2_GEMM_AR PASS", proc.stdout)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker())
    unittest.main()
