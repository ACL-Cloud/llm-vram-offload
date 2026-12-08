"""Tests for offload.py. Run from the repository root: python3 -m unittest -v"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import offload  # noqa: E402
from gguf_writer import ARRAY, BOOL, STRING, U32, F32, build_gguf  # noqa: E402

F32_T, F16_T, Q8_0_T, Q4_K_T, Q6_K_T, MXFP4_T = 0, 1, 8, 12, 14, 39


def moe_model(tied=False, with_tokens=True):
    md = [
        ("general.architecture", STRING, "qwen3moe"),
        ("general.name", STRING, "Tiny MoE"),
        ("general.alignment", U32, 32),
        ("qwen3moe.block_count", U32, 2),
        ("qwen3moe.context_length", U32, 4096),
        ("qwen3moe.embedding_length", U32, 256),
        ("qwen3moe.attention.head_count", U32, 4),
        ("qwen3moe.attention.head_count_kv", U32, 2),
        ("qwen3moe.expert_count", U32, 4),
        ("qwen3moe.expert_used_count", U32, 2),
        ("qwen3moe.rope.freq_base", F32, 1e6),
        ("general.file_type", U32, 15),
    ]
    if with_tokens:
        md.append(("tokenizer.ggml.tokens", ARRAY, (STRING, [f"t{i}" for i in range(5000)])))
    t = [("token_embd.weight", [256, 5000], Q8_0_T, 1_360_000)]
    if not tied:
        t.append(("output.weight", [256, 5000], Q6_K_T, 1_050_000))
    t.append(("output_norm.weight", [256], F32_T, 1024))
    for i in range(2):
        p = f"blk.{i}."
        t += [
            (p + "attn_q.weight", [256, 512], F16_T, 262_144),
            (p + "attn_k.weight", [256, 128], F16_T, 65_536),
            (p + "attn_v.weight", [256, 128], F16_T, 65_536),
            (p + "attn_output.weight", [512, 256], F16_T, 262_144),
            (p + "attn_norm.weight", [256], F32_T, 1024),
            (p + "ffn_gate_inp.weight", [256, 4], F32_T, 4096),
            (p + "ffn_gate_exps.weight", [256, 128, 4], Q4_K_T, 73_728),
            (p + "ffn_up_exps.weight", [256, 128, 4], Q4_K_T, 73_728),
            (p + "ffn_down_exps.weight", [256, 128, 4], MXFP4_T, 69_632),
        ]
    return md, t


class TestHardwareJson(unittest.TestCase):
    def test_constants_match_json(self):
        with open(ROOT / "data" / "hardware.json") as f:
            self.assertEqual(json.load(f), offload.HARDWARE)


class TestGGUF(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def test_header_and_sizes(self):
        md, t = moe_model()
        path = self.write("tiny.gguf", build_gguf(md, t))
        info = offload.read_gguf(path)
        self.assertEqual(info["version"], 3)
        meta = info["metadata"]
        self.assertEqual(meta["general.architecture"], "qwen3moe")
        self.assertEqual(meta["qwen3moe.block_count"], 2)
        self.assertAlmostEqual(meta["qwen3moe.rope.freq_base"], 1e6)
        self.assertIsInstance(meta["tokenizer.ggml.tokens"], offload.ArraySummary)
        self.assertEqual(len(meta["tokenizer.ggml.tokens"]), 5000)
        self.assertEqual(len(info["tensors"]), len(t))
        for (name, dims, gtype, nbytes), got in zip(t, info["tensors"]):
            self.assertEqual(got["name"], name)
            self.assertEqual(got["dims"], dims)
            self.assertEqual(got["size"], nbytes, name)
        self.assertEqual(info["data_offset"] % 32, 0)

    def test_spec_from_gguf(self):
        md, t = moe_model()
        info = offload.read_gguf(self.write("tiny.gguf", build_gguf(md, t)))
        s = offload.spec_from_gguf(info, name="tiny")
        self.assertEqual(s["arch"], "qwen3moe")
        self.assertEqual(s["n_layer"], 2)
        self.assertEqual(s["n_vocab"], 5000)
        self.assertEqual(s["quant"], "Q4_K_M")
        self.assertEqual(s["moe"], {"experts": 4, "used": 2})
        self.assertEqual(s["bytes"]["embd"], 1_360_000)
        self.assertEqual(s["bytes"]["output"], 1_050_000)
        self.assertEqual(s["bytes"]["other"], 1024)
        layer = 262_144 * 2 + 65_536 * 2 + 1024 + 4096 + 73_728 * 2 + 69_632
        self.assertEqual(s["bytes"]["layers"], 2 * layer)
        self.assertEqual(s["bytes"]["experts"], 2 * (73_728 * 2 + 69_632))
        self.assertFalse(s["output_tied"])
        self.assertEqual(s["kv"]["full_layers"], 2)
        self.assertEqual((s["kv"]["full_k"], s["kv"]["full_v"]), (128, 128))
        self.assertEqual(s["kv"]["swa_layers"], 0)
        # params: experts 3 x 131072 per layer, half of them active (2 of 4)
        exp = 2 * 3 * 256 * 128 * 4
        total = sum(math.prod(d) for _, d, _, _ in t)
        self.assertAlmostEqual(s["params_b"], round(total / 1e9, 2))
        self.assertAlmostEqual(s["active_b"], round((total - 256 * 5000 - exp / 2) / 1e9, 2))

    def test_tied_output_and_swa_pattern(self):
        md, t = moe_model(tied=True)
        md += [("qwen3moe.attention.sliding_window", U32, 128),
               ("qwen3moe.attention.sliding_window_pattern", ARRAY, (BOOL, [True, False]))]
        s = offload.spec_from_gguf(offload.read_gguf(self.write("t.gguf", build_gguf(md, t))))
        self.assertTrue(s["output_tied"])
        self.assertEqual(s["bytes"]["output"], s["bytes"]["embd"])
        self.assertEqual(s["kv"]["swa_layers"], 1)
        self.assertEqual(s["kv"]["full_layers"], 1)
        self.assertEqual(s["kv"]["swa_window"], 128)

    def test_mla_and_recurrent_layers(self):
        md = [("general.architecture", STRING, "hyb"), ("hyb.block_count", U32, 3),
              ("hyb.embedding_length", U32, 64), ("hyb.ssm.conv_kernel", U32, 4),
              ("hyb.ssm.inner_size", U32, 128), ("hyb.ssm.state_size", U32, 32),
              ("hyb.ssm.group_count", U32, 2)]
        t = [("token_embd.weight", [64, 10], F32_T, 2560),
             ("blk.0.attn_qkv.weight", [64, 192], F32_T, 49152),  # linear attention
             ("blk.0.ssm_a", [4], F32_T, 16),
             ("blk.1.attn_kv_a_mqa.weight", [64, 96], F32_T, 24576),  # MLA latent
             ("blk.2.attn_k.weight", [64, 32], F32_T, 8192)]  # V shares K (k_eq_v)
        s = offload.spec_from_gguf(offload.read_gguf(self.write("h.gguf", build_gguf(md, t))))
        self.assertTrue(s["output_tied"])
        self.assertEqual(s["n_vocab"], 10)
        self.assertEqual(s["kv"]["full_layers"], 2)
        self.assertEqual(s["kv"]["full_k"], 96)
        self.assertEqual(s["kv"]["full_v"], 32)
        r = 3 * (128 + 2 * 2 * 32)
        self.assertEqual(s["state_bytes"], (r + 32 * 128) * 4)

    def test_partial_header_is_enough(self):
        md, t = moe_model()
        data = build_gguf(md, t)
        full = offload.read_gguf(io.BytesIO(data))
        part = offload.read_gguf(io.BytesIO(data[: full["data_offset"]]), file_size=len(data))
        self.assertEqual(part["tensors"], full["tensors"])

    def test_truncated_header(self):
        md, t = moe_model()
        data = build_gguf(md, t)
        with self.assertRaisesRegex(offload.GGUFError, "end of file"):
            offload.read_gguf(io.BytesIO(data[:20000]))

    def test_bad_magic_and_version(self):
        with self.assertRaisesRegex(offload.GGUFError, "magic"):
            offload.read_gguf(io.BytesIO(b"GGML" + b"\0" * 40))
        with self.assertRaisesRegex(offload.GGUFError, "version"):
            offload.read_gguf(io.BytesIO(b"GGUF" + (9).to_bytes(4, "little") + b"\0" * 16))

    def test_unknown_type_uses_offsets(self):
        md = [("general.architecture", STRING, "x"), ("x.block_count", U32, 1)]
        t = [("blk.0.a", [64], 99, 100), ("blk.0.b", [32], F32_T, 128)]
        data = build_gguf(md, t)
        info = offload.read_gguf(io.BytesIO(data), file_size=len(data))
        self.assertEqual(info["tensors"][0]["size"], 128)  # 100 padded to alignment 32
        self.assertEqual(info["tensors"][0]["type_name"], "type99")

    def test_cli_gguf_info(self):
        md, t = moe_model()
        path = self.write("tiny.gguf", build_gguf(md, t))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(offload.main(["gguf-info", path, "--tensors"]), 0)
        text = out.getvalue()
        self.assertIn("qwen3moe", text)
        self.assertIn("4 total, 2 used", text)
        self.assertIn("blk.1.ffn_down_exps.weight", text)

    def test_plan_from_gguf(self):
        md, t = moe_model()
        path = self.write("tiny.gguf", build_gguf(md, t))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = offload.main(["plan", "--gguf", path, "--vram", "8", "--gpu-bandwidth", "500",
                               "--ram", "16", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["plan"]["best"], "dense")  # tiny model fits: no reason to split
        self.assertEqual(data["llama_server"][:3], ["llama-server", "-m", path])


class TestVectors(unittest.TestCase):
    """Same inputs as the JS tests; offload.py must reproduce src/calc.js."""

    @classmethod
    def setUpClass(cls):
        with open(ROOT / "tests" / "vectors.json") as f:
            cls.vectors = json.load(f)["vectors"]
        cls.cat = offload.load_catalogue()

    def spec(self, model):
        if "id" in model:
            return offload.find_model(self.cat, model["id"])
        c = model["custom"]
        return offload.spec_from_params(
            c["paramsB"], c.get("quant", "Q4_K_M"), c.get("nLayer", 32), c.get("activeB"),
            c.get("experts", 0), c.get("used", 0))

    def assertClose(self, got, want, path):
        if isinstance(want, dict):
            self.assertIsInstance(got, dict, path)
            self.assertEqual(set(got), set(want), path)
            for k in want:
                self.assertClose(got[k], want[k], f"{path}.{k}")
        elif isinstance(want, list):
            self.assertEqual(len(got), len(want), path)
            for i, (g, w) in enumerate(zip(got, want)):
                self.assertClose(g, w, f"{path}[{i}]")
        elif isinstance(want, bool) or want is None or isinstance(want, str):
            self.assertEqual(got, want, path)
        else:
            self.assertTrue(math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-6),
                            f"{path}: {got} != {want}")

    def test_vectors(self):
        self.assertGreaterEqual(len(self.vectors), 15)
        for v in self.vectors:
            with self.subTest(v["name"]):
                spec = self.spec(v["model"])
                r = offload.plan(spec, v["hw"])
                e = v["expect"]
                got = {k: r[k] for k in ("weights_bytes", "kv_bytes", "compute_bytes",
                                         "vram_usable_bytes", "best", "swap_suggest_gib",
                                         "disk_ok", "warnings", "dense", "moe")}
                got["llama_args"] = offload.llama_args(spec, r, v["hw"], "model.gguf")
                got["ot"] = offload.ot_equivalent(spec, r)
                got["ollama_num_gpu"] = offload.ollama_num_gpu(spec, r)
                self.assertClose(got, e, v["name"])


class TestCalcProperties(unittest.TestCase):
    def setUp(self):
        self.cat = offload.load_catalogue()
        self.hw = {"gpus": 1, "vram_gib": 24, "gpu_gbs": 1000, "ram_gib": 64, "ram_gbs": 80,
                   "disk_free_gib": 500, "disk": "nvme", "ctx": 8192, "kv_type": "f16"}

    def test_catalogue_shape(self):
        self.assertRegex(self.cat["updated"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertGreaterEqual(len(self.cat["models"]), 18)
        for m in self.cat["models"]:
            with self.subTest(m["id"]):
                b = m["bytes"]
                w = b["embd"] + b["layers"] + b["other"] + (0 if m["output_tied"] else b["output"])
                # tensor bytes plus the GGUF header make up the file
                self.assertLess(w, m["file_bytes"])
                self.assertGreater(w, 0.97 * m["file_bytes"])
                self.assertLessEqual(b["experts"], b["layers"])
                self.assertEqual(bool(m["moe"]), b["experts"] > 0)

    def test_more_vram_never_slower(self):
        for m in self.cat["models"]:
            last = 0.0
            for vram in (0, 8, 12, 16, 24, 32, 48, 80, 96):
                hw = dict(self.hw, vram_gib=vram)
                r = offload.plan(m, hw)
                tps = r[r["best"]]["tps_low"]
                self.assertGreaterEqual(tps + 1e-9, last, f"{m['id']} at {vram} GiB")
                last = tps

    def test_more_ram_never_slower(self):
        for m in self.cat["models"]:
            last = 0.0
            for ram in (8, 16, 32, 64, 128, 256, 512):
                r = offload.plan(m, dict(self.hw, ram_gib=ram))
                tps = r[r["best"]]["tps_low"]
                self.assertGreaterEqual(tps + 1e-9, last, f"{m['id']} at {ram} GiB RAM")
                last = tps

    def test_bytes_add_up(self):
        for m in self.cat["models"]:
            r = offload.plan(m, self.hw)
            for p in (r["dense"], r["moe"]):
                if p is None:
                    continue
                dup = m["bytes"]["output"] if (m["output_tied"] and p["output_on_gpu"]) else 0
                self.assertAlmostEqual(p["gpu_weight_bytes"] + p["cpu_weight_bytes"],
                                       r["weights_bytes"] + dup, delta=1)
                self.assertAlmostEqual(p["gpu_kv_bytes"] + p["cpu_kv_bytes"], r["kv_bytes"], delta=1)
                used = p["gpu_weight_bytes"] + p["gpu_kv_bytes"]
                self.assertLessEqual(used, r["vram_usable_bytes"] + 1)

    def test_kv_cache_known_value(self):
        # Qwen3 32B: 64 layers x 8 KV heads x 128 dims, K and V, f16, 32768 tokens = 8 GiB
        m = offload.find_model(self.cat, "qwen3:32b")
        self.assertEqual(offload.kv_bytes(m, 32768, "f16", 512), 64 * 2 * 1024 * 2 * 32768)
        self.assertEqual(offload.kv_bytes(m, 32768, "f16", 512), 8 * offload.GIB)

    def test_swa_cache_is_capped(self):
        m = offload.find_model(self.cat, "gpt-oss:120b")
        a = offload.kv_bytes(m, 8192, "f16", 512)
        b = offload.kv_bytes(m, 16384, "f16", 512)
        # only the 18 full-attention layers grow with the context
        self.assertEqual(b - a, 18 * 1024 * 2 * 8192)

    def test_no_gpu(self):
        m = offload.find_model(self.cat, "llama3.2:3b")
        r = offload.plan(m, dict(self.hw, gpus=0, vram_gib=0))
        self.assertIsNone(r["moe"])
        self.assertEqual(r["dense"]["ngl"], 0)
        self.assertEqual(r["dense"]["gpu_weight_bytes"], 0)
        self.assertIn("-ngl", offload.llama_args(m, r, dict(self.hw, gpus=0)))

    def test_full_offload_uses_all(self):
        m = offload.find_model(self.cat, "qwen3:8b")
        r = offload.plan(m, self.hw)
        self.assertTrue(r["dense"]["full_gpu"])
        args = offload.llama_args(m, r, self.hw)
        self.assertEqual(args[args.index("-ngl") + 1], "all")
        self.assertEqual(offload.ollama_num_gpu(m, r), 999)

    def test_moe_prefers_expert_offload(self):
        m = offload.find_model(self.cat, "gpt-oss:120b")
        r = offload.plan(m, dict(self.hw, ctx=32768, kv_type="q8_0"))
        self.assertEqual(r["best"], "moe")
        p = r["moe"]
        self.assertEqual(p["ngl"], m["n_layer"] + 1)
        self.assertTrue(0 < p["n_cpu_moe"] < m["n_layer"])
        args = offload.llama_args(m, r, self.hw)
        self.assertIn("--n-cpu-moe", args)
        self.assertEqual(offload.ot_equivalent(m, r).count("|"), p["n_cpu_moe"] - 1)

    def test_custom_spec_matches_moe_identity(self):
        s = offload.spec_from_params(100, "Q8_0", 48, 10, 128, 8)
        bpw = offload.HARDWARE["quant_bpw"]["Q8_0"]
        e_params = s["bytes"]["experts"] * 8 / bpw
        embd_params = s["n_vocab"] * s["n_embd"]
        n_params = 100e9 - embd_params - e_params   # non-expert, without the input embedding
        self.assertAlmostEqual((n_params + e_params * 8 / 128) / 1e9, 10, delta=0.01)

    def test_bad_inputs(self):
        m = offload.find_model(self.cat, "qwen3:8b")
        with self.assertRaises(ValueError):
            offload.plan(m, dict(self.hw, kv_type="q5"))
        with self.assertRaises(ValueError):
            offload.plan(m, dict(self.hw, gpu_gbs=0))
        with self.assertRaises(ValueError):
            offload.spec_from_params(7, "Q9")


class TestDetectAndSwap(unittest.TestCase):
    def test_parse_meminfo(self):
        text = "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\nSwapTotal:     0 kB\n"
        m = offload.parse_meminfo(text)
        self.assertAlmostEqual(m["ram_gib"], 65536000 * 1024 / offload.GIB)
        self.assertEqual(m["swap_total_gib"], 0)

    def test_parse_nvidia_smi(self):
        g = offload.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564, 23000\nbad line\n")
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0]["name"], "NVIDIA GeForce RTX 4090")
        self.assertAlmostEqual(g[0]["vram_gib"], 24564 / 1024)

    def test_size_parse(self):
        self.assertEqual(offload.parse_size_gib("32G"), 32)
        self.assertEqual(offload.parse_size_gib("64GiB"), 64)
        self.assertEqual(offload.parse_size_gib("1T"), 1024)
        with self.assertRaises(Exception):
            offload.parse_size_gib("lots")

    def run_swap(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = offload.main(["swap", *argv])
        return rc, out.getvalue(), err.getvalue()

    def test_swap_dry_run_prints_commands(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "swapfile")
            with mock.patch("subprocess.run") as run:
                rc, out, _ = self.run_swap("--size", "16G", "--path", path)
            run.assert_not_called()
        self.assertEqual(rc, 0)
        self.assertIn(f"sudo fallocate -l 16G {path}", out)
        self.assertIn("mkswap", out)
        self.assertIn("dry run", out)

    def test_swap_never_reuses_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "swapfile")
            open(path, "w").close()
            rc, out, _ = self.run_swap("--size", "4G", "--path", path)
        self.assertIn(f"{path}2", out)
        self.assertNotIn(f"fallocate -l 4G {path} ", out)

    def test_swap_apply_refused_off_linux(self):
        with mock.patch.object(sys, "platform", "darwin"), mock.patch("subprocess.run") as run:
            rc, _, err = self.run_swap("--size", "4G", "--path", "/nonexistent-dir/swapfile", "--apply", "-y")
        self.assertEqual(rc, 2)
        self.assertIn("only works on Linux", err)
        run.assert_not_called()

    def test_swap_apply_refused_without_disk(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"), \
                mock.patch("subprocess.run") as run:
            rc, _, err = self.run_swap("--size", "999999G", "--path", os.path.join(d, "sw"), "--apply", "-y")
        self.assertEqual(rc, 2)
        self.assertIn("Not enough free disk", err)
        run.assert_not_called()

    def test_swap_apply_asks_first(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"), \
                mock.patch("subprocess.run") as run, mock.patch("builtins.input", return_value="n"):
            rc, out, _ = self.run_swap("--size", "1G", "--path", os.path.join(d, "sw"), "--apply")
        self.assertEqual(rc, 1)
        self.assertIn("Cancelled", out)
        run.assert_not_called()

    def test_help_mentions_web(self):
        h = offload.build_parser().format_help()
        self.assertIn(offload.WEB_URL, h)


class TestCliPlan(unittest.TestCase):
    def test_plan_catalogue_text(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = offload.main(["plan", "--model", "gpt-oss:120b", "--gpu", "rtx4090", "--ram", "64",
                               "--ctx", "32768"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("llama-server -m /path/to/gpt-oss-120b.gguf -c 32768 -ngl all --n-cpu-moe", text)
        self.assertIn("PARAMETER num_gpu", text)
        self.assertIn("tokens/s", text)

    def test_plan_custom(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = offload.main(["plan", "--params", "70", "--layers", "80", "--vram", "24",
                               "--gpu-bandwidth", "900", "--ram", "16", "--disk", "sata"])
        self.assertEqual(rc, 0)
        self.assertIn("paged from disk", out.getvalue())
        self.assertIn("sudo mkswap", out.getvalue())

    def test_unknown_model(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(offload.main(["plan", "--model", "nope:1b"]), 2)
        self.assertIn("unknown model", err.getvalue())


if __name__ == "__main__":
    unittest.main()
