import pytest
import tempfile
import json
from pathlib import Path
from omegaconf import OmegaConf
from chitu.schemas import ServeConfig, ServeConfigRules
from chitu.schemas.utils import ModelConfigResolver


def test_type_validation():
    config = ServeConfig()
    omega_config = OmegaConf.structured(config)

    with pytest.raises(Exception):
        omega_config.serve.port = "invalid_port_string"

    with pytest.raises(Exception):
        omega_config.debug.skip_model_load = "not_a_boolean"

    with pytest.raises(Exception):
        omega_config.infer.seed = "not_a_float"


class TestServeConfigRules:
    @pytest.fixture
    def callback(self):
        return ServeConfigRules()

    @pytest.fixture
    def config(self):
        return OmegaConf.create(
            {
                "models": {
                    "name": "Qwen3-32B",
                    "type": "hf-llama",
                    "tokenizer_type": "hf",
                    "n_heads": 64,
                    "n_kv_heads": 8,
                },
                "serve": {"port": 21002, "default_max_new_tokens": 1024},
                "infer": {
                    "num_blocks": 2,
                    "attn_type": "flash_attn",
                    "op_impl": "torch",
                    "bind_process_to_cpu": "auto",
                    "bind_thread_to_cpu": "physical_core",
                    # The callback runs on a fully composed configuration, so every
                    # field it reads must be present here as well.
                    "tp_size": 1,
                    "dcp_size": 1,
                    "mla_absorb": "none",
                    "latent_tp": "replicated",
                    "pcp_layout": "interleaved",
                    "dense_mla_cp_layout": "contiguous",
                    "linear_checkpoint_interval": None,
                    "raise_lower_bit_float_to": None,
                },
                "logging": {"level": "INFO", "loggers": {}},
                "scheduler": {"type": "prefill_first"},
                "multi_inst": {
                    "inst_id": 0,
                    "n_insts": 1,
                    "role": "prefill_and_decode",
                    "router": {"is_router": False},
                },
            }
        )

    def test_valid_num_blocks(self, callback, config):
        callback.on_job_start(config=config)

    def test_invalid_num_blocks(self, callback, config):
        config.infer.num_blocks = -2
        with pytest.raises(SystemExit) as exc_info:
            callback.on_job_start(config=config)
        assert exc_info.value.code == 1

    def test_invalid_attn_type(self, callback, config):
        config.infer.attn_type = "not_in_valid_range"
        with pytest.raises(SystemExit) as exc_info:
            callback.on_job_start(config=config)
        assert exc_info.value.code == 1

    @pytest.mark.parametrize(
        "raise_to", [None, "float8_e4m3fn", "bfloat16", "float16", "float32"]
    )
    def test_valid_raise_lower_bit_float_to(self, callback, config, raise_to):
        config.infer.raise_lower_bit_float_to = raise_to
        callback.on_job_start(config=config)

    def test_invalid_raise_lower_bit_float_to(self, callback, config):
        config.infer.raise_lower_bit_float_to = "float4_e2m1"
        with pytest.raises(SystemExit) as exc_info:
            callback.on_job_start(config=config)
        assert exc_info.value.code == 1

    def test_router_requires_multiple_instances(self, callback, config):
        config.multi_inst.router.is_router = True
        with pytest.raises(SystemExit) as exc_info:
            callback.on_job_start(config=config)
        assert exc_info.value.code == 1

    def test_resolve_config_value(self, callback, config):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_data = {
                "head_dim": 128,
            }

            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f)

            config.models.ckpt_dir = temp_dir
            config.models.n_heads = "$(config.json:head_dim)"
            model_resolver = ModelConfigResolver()
            config.models = model_resolver.process_config_dict(
                config.models, config.models.ckpt_dir
            )
            assert config.models.n_heads != 64
            assert config.models.n_heads == 128
