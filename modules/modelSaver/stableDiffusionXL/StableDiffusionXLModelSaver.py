import copy
import json
import os.path
from pathlib import Path

from modules.model.StableDiffusionXLModel import StableDiffusionXLModel
from modules.modelSaver.mixin.DtypeModelSaverMixin import DtypeModelSaverMixin
from modules.util.convert.convert_sdxl_diffusers_to_ckpt import convert_sdxl_diffusers_to_ckpt
from modules.util.enum.ModelFormat import ModelFormat

import torch

import yaml
from safetensors.torch import save_file


class StableDiffusionXLModelSaver(
    DtypeModelSaverMixin,
):
    def __init__(self):
        super().__init__()

    def __save_diffusers(
            self,
            model: StableDiffusionXLModel,
            destination: str,
            dtype: torch.dtype | None,
    ):
        # Copy the model to cpu by first moving the original model to cpu. This preserves some VRAM.
        pipeline = model.create_pipeline(use_original_tokenizers=True)
        pipeline.to("cpu")

        if dtype is not None:
            save_pipeline = copy.deepcopy(pipeline)
            save_pipeline.to(device="cpu", dtype=dtype, silence_dtype_warnings=True)
        else:
            save_pipeline = pipeline

        os.makedirs(Path(destination).absolute(), exist_ok=True)
        save_pipeline.save_pretrained(destination)
        self.__write_slow_tokenizer_files(destination)

        if dtype is not None:
            del save_pipeline

    @staticmethod
    def __write_slow_tokenizer_files(destination: str):
        #save_pretrained only writes tokenizer.json when the loaded tokenizer is a
        #fast one; the diffusers loader (CLIPTokenizer.from_pretrained) needs the
        #slow files too - regenerate them from tokenizer.json
        for tokenizer_dir in Path(destination).glob("tokenizer*"):
            vocab_file = tokenizer_dir / "vocab.json"
            json_file = tokenizer_dir / "tokenizer.json"
            if not tokenizer_dir.is_dir() or vocab_file.exists() or not json_file.exists():
                continue
            model = json.loads(json_file.read_text()).get("model", {})
            vocab, merges = model.get("vocab"), model.get("merges")
            if vocab is None:
                continue
            vocab_file.write_text(json.dumps(vocab, indent=2))
            if merges is not None:
                lines = [" ".join(m) if isinstance(m, (list, tuple)) else m for m in merges]
                (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n" + "\n".join(lines) + "\n")

    def __save_safetensors(
            self,
            model: StableDiffusionXLModel,
            destination: str,
            dtype: torch.dtype | None,
    ):
        state_dict = convert_sdxl_diffusers_to_ckpt(
            model.vae.state_dict(),
            model.unet.state_dict(),
            model.text_encoder_1.state_dict(),
            model.text_encoder_2.state_dict(),
            model.noise_scheduler,
            model.checkpoint_diffusers_to_original(),
        )
        save_state_dict = self._convert_state_dict_dtype(state_dict, dtype)
        self._convert_state_dict_to_contiguous(save_state_dict)

        os.makedirs(Path(destination).parent.absolute(), exist_ok=True)

        save_file(save_state_dict, destination, self._create_safetensors_header(model, save_state_dict))

        yaml_name = os.path.splitext(destination)[0] + '.yaml'
        with open(yaml_name, 'w', encoding='utf8') as f:
            yaml.dump(model.sd_config, f, default_flow_style=False, allow_unicode=True)

    def __save_internal(
            self,
            model: StableDiffusionXLModel,
            destination: str,
    ):
        self.__save_diffusers(model, destination, None)

    def save(
            self,
            model: StableDiffusionXLModel,
            output_model_format: ModelFormat,
            output_model_destination: str,
            dtype: torch.dtype | None,
    ):
        match output_model_format:
            case ModelFormat.DIFFUSERS:
                self.__save_diffusers(model, output_model_destination, dtype)
            case ModelFormat.LEGACY_SAFETENSORS | ModelFormat.ORIGINAL_SINGLE_FILE:
                self.__save_safetensors(model, output_model_destination, dtype)
            case ModelFormat.INTERNAL:
                self.__save_internal(model, output_model_destination)
            case _:
                raise NotImplementedError(f"Unsupported output format: {output_model_format}")
