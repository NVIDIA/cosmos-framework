# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generate relocatable Hugging Face and vLLM audio code beside safetensors."""

import ast
import hashlib
import json
from pathlib import Path

# Top-level packages that exist only in the repository checkout (the installed packages/cosmos3 is ``cosmos3``).
_REPOSITORY_ROOTS = frozenset({"projects", "imaginaire", "cosmos3"})


def package_audio_code(directory: Path) -> None:
    """Package inference code without importing or copying any tensor payloads."""
    reasoner = Path(__file__).parent
    audio_source = reasoner.resolve().parents[1] / "model/reasoner"
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    if "cosmos_audio" not in config:
        raise ValueError("Audio code packaging requires the exported cosmos_audio configuration")
    replacements = {
        "cosmos_framework.model.reasoner.audio.projector": ".audio_runtime",
        "cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio": ".audio_runtime",
        "cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio": ".audio_runtime",
        "cosmos_framework.tools.reasoner.hf_audio.configuration_cosmos": ".configuration_cosmos",
        "cosmos_framework.tools.reasoner.audio_export": ".audio_runtime",
    }
    sources = {
        "configuration_cosmos.py": reasoner / "hf_audio/configuration_cosmos.py",
        "modeling_cosmos.py": reasoner / "hf_audio/modeling_cosmos.py",
        "processing_cosmos.py": reasoner / "hf_audio/processing_cosmos.py",
        "vllm_audio.py": reasoner / "audio_vllm/model.py",
    }
    modules: dict[str, str] = {}
    for name, source in sources.items():
        text = source.read_text()
        for original, relative in replacements.items():
            text = text.replace("from " + original + " import", "from " + relative + " import")
        if "from projects." in text or "from imaginaire." in text:
            raise ValueError(f"Unbundled repository dependency in {name}")
        compile(text, name, "exec")
        modules[name] = text
    # Generate the frontend from the converter's exact implementation, including shape comments.
    exporter = (reasoner / "audio_export.py").read_text()
    frontend = next(
        node
        for node in ast.parse(exporter).body
        if isinstance(node, ast.FunctionDef) and node.name == "extract_audio_features"
    )
    frontend_code = ast.get_source_segment(exporter, frontend)
    assert frontend_code is not None  # The parsed function belongs to this exact source string.
    runtime: list[str] = []
    # One sibling runtime keeps the remote-code dependency closure one level deep.
    # Transformers4's local-folder cache only copies direct relative imports.
    for source in (
        audio_source / "audio/projector.py",
        audio_source / "qwen3_omni_audio/configuration_qwen3_omni_audio.py",
        # The shadow owner of get_qwen3_omni_audio_output_lengths, which legacy defines inline in qwen3_omni_audio.py
        # (manifest move to utils/audio/qwen3_omni_lengths.py); bundled ahead of its importer, as legacy bundles it.
        audio_source.parents[1] / "utils/audio/qwen3_omni_lengths.py",
        audio_source / "qwen3_omni_audio/qwen3_omni_audio.py",
    ):
        text = source.read_text()
        removed: set[int] = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("projects."):
                assert node.end_lineno is not None  # Parsed import nodes always have an end location.
                removed.update(range(node.lineno - 1, node.end_lineno))
        runtime.append("\n".join(line for index, line in enumerate(text.splitlines()) if index not in removed))
    runtime.append(
        '"""The exact training-compatible audio frontend shipped by the converter."""\n\n'
        "import numpy as np\nimport torch\nfrom transformers import WhisperFeatureExtractor\n" + frontend_code + "\n"
    )
    modules["audio_runtime.py"] = "\n\n".join(runtime)
    # The export is loaded outside the repository: no generated module may import a repository namespace.
    for name, text in modules.items():
        for node in ast.walk(ast.parse(text)):
            imported = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom) and node.level == 0
                else []
            )
            if any(module.split(".")[0] in _REPOSITORY_ROOTS for module in imported):
                raise ValueError(f"Unbundled repository dependency in {name}: {', '.join(imported)}")
    for name, text in modules.items():
        (directory / name).write_text(text)
    # Hugging Face remote-code imports are package-relative by convention, so copying
    # the folder also copies its complete dependency closure into the HF module cache.
    auto_map = {
        "AutoConfig": "configuration_cosmos.CosmosQwen3VLMoeAudioConfig",
        "AutoModelForImageTextToText": "modeling_cosmos.CosmosQwen3VLMoeAudioForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_cosmos.CosmosQwen3VLMoeAudioForConditionalGeneration",
        "AutoProcessor": "processing_cosmos.CosmosQwen3VLMoeAudioProcessor",
    }
    config["auto_map"] = auto_map
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    processor_path = directory / "processor_config.json"
    processor = json.loads(processor_path.read_text()) if processor_path.exists() else {}
    processor.update(
        processor_class="CosmosQwen3VLMoeAudioProcessor", auto_map={"AutoProcessor": auto_map["AutoProcessor"]}
    )
    processor_path.write_text(json.dumps(processor, indent=2) + "\n")

    template_path = directory / "chat_template.jinja"
    native_path = directory / "chat_template.vlm.jinja"
    if not native_path.exists():
        native_path.write_bytes(template_path.read_bytes())
    template = native_path.read_text()
    marker = "{%- elif content.type == 'video' or 'video' in content %}"
    if marker not in template:
        raise ValueError("Audio export requires the native Qwen multimodal chat template")
    template = template.replace(
        marker,
        "{%- elif content.type in ['audio', 'input_audio', 'audio_url'] or 'audio' in content or 'input_audio' in content or 'audio_url' in content %}<audio_start><audio_pad><audio_end>"
        + marker,
    )
    template_path.write_text(template)
    (directory / "chat_template.json").write_text(json.dumps({"chat_template": template}, indent=2) + "\n")
    tokenizer_path = directory / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text())
    # HF5 reads the HF4 spelling too; HF4 cannot read HF5's list-valued field.
    if isinstance(tokenizer.get("extra_special_tokens"), list):
        tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens")
    tokenizer["chat_template"] = template
    tokenizer_path.write_text(json.dumps(tokenizer, indent=2) + "\n")
    # HF5 may prefer the embedded processor template over the standalone Jinja.
    if "chat_template" in processor:
        processor["chat_template"] = template
        processor_path.write_text(json.dumps(processor, indent=2) + "\n")

    # The installed general plugin is also entirely built from this exported folder.
    plugin = directory / "vllm_audio_plugin"
    plugin.mkdir(exist_ok=True)
    for name in ("vllm_audio.py", "audio_runtime.py"):
        (plugin / name).write_text(modules[name])
    (plugin / "__init__.py").write_text(
        '"""Register the audio architecture from this self-contained export."""\n\n'
        "def register() -> None:\n"
        "    from vllm import ModelRegistry\n"
        "    ModelRegistry.register_model(\n"
        '        "CosmosQwen3VLMoeAudioForConditionalGeneration",\n'
        '        "cosmos_reasoner_audio_vllm.vllm_audio:CosmosQwen3VLMoeAudioForConditionalGeneration",\n'
        "    )\n"
    )
    (plugin / "pyproject.toml").write_bytes((reasoner / "audio_vllm/pyproject.toml").read_bytes())
    (directory / "requirements-audio.txt").write_text(
        "torch\ntorchvision\npillow\ntransformers>=4.57.1,<6\nnumpy\ntokenizers\nsoundfile\nlibrosa\n"
    )
    (directory / "README-audio.md").write_text(
        "# Cosmos Qwen3-VL audio export\n\n"
        "Copy this entire directory, including Python files. Install requirements-audio.txt.\n"
        "Load AutoProcessor and AutoModelForImageTextToText with trust_remote_code=True.\n"
        "Pass16kHz mono waveforms through processor(text=rendered_prompt,audio=waveforms,return_tensors='pt').\n"
        "Audio uses separate <audio_start><audio_pad><audio_end> spans; video audio is not extracted automatically.\n\n"
        "For vLLM0.31: pip install --no-deps ./vllm_audio_plugin, then serve this directory normally.\n"
        "No imaginaire repository or repository PYTHONPATH is needed.\n"
    )
    # Local pip installs can leave build and egg-info directories beside these generated files.
    files = [directory / name for name in modules] + [
        plugin / name for name in ("vllm_audio.py", "audio_runtime.py", "__init__.py", "pyproject.toml")
    ]
    manifest = {
        "format_version": 1,
        "auto_map": auto_map,
        "repository_imports_required": False,
        "native_vlm_template_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "files": {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }
    (directory / "audio_code_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
