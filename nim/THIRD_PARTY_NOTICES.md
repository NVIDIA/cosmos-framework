# Third-party notices

The following modules in `cosmos3_serving/streaming/` carry the copyright of
contributors to the vLLM project and are licensed under the
[Apache License, Version 2.0](licenses/Apache-2.0.txt).

- `__init__.py`
- `chunking.py`
- `protocol.py`
- `serving.py`
- `session.py`

The upstream code comes from the
[vLLM streaming frontend](https://github.com/vllm-project/vllm/pull/53879)
under `vllm/entrypoints/openai/streaming/`. The Cosmos3 adaptation integrates
the frontend with the Reasoner and adds multi-session admission in `serving.py`.
