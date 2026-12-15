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

The following tests also carry the vLLM contributors’ copyright and are licensed
under Apache-2.0.

- `tests/streaming/test_streaming_encoder_storage.py`
- `tests/streaming/test_streaming_output_history.py`
- `tests/streaming/test_streaming_reprefill_transcript.py`
- `tests/test_evs_mrope_patch.py`
