# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Caption-to-embedding key mappings shared by dataset configuration and workers.

Keep these mappings in a dependency-light leaf module rather than in
``data_sources.data_registration``. Spawned Lance DataLoader workers import the
image augmentor modules; importing a shared constant from ``data_registration``
would also pull WebDataset registration code and its transitive dependencies
into every worker. Registration and augmentor code can instead import this
module without coupling the Lance runtime import path to WebDataset setup.

The current Lance JSON-caption pipeline does not dereference this mapping, but
it still imports the image augmentor module that also serves embedding-backed
WebDataset pipelines.
"""


# embeddings are packed together. Need to clean data to reduce entropy.
_CAPTION_EMBEDDING_KEY_MAPPING_IMAGES: dict[str, str] = {
    "ai_v3p1": "ai_v3p1",
    "qwen2p5_7b_v4": "qwen2p5_7b_v4",
    "prompts": "qwen2p5_7b_v4",
}
