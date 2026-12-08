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

"""Configuration definitions for tokenizer training.

This module contains LazyCall configuration structures:
    - base/: Base configuration definitions
        - autoencoder: AutoencoderKL network configs
        - data: Data loading and preprocessing configs
        - loss: Loss function configs
        - metric: Evaluation metric configs
        - model: TokenizerModel wrapper configs
    - experiment/: Experiment-specific configurations that compose base configs
        - siglip2_so400m_video_s1_tokenizer: SigLIP2 SO400M video tokenizer S1

Import concrete config modules directly:
    from projects.cosmos3.tokenizer.uniae.configs.base import (
        SigLIP2_SO400M_Video_Autoencoder,
        SigLIP2_SO400M_Loss,
    )
    from projects.cosmos3.tokenizer.uniae.configs.experiment import siglip2_so400m_video_s1_tokenizer
"""

# Keep this initializer dependency-light. Launcher modules under
# ``configs.experiment`` can be imported on login nodes before optional config
# dependencies such as iopath are installed, so base/experiment modules should
# be imported explicitly by consumers.
