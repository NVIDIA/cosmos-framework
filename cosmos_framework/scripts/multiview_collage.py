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

"""Public entry point kept at its documented name: forwards to tools.multiview_auto.multiview_collage.

The public repository documents python -m cosmos_framework.scripts.multiview_collage; the implementation lives in
cosmos_framework.tools.multiview_auto.multiview_collage.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module(
        "cosmos_framework.tools.multiview_auto.multiview_collage", run_name="__main__", alter_sys=True
    )
