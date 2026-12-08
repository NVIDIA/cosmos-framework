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
"""Compatibility entry point for the published CLI."""


def router_app_builder(router_args_dict: dict):
    """Build the deployment referenced by historical Ray Serve YAML files."""
    from cosmos_framework.inference.services.ray_serve import router_app_builder as build

    return build(router_args_dict)


if __name__ == "__main__":
    from cosmos_framework.inference.services.ray_serve import main

    main()
