# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical text-to-image request data."""


CASES = {
    "t2i": {
        "model_mode": "text2image",
        "prompt": (
            "Photorealistic fashion-studio scene shot at eye level: a sleek "
            "white-and-aluminum robotic arm enters from the upper left, its "
            "precision two-finger gripper delicately pinching the edge of a "
            "length of deep sapphire blue satin and draping it over a beige "
            "headless dress mannequin mounted on a chrome stand at the center "
            "of the frame. The satin forms deliberate diagonal pleats across "
            "the torso and cascades down to pool luxuriously on the polished "
            "pale concrete floor. A few silver dressmaker pins catch pinpoint "
            "highlights along the right side seam. A large softbox from the "
            "right casts smooth, creamy specular highlights along the satin "
            "folds and gentle, soft shadows beneath the mannequin's waist. In "
            "the softly blurred background, a wooden cutting table holds a "
            "coiled yellow measuring tape, and chrome garment racks recede "
            "into bokeh against clean neutral cream walls. The mood is precise, "
            "futuristic, and quietly elegant—an editorial vision of "
            "robotic-assisted couture."
        ),
        "negative_prompt": "",
        "resolution": "720_1_1",
        "num_frames": 1,
        "fps": 24.0,
        "num_inference_steps": 50,
        "guidance_scale": 4.0,
        "flow_shift": 3.0,
        "seed": 0,
    },
}
