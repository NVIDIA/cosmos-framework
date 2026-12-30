# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Build and execute real Harbor smoke tasks, with an Oracle gate first.

All generated fixtures, reference solutions, jobs, and reports remain below
``--output-dir``. The two video cases exercise the CLI frame adapter; native
video generation requires the separate Proxy/server E2E.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import shlex
import shutil
import subprocess
from pathlib import Path

CASES = ("text", "multitool", "initial-image", "initial-video", "tool-image", "tool-video")


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def _label() -> str:
    return "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))


def _image(path: Path, label: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (640, 240), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=96)
    draw.text((320, 120), label, fill="black", font=font, anchor="mm")
    image.save(path)


def _task(root: Path, case: str, image: str) -> Path:
    task = root / case
    for name in ("environment", "solution", "tests"):
        (task / name).mkdir(parents=True)
    environment = task / "environment"
    expected = _label()
    provenance: dict = {"case": case, "media_transport": "none"}
    if case == "text":
        (environment / "evidence.txt").write_text(expected + "\n")
        instruction = (
            "Read /app/evidence.txt and write the exact evidence string to /app/answer.txt. Do not modify the evidence."
        )
        oracle = "cp /app/evidence.txt /app/answer.txt\n"
    elif case == "multitool":
        first, second = _label(), _label()
        expected = first + ":" + second
        (environment / "step.py").write_text(
            "import json,sys\nfrom pathlib import Path\n"
            f"first={first!r}\nsecond={second!r}\n"
            "if len(sys.argv) == 1:\n"
            "    Path('/app/stage-one.txt').write_text(first)\n"
            "    print(json.dumps({'challenge':first,'next':'python /app/step.py <challenge>'}))\n"
            "else:\n"
            "    if sys.argv[1] != first or not Path('/app/stage-one.txt').is_file():\n"
            "        raise ValueError('Complete stage one and use its actual challenge')\n"
            "    print(json.dumps({'evidence':second}))\n"
        )
        instruction = (
            "Run python /app/step.py. Read its output before making a separate tool call to run its next command. "
            "Write <challenge>:<evidence> to /app/answer.txt using the two actual tool results. "
            "Do not modify step.py or combine the first two steps into one tool call."
        )
        oracle = (
            "python - <<'PY'\nimport json,subprocess\nfrom pathlib import Path\n"
            "first=json.loads(subprocess.check_output(['python','/app/step.py'],text=True))['challenge']\n"
            "second=json.loads(subprocess.check_output(['python','/app/step.py',first],text=True))['evidence']\n"
            "Path('/app/answer.txt').write_text(first+':'+second+'\\n')\nPY\n"
        )
    elif case.endswith("image"):
        _image(environment / "evidence.png", expected)
        provenance["media_transport"] = "initial-image" if case.startswith("initial") else "tool-image"
        if case.startswith("initial"):
            _json(environment / "initial-media.json", {"images": [{"path": "evidence.png"}]})
            instruction = (
                "Read the six-character code in the attached image and write only that code to /app/answer.txt."
            )
        else:
            instruction = (
                "Use your image-reading tool to inspect /app/evidence.png. "
                "Write the six-character code shown in the image to /app/answer.txt."
            )
        oracle = f"printf '%s\\n' {shlex.quote(expected)} > /app/answer.txt\n"
    else:
        labels = [_label() for _ in range(3)]
        expected = ":".join(labels)
        source_frames = task / "source-frames"
        source_frames.mkdir()
        for index, label in enumerate(labels):
            _image(source_frames / f"frame-{index:02d}.png", label)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                "1",
                "-i",
                str(source_frames / "frame-%02d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(environment / "evidence.mp4"),
            ],
            check=True,
        )
        frames = task / "decoded-frames"
        frames.mkdir()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(environment / "evidence.mp4"),
                "-vf",
                "fps=1",
                str(frames / "frame-%02d.png"),
            ],
            check=True,
        )
        paths = sorted(frames.glob("*.png"))
        assert len(paths) == len(labels), "Video decoder changed the smoke frame count"
        manifest = {"images": []}
        for index, frame in enumerate(paths):
            name = f"sampled-frame-{index:02d}.png"
            if case.startswith("initial"):
                shutil.copyfile(frame, environment / name)
            manifest["images"].append(
                {
                    "path": name,
                    "source_video": "evidence.mp4",
                    "timestamp_seconds": float(index),
                    "sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
                }
            )
        provenance.update(
            media_transport="cli-video-frames",
            video_sha256=hashlib.sha256((environment / "evidence.mp4").read_bytes()).hexdigest(),
            frames=manifest["images"],
        )
        if case.startswith("initial"):
            _json(environment / "initial-media.json", manifest)
            instruction = (
                "The attached images are sampled frames of one video, in increasing timestamp order. "
                "Read each six-character code and write the codes joined by colons to /app/answer.txt."
            )
        else:
            instruction = (
                "Decode /app/evidence.mp4 using ffmpeg -i /app/evidence.mp4 -vf fps=1 /app/observed-%02d.png. "
                "Use your image-reading tool on each resulting frame in timestamp order. "
                "Write the three six-character codes joined by colons to /app/answer.txt."
            )
        oracle = f"printf '%s\\n' {shlex.quote(expected)} > /app/answer.txt\n"
    (task / "instruction.md").write_text(instruction + "\n")
    (task / "task.toml").write_text(
        'version = "1.4"\n'
        '[metadata]\ncategory = "agent-smoke-v1"\n'
        f"case = {json.dumps(case)}\n"
        "[agent]\ntimeout_sec = 900\n"
        "[verifier]\ntimeout_sec = 300\n"
        "[environment]\n"
        f'docker_image = {json.dumps(image)}\nworkdir = "/app"\ncpus = 4\nmemory_mb = 16384\n'
        '[[artifacts]]\nsource = "/app/answer.txt"\ndestination = "answer.txt"\n'
    )
    (task / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + oracle)
    (task / "tests" / "expected.txt").write_text(expected + "\n")
    (task / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\npython - <<'PY'\n"
        "from pathlib import Path\nimport json\n"
        "answer=Path('/app/answer.txt')\nexpected=Path('/tests/expected.txt').read_text().strip()\n"
        "actual=answer.read_text().strip() if answer.is_file() else None\n"
        "reward=int(actual == expected)\n"
        "root=Path('/logs/verifier');root.mkdir(parents=True,exist_ok=True)\n"
        "(root/'reward.txt').write_text(str(reward)+'\\n')\n"
        "(root/'comparison.json').write_text(json.dumps({'actual':actual,'expected':expected,'reward':reward}))\n"
        "PY\n"
    )
    _json(task / "provenance.json", provenance)
    return task
