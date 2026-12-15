# Write a prompt for a camera session

Start with the time the answer should describe. The same picture can require opposite answers depending on the question.

In the [robot clip](../assets/video_caption.mp4), the complete green ring returns at picture 7, counting from zero. “Is it visible now?” should get **Yes**. “Was it visible three observations ago?” should get **No** because picture 4 lacked a complete ring. These are [expected answers](../assets/ring.csv) at four observations per second.

## Put each instruction in the right place

| Field             | When the model sees it                         | What belongs there                                                                   |
| ----------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| `system_prompt`   | At the start, kept as part of the conversation | How pictures arrive, which observation to judge, the decision rule and answer format |
| `question`        | With the first image only                      | The opening question                                                                 |
| `text` on a frame | With that particular image                     | A new question, observation number or actual capture time                            |

The [NIM message builder](../../../../../nim/cosmos3_serving/streaming/chunking.py) adds one image per turn. `fps` controls sampling in the example client. It does not put a timestamp in the model’s input. For changing instructions use the [REST client](../../../../../nim/examples/streaming_rest.py) with `--frame-format base64` and one `--frame-text` per picture. The skill’s replay helper sends plain JPEGs.

## Choose a starting prompt

- **Caption the latest scene.** Use [session.json](../assets/session.json). Explain that the pictures form a stream. Give the latest picture priority, allow earlier ones to establish motion, and drop old details after a camera cut.
- **Detect an event.** Adapt [ring.json](../assets/ring.json). State what counts, what looks similar but should be ignored, and when to clear the alert. Constraining answers to Yes or No controls the format. The prompt still has to define the decision.
- **Compare movement.** For example, “Each turn adds one image in time order. Has the gripper moved closer to the red block or farther away since the previous image? Reply closer, farther, unchanged or unknown. Use unknown on the first turn or if either position is unclear.” If you restrict the model to a list of valid answers with `sampling.guided_choice`, include all four replies.
- **Remember a specific earlier image.** Adapt [ring_lag3.json](../assets/ring_lag3.json). Count observations actually sent. Define the answer before enough history exists and exclude those early replies from scoring. Remove any conflicting instruction to answer only about the newest picture.

To switch tasks in the [live example](../SKILL.md#try-the-video-client), add `--config .agents/skills/optimizations/cosmos3-streaming/assets/ring.json --frames 26` and change `--out`. For the delayed question use `ring_lag3.json` instead. Both files request all four pictures per second.

## Fix a repeated answer

1. For a current-image task, ask about the same picture in a fresh session. If both answers miss a small detail, inspect the sampled image and its resolution first.
2. If the fresh answer is correct, try one rule such as “Check the latest image before repeating the previous caption.” Allow the same answer when the evidence is unchanged. Increasing randomness can change the wording while leaving the mistake intact.
3. Compare original and revised prompts in fresh sessions on the same pictures, in the same order, with the same history and answer limits. Review the first change, the whole event and the first clear picture afterward.

In traffic video tests, asking for a recheck caught more changes and also raised more false alarms. Repeating the full question on every picture after a [reset](../SKILL.md#verify-the-output) helped briefly but missed more incidents over the full sequence. Check the whole clip and count malformed replies separately from wrong answers.

## Test a prompt change

The traffic tests did not isolate the two opening instructions. To see which helps on your clips, try the same question four ways. Start with the question alone, add just the stream explanation, try just the latest-image rule, then use both.

For a quick check, run the [live replay](../SKILL.md#try-the-video-client) with each `--config` and separate output paths. Compare `reply.text` at matching `source_time_s` and `jpeg_sha256`.

For a scored Yes/No test, follow the [custom replay procedure](benchmark.md#use-your-own-video). The automated runner uses the bundled prompts. Run `replay.py` twice per prompt with the same window and video. Set `--task current` or `--task lag3` to tell the scorer which picture to judge. Edit the prompt in `--config` to change what the model sees.

Score each same-prompt pair with `benchmark.py --control`. Compare missed events and false alarms across the reports. The scorer rejects different prompts within a pair because it uses the two runs to measure normal variation.
