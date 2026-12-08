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

i2v_val_prompts_path: str = ""  # set i2v_val_prompts_path on the callback

t2v_text_prompts: list[str] = [
    "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about.",
    "A dramatic and dynamic scene in the style of a disaster movie, depicting a powerful tsunami rushing through a narrow alley in Bulgaria. The water is turbulent and chaotic, with waves crashing violently against the walls and buildings on either side. The alley is lined with old, weathered houses, their facades partially submerged and splintered. The camera angle is low, capturing the full force of the tsunami as it surges forward, creating a sense of urgency and danger. People can be seen running frantically, adding to the chaos. The background features a distant horizon, hinting at the larger scale of the tsunami. A dynamic, sweeping shot from a low-angle perspective, emphasizing the movement and intensity of the event.",
    "Animated scene features a close-up of a short fluffy monster kneeling beside a melting red candle. The art style is 3D and realistic, with a focus on lighting and texture. The mood of the painting is one of wonder and curiosity, as the monster gazes at the flame with wide eyes and open mouth. Its pose and expression convey a sense of innocence and playfulness, as if it is exploring the world around it for the first time. The use of warm colors and dramatic lighting further enhances the cozy atmosphere of the image.",
    "The camera follows behind a white vintage SUV with a black roof rack as it speeds up a steep dirt road surrounded by pine trees on a steep mountain slope, dust kicks up from it's tires, the sunlight shines on the SUV as it speeds along the dirt road, casting a warm glow over the scene. The dirt road curves gently into the distance, with no other cars or vehicles in sight. The trees on either side of the road are redwoods, with patches of greenery scattered throughout. The car is seen from the rear following the curve with ease, making it seem as if it is on a rugged drive through the rugged terrain. The dirt road itself is surrounded by steep hills and mountains, with a clear blue sky above with wispy clouds.",
    "A close up view of a glass sphere that has a zen garden within it. There is a small dwarf in the sphere who is raking the zen garden and creating patterns in the sand.",
    "A meticulously assembled miniature cityscape, constructed entirely from white, blue, and orange marbles, stands intact against a deep blue backdrop, its skyscrapers and waterfront base casting soft shadows on the reflective surface below. Initially static, the scene is disrupted as a black bowling ball enters from the right, rolling with steady momentum toward the rightmost cluster of marble towers. Upon impact, the base of the tallest structure shatters, sending a cascade of marbles tumbling outward and downward in a chaotic, gravity-driven avalanche that propagates leftward through adjacent buildings. As the collapse continues, spires topple, walls crumble, and marbles scatter across the surface, some bouncing and rolling before settling into disorganized heaps. The bowling ball, having transferred its kinetic energy, rolls a short distance into the debris field and comes to rest, partially buried. By the end, the right half of the city lies in ruin, a scattered mosaic of marbles, while the left side remains largely standing but visibly disturbed, with the entire scene settling into stillness under the consistent overhead lighting.",
    "In a bright, modern kitchen with white marble countertops and soft natural light filtering through a background window, a single glossy green apple rests on a light oak cutting board dusted with fine white powder. Initially, the scene is still, with the apple centered and upright, its short stem pointing upward and a few water droplets clinging to its skin. Then, a person's right hand enters from the left, gripping a stainless steel kitchen knife with a black handle, and positions the blade directly above the apple's center. As the action continues, the hand executes a smooth, controlled downward motion, slicing cleanly through the apple's core, separating it into two symmetrical halves that settle flat on the board, exposing the seeds and pale flesh within. By the end, the hand and knife have retracted slightly to the left, leaving the two apple halves undisturbed on the cutting board, while the background remains softly blurred and unchanged.",
    "Sunlight streams through a large window onto a white windowsill where a freshly baked berry pie rests, one slice removed and placed on a nearby plate, steam curling gently from its dark, glistening filling. Initially, the scene is still, with soft shadows stretching across the sill from the pie, a ceramic pitcher, and a glass jar to the left. Then, a person's right arm enters from the right edge of the frame, hand reaching toward the window latch; the fingers grasp the metal handle and pull upward, tilting the window inward with a smooth, deliberate motion. As the window opens, a faint breeze enters, causing the rising steam to swirl and dissipate more rapidly, drifting upward and outward toward the open pane. By the end, the window remains partially ajar, the person's hand still resting on the latch, and the steam continues to thin as it is carried away by the gentle current, while the warm light and shadows remain otherwise unchanged.",
    "A vast, empty concrete gallery stretches into the distance, its symmetrical rows of thick pillars framing a central aisle where blank white panels hang suspended from the ceiling, while bands of bright daylight from a long overhead skylight stripe the polished floor. Initially, a perfectly spherical silver orb floats motionless in the center of the space, its surface glowing with a soft, cool radiance and rotating slowly clockwise, reflecting the surrounding architecture in its mirror-like finish. As the camera begins a smooth, steady advance toward the orb along the central axis, the orb grows progressively larger in the frame, its rotation continuing without interruption. The perspective of the receding pillars and hanging panels shifts subtly, revealing more of the deep, shadowed end of the gallery while the orb's glow casts a soft, diffuse shadow beneath it that remains anchored to the floor. The interplay of natural light from above and warm ambient glow from the side walls shifts across the orb's surface, causing its reflections to ripple in sync with its rotation and the camera's approach. By the end, the orb dominates the central field of view, its metallic sheen and steady spin emphasized against the diminishing scale of the surrounding concrete structure, which now recedes into the background as the camera draws near.",
    "The camera rotates around a large stack of vintage televisions all showing different programs - 1950s sci-fi movies, horror movies, news, static, a 1970s sitcom, etc, set inside a large New York museum gallery.",
    "A close-up shot of a ceramic teacup slowly pouring water into a glass mug. The water flows smoothly from the spout of the teacup into the mug, creating gentle ripples as it fills up. Both cups have detailed textures, with the teacup having a matte finish and the glass mug showcasing clear transparency. The background is a blurred kitchen countertop, adding context without distracting from the central action. The pouring motion is fluid and natural, emphasizing the interaction between the two cups.",
    "A dynamic and chaotic scene in a dense forest during a heavy rainstorm, capturing a real girl frantically running through the foliage. Her wild hair flows behind her as she sprints, her arms flailing and her face contorted in fear and desperation. Behind her, various animals--rabbits, deer, and birds--are also running, creating a frenzied atmosphere. The girl's clothes are soaked, clinging to her body, and she is screaming and shouting as she tries to escape. The background is a blur of greenery and rain-drenched trees, with occasional glimpses of the darkening sky. A wide-angle shot from a low angle, emphasizing the urgency and chaos of the moment.",
    "A playful raccoon is seen playing an electronic guitar, strumming the strings with its front paws. The raccoon has distinctive black facial markings and a bushy tail. It sits comfortably on a small stool, its body slightly tilted as it focuses intently on the instrument. The setting is a cozy, dimly lit room with vintage posters on the walls, adding a retro vibe. The raccoon's expressive eyes convey a sense of joy and concentration. Medium close-up shot, focusing on the raccoon's face and hands interacting with the guitar.",
    "In a dim, industrial gym lit by harsh overhead fluorescents, a muscular man in a black sleeveless hoodie strains mid-deadlift, gripping a heavy barbell just above the rubber floor, his face contorted with effort and sweat glistening on his tensed arms. Initially, he drives his hips forward to stand upright, then releases the barbell with a controlled thud before exploding into a clean and jerk, pulling the weight to his shoulders, dropping under it into a front squat, and thrusting it overhead with locked arms. As the action continues, he immediately drops the bar, pivots to a nearby bench, lies back, and presses two dumbbells upward in a smooth, powerful arc, his chest heaving with exertion. The sequence unfolds with rapid cuts between angles, each movement precise and grounded in physical realism, muscles flexing in sequence, sweat dripping with motion, and equipment reacting only to applied force, culminating in him holding the dumbbells aloft, breath ragged, under the same stark, shadow-casting lights.",
]

t2i_text_prompts: list[str] = [
    "A vivid, hyperrealistic photograph captures a bright red, streamlined quadcopter drone skimming low over the "
    "surface of a crystal-clear wilderness lake. Its four high-speed propellers, blurred into translucent discs, slice "
    "through the previously mirror-calm water, kicking up concentric ripples that fan outward across the glassy "
    "surface. Sunlight pours down from the upper right, penetrating the transparent water to reveal a school of about "
    "two dozen shimmering silver fish in the shallows below. Startled by the drone's looming cross-shaped shadow and "
    "the buzzing noise of its rotors, the fish scatter in panic in every direction, their slim iridescent bodies "
    "tracing chaotic curving trails through the sunlit water. In the background, a soft golden light bathes a distant "
    "lakeshore covered in a dense forest of pines and broadleaf trees, reflected faintly on the calmer outer reaches "
    "of the lake. The entire open scene contains no boats, docks, or any human structures—only the modern red drone, "
    "the panicked silver fish, and the untouched natural wilderness, creating a striking contrast between technology "
    "and pristine nature.",
    "A traditional Chinese ink wash painting rendered in freehand xieyi style on warm cream rice paper, depicting an "
    "anthropomorphic frog seated in solemn meditation atop a broad lotus leaf. The frog wears a voluminous gray monk's "
    "robe whose flowing folds are sketched with varying shades of wet and dry ink, conveying the weight and drape of "
    "monastic cloth. Its bulging eyes are intently focused, expression reverent and disciplined, even as it suddenly "
    "shoots out a slender, brilliantly red tongue — the painting's only chromatic accent — that arcs diagonally upward "
    "to the right and precisely catches a small flying insect represented by a single dark ink dot with faint wing "
    "flicks. Beneath the frog, the lotus leaf is painted in sweeping wet ink washes with radial vein lines, floating "
    "on an implied water surface suggested only by a few pale, calligraphic ripples curling outward. The vast remainder "
    "of the composition is left as luminous negative space, embodying classical Zen liu bai aesthetics. The work "
    "captures a paradoxical moment of stillness and sudden action, harmonizing meditation and instinct in fluid "
    "brushwork and vivid ink charm.",
    "A surreal, photorealistic digital illustration of the Statue of Liberty rendered in her classic verdigris "
    "copper-green patina, standing atop her star-shaped stone pedestal on Liberty Island. Her usually solemn face has "
    "been replaced with a look of genuine bewilderment and confusion, her brow slightly furrowed and her mouth turned "
    "down in a soft frown, as though she has only just realized something is amiss. In her raised right hand, where the "
    "iconic golden torch should be, she instead holds a colossal golden-brown waffle cone topped with a single enormous "
    "scoop of pastel pink strawberry ice cream. The ice cream is melting rapidly under the soft overcast light, sticky "
    "pink rivulets streaming down over the rim of the cone, running along her giant outstretched arm, and pooling into "
    "the deep folds of her flowing classical robe. Her left arm still cradles the tablet inscribed with 'JULY IV "
    "MDCCLXXVI'. The observation deck at the base of the statue, normally bustling with tourists, is completely empty "
    "and eerily quiet; only a handful of seagulls drift through the misty pale sky around her crown. The surrounding "
    "harbor is unnaturally calm, its surface glassy and still, while a gentle veil of mist softens the distant horizon, "
    "hiding the city skylines and giving the entire scene a hushed, dreamlike, and lonely atmosphere. Composed as a "
    "square frame at 1024 by 1024 resolution, the image balances absurd whimsy with quiet melancholy.",
    "A tranquil Chinese Zen still life composition photographed at eye level. On a wooden table draped with a white "
    "cotton-linen tablecloth, an elegant celadon long-necked vase stands on the left, its pale cyan glaze smooth and "
    "luminous with fine ice-crack crackle patterns. Rising from the vase, a gnarled, dark-barked branch of red plum "
    "stretches diagonally toward the upper right, bearing several bright red-petaled blossoms in full bloom alongside "
    "tight crimson buds. On the right side of the frame, two pure white porcelain teacups are stacked one atop the "
    "other, small and handleless in the Chinese gongfu style. Soft, diffused natural light enters from the side, "
    "casting faint, gentle shadows across the tablecloth and gracing the celadon and porcelain with subtle highlights. "
    "The background is a simple, matte light gray wall, leaving generous negative space that emphasizes the meditative, "
    "refined atmosphere. The palette of muted neutrals punctuated by pale celadon and vivid plum red embodies a serene, "
    "wabi-sabi Zen aesthetic.",
    "A whimsical cinematic fantasy illustration of a giant panda astronaut standing upon the winding, undulating ancient "
    "Great Wall of China at night. The panda wears a pristine white spacesuit with intricate detailing—segmented joints, "
    "embroidered mission patches, a glowing chest control panel, and a life-support backpack—topped with a large "
    "transparent spherical glass helmet that reveals its curious, gentle face with iconic black eye patches and soft "
    "plush fur. Resting quietly on the smooth apex of the helmet is a small, exquisite butterfly whose wings and body "
    "are entirely composed of iridescent nebulae and shimmering stardust, glowing in soft purple and blue hues that "
    "illuminate the surrounding darkness. The Great Wall snakes through silhouetted mountain ridgelines into the "
    "distance, its weathered stone bricks and crenellated battlements catching faint starlight. Above, a brilliant "
    "starry sky stretches with the Milky Way arching in luminous bands of violet and cyan, dotted with countless stars "
    "and drifting nebula clouds. The composition is centered and slightly low-angle, deep in focus, evoking a serene, "
    "dreamlike, and awe-inspiring atmosphere.",
    "A photorealistic outdoor agricultural photograph captured from a low, near-ground angle between two rows of a "
    "ripening vineyard during golden hour. A compact four-wheeled autonomous vineyard robot, finished in matte black "
    "with anodized accents and dust-coated knobby tires, rolls slowly along a packed reddish-brown dirt track. It "
    "carries paired multispectral sensor housings and a slim mast topped with a small pan-tilt camera that is aimed "
    "toward deep purple grape clusters hanging from the trellis on the right. Warm, low-angle sunlight filters through "
    "the green leaf canopy, casting dappled highlights across the robot's panels and throwing long, soft leaf-shaped "
    "shadows on the ground. Weathered trellis posts, tensioned wires, and black drip-irrigation lines recede in strong "
    "linear perspective into a hazy, golden vanishing point. The depth of field is shallow, with the grape clusters and "
    "sensor mast crisp in the midground while the foreground dirt and distant rows blur softly. The atmosphere is calm, "
    "slightly hazy, and quietly futuristic, blending pastoral agriculture with precision robotics.",
    "A photorealistic, sharp high-shutter close-up taken from the side of a pharmaceutical cleanroom production line. A "
    "high-speed delta pick-and-place robot with three glossy carbon-fiber parallelogram arms hangs from above, its "
    "small vacuum end-effector descending toward a continuous strip of transparent thermoformed blister pack film "
    "moving across a polished stainless steel conveyor. Smooth round white tablets are arranged in a neat grid within "
    "the film's circular cavities, several already seated, others about to be placed. One of the delta arms shows faint "
    "motion blur, freezing the rapid pick-and-place action while the rest of the scene remains crisp. Above the work "
    "area, an industrial machine vision camera fitted with a bright LED ring light inspects the placement. Overhead, "
    "modular ceiling panels with HEPA laminar flow vents and cool-white LED fixtures bathe the scene in even, sterile "
    "illumination, producing soft shadows and crisp highlights on stainless steel surfaces. The environment is "
    "spotless, conveying precision, hygiene, and high-tech automation. The composition uses a shallow depth of field "
    "that emphasizes the end-effector and the row of tablets, while the cool white and silver palette is accented by "
    "matte black carbon fiber and clear blister film.",
    "A photorealistic high-speed macro photograph capturing the exact instant a vivid optic-yellow tennis ball strikes "
    "the white strings of a professional black graphite racket. The ball is dramatically squashed into an oblate shape, "
    "its fuzzy felt nap compressed and matted at the contact patch, with tiny stray fibers and a faint cloud of chalky "
    "court dust frozen in mid-air around the impact zone. The racket's white strings bow visibly inward, forming a "
    "concave pocket behind the ball, while the surrounding strings show micro-vibration blur. Bright midday outdoor "
    "sunlight pours in from the upper left, casting hard, crisp shadows beneath the ball and igniting brilliant "
    "highlights across the fuzz and string crossings. The camera is positioned slightly off-center at near eye-level to "
    "the racket face, using a macro telephoto lens at a shallow depth of field so the teal-blue hard court and the dark "
    "horizontal smudge of the net behind dissolve into soft bokeh. The composition is tight and kinetic, ball placed "
    "just right of center to fully expose the deformation and string deflection, evoking an explosive, frozen-in-time "
    "athletic intensity suitable for editorial sports photography.",
    "A photorealistic close-up photograph of a research monitor in a dim, quiet office at dawn, displaying an aerial "
    "thermal-imaging map of farmland. The thermal palette renders the plowed fields in cool indigos, deep purples, and "
    "blues, while subtle warm orange rectangles and thin linear traces near the center reveal the heat signatures of "
    "buried walls and foundation outlines. A semi-transparent vector overlay marks suspected archaeological features "
    "with hairline yellow bounding boxes and small yellow sans-serif labels reading 'Anomaly 1' through 'Anomaly 4', "
    "with 'Anomaly 3' prominently centered on the most distinct rectangular footprint. A white north arrow sits in the "
    "top-left, a black-and-white scale bar (0–50 m) in the bottom-left, and a vertical temperature legend in degrees "
    "Celsius along the right edge; a small dataset title 'Site A — Dawn Thermal Survey' appears in the top-right. The "
    "camera is close to the screen and slightly tilted off-axis, producing a shallow depth of field that keeps the "
    "central anomaly label crisp while the screen edges and surrounding room fall softly out of focus. Low room "
    "lighting allows minor specular reflections to glint across the glossy panel, and the screen's cool glow casts a "
    "subtle blue-violet ambience into the darkened workspace, evoking a quiet, analytical, scientific atmosphere.",
    "A photorealistic first-person dashcam photograph captured through a vehicle's windshield during an intense "
    "hailstorm on a suburban arterial road. Pea-sized hailstones, roughly six to eight millimeters across, strike the "
    "glass and ricochet off in white flashes and bouncing ice pellets, some frozen mid-impact as sharp specks, others "
    "streaking with motion blur as wind drives them diagonally across the frame. Heavy sheets of rain run down the "
    "windshield while a single wiper sweeps mid-arc from lower left toward upper right, leaving smeared crescent "
    "streaks of water and a momentary clear band that reveals the road ahead. Beyond the glass, the suburban two-lane "
    "road stretches into a hazy, desaturated distance, its asphalt slick and metallic with standing water that reflects "
    "the dim slate-gray sky. Three pairs of oncoming headlights bloom into soft warm halos through the wet, refractive "
    "surface, the only bright accents amid the gloom. Low commercial buildings, utility poles, and bare trees are "
    "reduced to ghostly silhouettes behind curtains of wind-driven spray, and a faint red traffic signal glows in the "
    "distance. Visibility is short and choked with mist. The dashboard's dark rim frames the bottom of the image, with "
    "a small white digital timestamp reading '10:47 AM 03/14' in the lower-left corner and a 'SPEED 38 MPH' overlay in "
    "the lower-right. The composition is centered and symmetrical, evoking a tense, hazardous, and visceral atmosphere "
    "of severe weather driving, rendered in a palette dominated by charcoal grays, slate blues, and wet asphalt blacks "
    "accented by icy whites and warm amber halos.",
]
