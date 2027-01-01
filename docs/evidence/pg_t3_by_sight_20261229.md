# How much does sight tell about the silken tofu of PG-T3?

G2 and G3 lie on the plate exactly alike, and one hold force is right for both. So the question is G1, the silken tofu, against the others.
The silken tofu sinks a little more under its own weight, and that is what an image can show.

## How far apart they lie

The settled shapes of the 70 starts, put into the front image of each start with its camera:

| What | Smallest | Middle | Largest |
|---|---|---|---|
| Centre of G1 under that of G2 [mm] | 0.199 | 0.242 | 0.295 |
| Upper edge of G1 under that of G2 [pixel] | 0.149 | 0.183 | 0.237 |
| Difference at the lower edge [pixel] | 0.061 | 0.079 | 0.094 |
| Difference at the sides [pixel] | 0.048 | 0.078 | 0.098 |
| One pixel [mm] | 1.320 | 1.388 | 1.458 |

G2 and G3 differ by 0.000 of a pixel. The height of the tofu in the image differs by 0.89 of a pixel (standard deviation) from one start to
another, five times what tells G1 from G2.

## With outlines known to a fraction of a pixel

A linear rule on the outline, with noise of the given size on every edge, learned on 69 starts and tried on the one left out. Share right
on G1 and G2, for five strengths of the regularisation:

| Noise [pixel] | Share right |
|---|---|
| 0 | 99 to 100 % |
| 0.02 | 89 to 98 % |
| 0.05 | 79 to 88 % |
| 0.1 | 66 to 76 % |

## From the images

The first image of each of the 360 demonstrations, 120 of each grade, every one another start, in the look of this version (`kitchen`,
[layout.md](../layout.md)). Made with:

```
python tools/tofu_by_sight.py data/pgt3_demos_touch --network
```

It reads the demonstrations of PG-T3 (`python -m spaceai_benchmark.download pg-t3-demos`, 40.7 GB) and needs no graphics card. OpenCV and torch
come with LeRobot, so with the extra `smolvla` or `dp`, on Python 3.12.

Every pixel at the edge is split into tofu and wood by its colour, which gives eight places on each side of the tofu. A linear rule on this
outline is learned on four of five parts and tried on the fifth, over 20 divisions into parts. The share is the mean of the share right on G1
and the share right on the others, so guessing gives 50 %. All 360 outlines were read. One place on the outline is off by 0.09 of a pixel
(standard deviation) and the mean of a side by 0.02 to 0.05.

| What the rule is given | Images | Share right | 95 % interval |
|---|---|---|---|
| **Outline, G1 against G2 and G3** | 360 | **68.2 %** | 63.3 to 72.7 % |
| The same, names of the grades shuffled 200 times | 360 | 50.1 % on average, 56.8 % at most | |
| Right side alone | 360 | 68.1 % | 63.1 to 72.9 % |
| Left side, upper edge, lower edge, each alone | 360 | 48.9 %, 52.6 %, 55.0 % | |
| Outline, G2 against G3 | 240 | 52.8 % | 48.1 to 57.6 % |
| Small network on the front and the wrist image, one division | 360 | 50.4 % | 45.2 to 55.6 % |

What the rule reads is the sinking. The top of G1 lies 0.67 mm lower than before it sank, that of G2 and G3 0.34 mm. These controls
use the true shapes of the runs (`--shapes`), which are not in the released data:

| What the rule is given | Share right | 95 % interval |
|---|---|---|
| True outline, without any error of reading | 82.2 % | 78.5 to 85.8 % |
| True outline of the same tofu before it sank | 53.6 % | 49.5 to 57.8 % |
| Its sizes, turn and place, and no image | 47.9 % | 43.8 to 51.9 % |

With a rule that is held back less, the true outlines give 99.9 % and the outlines read from the images 68.8 %. The small network reads heights coarsely: asked whether a
tofu is among the 120 lowest of the 360, it was right in 57 %.

## What that is worth for the score

A start counts when all three grades pass, and G2 and G3 of a start look alike. So each demonstration was taken a second time, with half the
sinking for G1 and twice for the others, as the other stiffness gives it, and with the same error of reading. The rule was right on both in
36.8 % of the starts. A policy with this reading that always held with the right force for the grade it takes the tofu for would pass that
many. A policy that guesses, with the same guess for tofu that look alike, would pass 25 %. This is a calculation, not the run of a policy.

So sight helps a little, and touch is what tells the grades apart.
