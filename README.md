![A row of red and white pipes standing in a swimming pool](docs/img/banner.png)

# The pipe that remembers

One of the jobs at RoboSub 2025 was a slalom. Red pipes and white pipes stand in the water, and your robot weaves between them.

A robot can find a red pipe. What it can't do is tell you whether it's *the same* red pipe as a second ago, or a new one. If it loses count, it goes round again.

So on the night of 1 August 2025 I sat down to give it a memory. The first file's saved at twenty to midnight, and the fourteenth at a minute to nine in the morning. There's a gap from three till half past eight. I'd like to think that was sleep. The idea in all of them: **when you see a pipe, keep a little picture of it, and check the next one against your pictures.**

Version 12, in November, was the one that put it all together. It had a detector, a tracker, and a memory with room for five pipes.

## It never remembered one

Here's the line that decides whether to keep a picture:

```python
if conf > 0.8 and template_score > 0.7 and len(self.pipe_templates) < 5:
```

`template_score` is how well this pipe matches the pictures it's got. So it'll remember a pipe, as long as it already remembers a pipe.

It starts with none. You see the difficulty.

I'd even written it a warning, for just this: `⚠️ Warning: No templates learned yet`. Presumably it was right every time.

## And it panicked

It worked out how far away a pipe was from how big it looked, which is a good trick. Something 20 cm wide that looks tiny must be far off.

But I gave it the pipe's *width* and then measured its *height*. A pipe's a lot taller than it's wide. So every pipe looked enormous, and therefore very, very close.

The old pool film came back out in December 2026 and was run again, before and after changing those two lines:

![A frame of the pool film with one pipe boxed. As I wrote it: 0.3 m away, emergency, no pipes remembered. Two lines later: 5.1 m away, carry on, three pipes remembered](docs/img/real.jpg)

| Five minutes of real pool, 9,533 frames | As I wrote it | Two lines changed |
|---|---|---|
| Pipes remembered | **0** | 5 |
| Time spent in an emergency | **99 %** | none |
| Speed it asked for | 0.10 | 0.60 |

It would've crept the whole way down the course in a state of terror, meeting every pipe for the first time.

> Nothing crashed. There were boxes, numbers and a graph. It looked like a robot thinking, and it was a robot panicking.

## Try it

```bash
pip install -r requirements.txt
python3 course.py
```

That's a pretend slalom. It takes the navigator out of [`versions/dino_idea_v12.py`](versions/dino_idea_v12.py) exactly as I left it, sends it past four pipes, and then does it again with the two lines changed:

```
version 12, as written   memories made: 0   says a pipe 4 m away is  0.5 m away   emergency: 100% of the time   speed: 0.10
two lines changed        memories made: 5   says a pipe 4 m away is  4.0 m away   emergency:   6% of the time   speed: 0.42
```

## Being honest

- **Who did what.** The versions are mine, from the nights they're dated. A coding agent (Claude) went back over them in December 2026, found both lines, and wrote `course.py`.
- **The 5.1 m isn't measured either.** It's right if the pipe's 20 cm wide, and I think these were thinner, so they were nearer than that. It's wrong by a sensible amount now.
- **Look at that picture again.** There's a nearer red pipe on the right, and the detector hasn't seen it. Memory was never the only problem.
- **This steered a film, on my laptop.** I've no record of version 12 driving a robot.
- The film and the detector aren't here. They belong to [BRACU Duburi](https://github.com/BRACU-Duburi), the team I was on, so that's their pool and their pipes in the picture.

## Licence

[MIT](LICENSE) for the code. By [Fahim Faisal](https://fh1m.me), Dhaka.
