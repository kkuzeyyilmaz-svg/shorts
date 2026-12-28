import asyncio, re, subprocess, pathlib
import edge_tts, torch
from diffusers import AutoPipelineForText2Image, LCMScheduler

VOICE = "en-US-AndrewNeural"
STYLE = "2d animated movie illustration, cinematic lighting, rich colors, detailed background"
NEG = "text, watermark, logo, blurry, deformed, extra fingers, bad anatomy, gore"
OUT, TMP = pathlib.Path("videos"), pathlib.Path("tmp")

def run(*cmd):
    subprocess.run(cmd, check=True)

def read_stories():
    stories = []
    for block in pathlib.Path("hikayeler.txt").read_text(encoding="utf-8").split("==="):
        scenes = []
        for part in re.split(r"\n\s*\n", block.strip()):
            lines = part.strip().splitlines()
            text = " ".join(l for l in lines if not l.startswith(">")).strip()
            prompt = " ".join(l[1:].strip() for l in lines if l.startswith(">"))
            if text:
                scenes.append((text, prompt or text))
        if scenes:
            stories.append(scenes)
    return stories

async def speak(text, path):
    words = []
    voice = edge_tts.Communicate(text, VOICE, rate="-4%", boundary="WordBoundary")
    with open(path, "wb") as f:
        async for c in voice.stream():
            if c["type"] == "audio":
                f.write(c["data"])
            elif c["type"] == "WordBoundary":
                start = c["offset"] / 1e7
                words.append((start, start + c["duration"] / 1e7, c["text"]))
    return words

def stamp(t):
    cs = int(round(t * 100))
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"

def subtitles(words, total, path):
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: S,DejaVu Sans,78,&H00FFFFFF,&H00000000,-1,6,2,2,60,60,420

[Events]
Format: Layer, Start, End, Style, Text
"""
    lines = []
    for i in range(0, len(words), 3):
        group = words[i:i+3]
        after = words[i+3][0] if i + 3 < len(words) else total
        for j, (start, _, _) in enumerate(group):
            end = group[j+1][0] if j + 1 < len(group) else after
            text = " ".join(("{\\c&H00FFFF&}%s{\\c&HFFFFFF&}" % w[2]) if k == j else w[2]
                            for k, w in enumerate(group))
            lines.append(f"Dialogue: 0,{stamp(start)},{stamp(end)},S,{text}")
    path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")

def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(r.stdout)

def scene_video(n, img, audio, words, out):
    total = duration(audio) + 0.35
    frames = int(total * 30) + 1
    ass = TMP / "sub.ass"
    subtitles(words, total, ass)
    zoom = f"1+0.18*on/{frames}" if n % 2 == 0 else f"1.18-0.18*on/{frames}"
    vf = ("scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840,"
          f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={frames}:s=1080x1920:fps=30,"
          f"ass={ass}")
    run("ffmpeg", "-y", "-loglevel", "error", "-i", str(img), "-i", str(audio),
        "-vf", vf, "-af", "apad", "-t", f"{total:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", str(out))

def main():
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)
    pipe = AutoPipelineForText2Image.from_pretrained("Lykon/dreamshaper-8-lcm", torch_dtype=torch.float32)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    for s, scenes in enumerate(read_stories(), 1):
        clips = []
        for n, (text, prompt) in enumerate(scenes):
            print(f"Video {s}: sahne {n+1}/{len(scenes)}", flush=True)
            audio, img, clip = TMP / f"{s}_{n}.mp3", TMP / f"{s}_{n}.png", TMP / f"{s}_{n}.mp4"
            words = asyncio.run(speak(text, audio))
            pipe(f"{prompt}, {STYLE}", negative_prompt=NEG, width=512, height=912,
                 num_inference_steps=7, guidance_scale=1.8,
                 generator=torch.Generator().manual_seed(s * 100 + n)).images[0].save(img)
            scene_video(n, img, audio, words, clip)
            clips.append(clip)
        listing = TMP / "list.txt"
        listing.write_text("".join(f"file '{c.name}'\n" for c in clips))
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(listing), "-c", "copy", str(OUT / f"video{s}.mp4"))

if __name__ == "__main__":
    main()
