import re, torch, torchaudio
from chatterbox.tts import ChatterboxTTS

text = open("script.txt", encoding="utf-8").read().strip()

def chunks(t, maxlen=180):
    sents = re.split(r'(?<=[.?!])\s+', t)
    out, cur = [], ""
    for s in sents:
        if len(cur) + len(s) + 1 <= maxlen:
            cur = (cur + " " + s).strip()
        else:
            if cur: out.append(cur)
            cur = s
    if cur: out.append(cur)
    return out

cs = chunks(text)
print("CHUNKS", len(cs), flush=True)
m = ChatterboxTTS.from_pretrained(device="cpu")
sr = m.sr
print("SR", sr, flush=True)
parts = []
for i, c in enumerate(cs):
    w = m.generate(c, audio_prompt_path="ref.flac")
    print("chunk", i, tuple(w.shape), flush=True)
    parts.append(w)
wav = torch.cat(parts, dim=-1)
torchaudio.save("clone.wav", wav, sr)
print("WROTE", round(wav.shape[-1]/sr, 2), "sec", flush=True)
