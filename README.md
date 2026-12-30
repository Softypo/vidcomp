# vidcomp

A voice assistant with a talking face that runs on your own Windows PC. You talk (or type), it answers out
loud, and a photo-realistic avatar made from any portrait lip-syncs the reply.

- **Talking avatar** from a single photo or drawing, running on your NVIDIA GPU. Choose between three renderers:
  DITTO (sharp, keeps the whole picture), and the optional FlashHead (livelier face with natural blinks) and AURA
  (natural head and face motion, good with drawn and anime characters, but slower).
- **Speech recognition** with Whisper, running locally.
- **Any language model** with an OpenAI-compatible API: LM Studio, Ollama, OpenAI, OpenRouter, Groq and others.
  The assistant can search the web, read pages, check the weather and remember things about you.
- **It can see:** share your screen, turn on your webcam, or drop pictures and text files into the page, and a
  vision model sees them with your message.
- **Voices, local or cloud:**
  - Local: Kokoro (fast, offline) and OmniVoice (voice cloning and voice design).
  - Cloud: Azure AI Speech, Microsoft Edge (free), OpenAI-compatible, ElevenLabs, Fish Audio, Cartesia and MiniMax.
- **Characters**: each combines a face, a voice (with its own speed and pitch), a personality and a model. A
  character can also speak up on its own when you have been quiet for a while.
- **Color themes**: dark, light, and several colored themes, or follow Windows' light/dark mode.
- **One-click install**: no Python, CUDA, Git, ffmpeg or other tools to set up by hand.

Inspired by [Yvette](https://github.com/MartinForsterNL/Yvette), with the remote TTS engines of
[Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber).

<p align="center">
  <img src="docs/screencaps/companion%20menu.png" alt="The character menu: choose who to talk to" width="32%">
  <img src="docs/screencaps/marilyn.png" alt="Talking with a character" width="32%">
  <img src="docs/screencaps/detached%20mode.png" alt="The avatar in its floating window, on top of other windows" width="32%">
</p>
<p align="center"><sub>Choose a character · talk with it · or keep it in a small window on top of your work</sub></p>

**New to vidcomp?** The [user manual](https://softypo.github.io/vidcomp/) walks through every screen with pictures (also in this repository as `docs/user_manual.html`).

## Requirements

| | |
|---|---|
| System | Windows 10 (1809+) or Windows 11, 64-bit |
| GPU | NVIDIA RTX 20xx / GTX 16xx or newer with 6 GB+ memory (8 GB+ recommended) and a current [driver](https://www.nvidia.com/drivers) |
| Disk | about 15 GB (plus 6 GB with OmniVoice, 8 GB with FlashHead, 10 GB with AURA) |
| Internet | for the installation; afterwards only for cloud voices, cloud models and web search |

No administrator rights are needed. Everything is installed inside the vidcomp folder.

## Install

1. Get vidcomp from GitHub in either of two ways:
   - Click **Code > Download ZIP** and extract it to a short path such as `C:\vidcomp`. The extracted folder may be
     called `vidcomp-main`, which is fine.
   - Or, if you have Git: `git clone <repository URL> C:\vidcomp`.

   Avoid OneDrive folders: the models are large. Git is not needed on the computer you install on.
2. Double-click **`install.bat`**.
3. Wait. It downloads about 10 GB and takes 10 to 40 minutes. It asks two questions: whether to add OmniVoice
   (voice cloning) and whether to add FlashHead (the second avatar renderer).

The installer does the following:
- Checks the GPU, driver and disk space.
- Fetches its own copy of Python and every package, including PyTorch with CUDA.
- Downloads the models.
- Tunes the avatar renderer for your GPU and renders a test clip.
- Creates a **vidcomp** shortcut on the desktop and in the Start menu.
- Shows the password for other devices.

If something fails, fix the reported problem and run `install.bat` again. Finished steps are skipped. Running it
again later is also how to repair or update an installation.

Command-line options: `install.bat -OmniVoice` and `-FlashHead` (add them without asking), `-Aura` and `-Aura5B`
(add AURA, and its larger model; the installer does not ask about these), `-Ditto` (install DITTO again after
it was uninstalled in *Settings > Status*), `-Unattended` (no questions), `-NoShortcut`, `-NoStart`.

## Set up a language model

vidcomp needs a language model. The easiest options:

- **LM Studio** (free, local): install it from [lmstudio.ai](https://lmstudio.ai), download a model (for example
  Qwen3 8B or Gemma 3 12B), then enable *Developer > Start server*. vidcomp connects to it out of the box
  (`http://localhost:1234/v1`).
- **Ollama** (free, local): install it from [ollama.com](https://ollama.com) and run `ollama pull qwen3:8b`. In
  *Settings > Language model*, make "Ollama" the default.
- **Cloud**: in *Settings > Language model*, add your API key to the OpenAI preset, or add any other
  OpenAI-compatible service, such as OpenRouter or Groq.

A local model shares the GPU with the avatar.

- On an 8 to 12 GB card, pick a model of about 8B parameters, or use a cloud model.
- On a 24 GB card, a model file of up to about 16 GB fits, for example a 26B mixture-of-experts model at 4 bits.

vidcomp uses less GPU memory when the model runs on the same PC (see *GPU memory* below). For Ollama it also:

- turns the model's thinking off;
- asks for an 8k context instead of Ollama's default, which can be 32k on a 24 GB card;
- loads the model once its own models are loaded;
- keeps the model loaded for 30 minutes between replies.

You can change all of this per model under *Settings > Language model*.

**Thinking models** (Gemma 4, Qwen 3, DeepSeek R1 and others) can reason for a long time before they say
anything, and may use up the whole reply budget doing it. For conversation, leave *Thinking* off.

## Use

Start vidcomp with the desktop shortcut. A console window opens (closing it stops vidcomp), and so does the
browser at `http://localhost:8900`.

- **Choose a character:** the page opens with a menu of the characters (with a single character it opens that
  one). The button with the character's name in the top bar brings the menu back. Change the order under
  *Settings > Characters* with the arrows. A character marked *Private* there is only listed on the PC running
  vidcomp and for signed-in users: other devices that use the talk page without signing in do not see it, and
  cannot talk to it or read its conversation.
- **Talk:** hold the mic button or the Space bar and release to send. Click the mic once for hands-free
  recording, and click again to send. You can also type.
- **Interrupt:** press Esc, or just start talking.
- **Video on or off:** the camera button in the top bar switches to voice only, which is faster.
- **Always on top:** the pop-out button in the top bar moves the avatar, the captions and the mic/text box into
  a small floating window that stays above your other windows while you work. Resize and place it as you like
  (the size is remembered). Close it to bring everything back into the page. Hold Space to talk and Esc work in
  it too, and so does pasting a picture. Keep the vidcomp tab open in the background (it can be minimized). It
  needs Edge or Chrome on the PC running vidcomp.
- **Show it things:** the buttons next to the text box share pictures and text files, your screen, or your
  webcam. You can also drag files onto the page or paste a picture with Ctrl+V. While the screen or webcam is on,
  every message you send (spoken or typed) includes a fresh picture from it. A picked, dropped or pasted file goes
  with the next message only. This needs a vision model, such as Gemma 3 or 4, Qwen2.5-VL or LLaVA. The model
  still sees pictures from the last 2 messages; older ones are dropped to save memory. Screen and webcam sharing
  only work on the PC running vidcomp (or over HTTPS), like the microphone.
- **Speaking up:** a character can start talking by itself after you have been quiet for a while. Set it per
  character under *Settings > Characters* (*Speak up when you are quiet*; off by default), including how many
  times in a row it may do so while you stay silent. Anything you say, type or click starts the wait over. It
  only happens while the talk page is open and visible, and after you have clicked the page once (browsers
  block sound until then). With the screen or webcam shared, it can comment on what it sees.
- **Links:** when the assistant searches the web, the results show as links in the conversation (the speech
  bubble button; a dot on it means there is something new), and links in its replies can be clicked. Web
  addresses are never read out: it says the site's name instead. Ask it to open a page ("open the second one",
  "open it", "open the wikipedia one", "open python.org", "ábrelo") and it opens in a new tab of your default
  browser on the PC running vidcomp; on a phone or another device, that device's page opens it (if its browser
  blocks that, tap the link). The app works out which link you mean and opens it itself, so this works even
  with models that insist they cannot open links (a model usually insists because its earlier refusals are in
  the chat history: clearing it helps too). To leave opening to the model, turn off *Open the page I ask for
  even if the model will not*; to turn opening off altogether, turn off *Links*. Both are under *Settings >
  Language model*.
  Web search needs a model that supports tools.
- **Settings:** the gear icon. From there you can:
  - add characters, avatars and voices
  - set API keys
  - change the color theme (*Appearance*)
  - see what is running

The first start after installing takes about a minute while the avatar renderer loads. The page shows its
progress.

For a tour of the talk page and every settings page, with screenshots, see the [user manual](https://softypo.github.io/vidcomp/).

### Voices

| Engine | Needs | Notes |
|---|---|---|
| Kokoro | nothing | Local and fast; English (US and UK) |
| Microsoft Edge | internet | Free, 300+ voices in many languages; an unofficial service, so it may change |
| Azure AI Speech | key + region | 500+ voices, speaking styles. Create a *Speech* resource in the [Azure portal](https://portal.azure.com/#create/Microsoft.CognitiveServicesSpeechServices) and copy *Key 1* and the *Region* |
| OpenAI-compatible | key (or a local server) | OpenAI TTS, or any server with the same API (SiliconFlow, Kokoro-FastAPI, ...) |
| ElevenLabs | API key | Includes your cloned voices |
| Fish Audio | API key + voice model ID | Community and cloned voices |
| Cartesia | API key | Very low latency |
| MiniMax | API key (+ group ID) | Strong in Chinese and English |
| OmniVoice | optional install | Local voice cloning and design. The model is **non-commercial only** (CC BY-NC 4.0) |

Set engines up under *Settings > Voice engines*: enter the key, pick a voice, click *Save & test*. Then choose
the engine and voice for a character under *Settings > Characters*. Keys are stored only in
`data\config.yaml` on this computer, and the browser only ever sees them masked.

Each character can also have its own speaking speed and **pitch** (in semitones, up to 6 up or down). Edge,
Azure and MiniMax change the pitch themselves (Edge's is approximate). For the other engines, vidcomp shifts
the finished audio with a formant-preserving pitch shifter, so the voice keeps its timbre and its timing, and
the lip sync is unaffected. This adds about a tenth of a second per sentence.

### Avatars

Add any portrait (photo, painting, drawing or anime, face clearly visible, looking roughly at the camera) under
*Settings > Avatars*. vidcomp finds the face with a small detector that also knows anime and cartoon faces
(44 MB, downloaded at install or on first use), renders a short idle loop once, then animates each reply.

Three renderers can animate the face. Choose one under *Settings > Avatars > Renderer*; only the chosen one runs
(switching stops the other and frees its GPU memory):

| | DITTO (default) | FlashHead Lite (optional) | AURA-1.3B (optional) |
|---|---|---|---|
| Picture | the whole image, up to 1024 px | the whole image too; the face is animated at 512 px, so it is softer unless AI upscaling is on | the whole image too; the face is animated at 576 px |
| Face | steady, mostly keeps the expression of the photo | more mouth shapes, natural blinks | natural head movement, expressive mouth, blinks; often the best with drawn and anime faces |
| GPU memory | about 4 GB | about 6 GB | about 8-10 GB (less on smaller cards, see below) |
| Speed on an RTX 3060 | about 16 frames/s (25 with half frame rate) | about 15-18 frames/s, about 9 with AI upscaling | about 1.1 frames/s, 1.7 with 2 steps (real time is 16) |
| Head movement setting | yes | no | no |

Real time is 25 frames/s (AURA: 16); a slower GPU still works, but each sentence takes longer to start. FlashHead is a
1.3B-parameter video model ([SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead)); install it from
*Settings > Status* (about 8 GB) or with `install.bat -FlashHead`. Its very first start compiles it for your GPU,
which takes a few minutes; later starts take about a minute. Each avatar has one idle loop and one body loop,
whichever renderer made them: switching renderers keeps them (the avatar's card shows which renderer made its
idle loop), and *Redo idle* on the card makes them again with the renderer in use. Only an avatar without a
fitting loop gets a new one by itself: a loop of the whole picture does not fit *Picture: only the animated box*,
and the other way round.

*Settings > Status* has a card for each renderer, with *Install* and *Uninstall* buttons (and *Uninstall AURA-5B*
for AURA's larger model). Uninstalling deletes the renderer's model files, packages and GPU caches to free disk
space; it is offered only for renderers that are not in use, so choose another one in *Avatars* first. DITTO can
be uninstalled too, once another renderer is in use: `install.bat` then leaves it out, until it is installed
again from the Status page or with `install.bat -Ditto`. Each avatar's idle and body loops stay, whichever
renderer made them.

**AURA** is [Kyutai's AURA](https://github.com/kyutai-labs/aura), a streaming speech-to-video model (Wan 2.1
video model, distilled to 4 steps per second of video). Install it from *Settings > Status* (about 10 GB) or with
`install.bat -Aura`. It is slow on most cards: on an RTX 3060 one second of video takes about 14 seconds with the
default settings. *Denoising steps: 3* skips one of the middle steps and keeps the last one, which sharpens the
details: nearly as crisp as 4, with a quarter less of the model's work; *2* halves it but looks visibly softer.
An RTX 4090 makes about 8.5 frames/s with 4 steps and 17 with 2 (measured with the 8-bit options and the light
decoder; real time is 16), so with 4 steps replies start later and longer replies pause between clips. vidcomp
uses cuDNN's attention kernel, about 1.6 times faster than the one PyTorch picks on Windows (the model about 16%
faster overall, measured on an RTX 3060), and writes each clip in the background while the next second of video
is made. *Attention: SageAttention* (experimental) computes attention, the largest part of the work, with 8-bit
kernels. *8-bit math* (on by default, with the 8-bit model and *Compile*) also runs the model's large
multiplications on the GPU's 8-bit integer units, after rotating the inputs as ConvRot does to keep them accurate:
the model about 1.5 times faster on an RTX 3060 (5.9 s per chunk instead of 9.0), the face the same to the eye
(36 dB against full precision, 38 without it). *Rotation* can be turned off: about 5% faster, about 2 dB further
from full precision (each layer's error 5-7% instead of about 1.3%; no visible difference on the faces tested).
*When a clip would be late* (default: use 3 steps where needed) lets AURA trade a little sharpness for
time: the app tells it how long the clips already queued will play, and it makes the seconds that would not be
ready in time with fewer steps, instead of pausing between phrases. Its
video decoder needs about 6 GB of working memory on top of the model; on cards that lack it, the model and its
cache wait in system memory while each second of video decodes (about half a second more each time). With a large
language model on the same card it may not fit at all; *Settings > Status* shows the memory. *8-bit model* (on by
default; *Settings > Avatars*, under AURA) keeps the model's large layers as 8-bit numbers, expanded layer by layer as they
run: 1.4 GB less GPU memory for AURA-1.3B (its peak on an RTX 3060 drops from about 9.1 to 7.7 GB) and 5 GB less
for AURA-5B, at the same speed, with frames nearly identical to the full model's (39 dB PSNR, measured). It is
made from the installed model as it loads, so no other file is needed. *8-bit memory of past frames* (also on by
default) does the same for AURA's KV cache, the last few chunks of video it remembers to keep the motion smooth:
about 1.5 GB less for AURA-1.3B (2 GB for AURA-5B), about 6% slower; with both, AURA-1.3B peaks at about 6.5 GB
on an RTX 3060, and its frames stay close to the full model's (38 dB PSNR). *Video decoder: Light* uses
[TAEHV](https://github.com/madebyollin/taehv) (MIT license, 45 MB, installed with AURA), a small network trained to
imitate the Wan decoder: about 0.7 GB of working memory instead of 5.5 GB, and about 20 times faster (0.4 s per
second of video on an RTX 3060 instead of 7.6 s), with frames a little softer in fine lines (32 dB PSNR from the
full decoder's). With it the full decoder only encodes each avatar picture and otherwise waits in system memory.
AURA-5B is a larger, optional model (*Download AURA-5B* on the Status page, 27 GB, kept as 16 GB): up to 960 px at
25 frames/s, but it needs a 24 GB card with nothing else on it and renders many times slower than real time.
AURA's models are for non-commercial use only (AURA-1.3B: CC BY-NC 4.0; AURA-5B: Snap Inc. non-commercial license).

FlashHead animates a square around the face and blends it back into the picture, so clips keep the avatar's own
size and shape, like DITTO's (or choose *Picture: only the animated square*). The model only works well at
512 px (at 768 or 1024 px the face falls apart), so for a sharper face turn on *Sharpness: AI upscaled*: each
frame is upscaled with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)'s compact model to the picture's
resolution. It costs about 60 ms per frame on an RTX 3060 and much less on faster cards.

**Body movement.** Pictures that show more than the face (half or full body) can breathe: after the idle loop,
vidcomp makes a loop of the whole picture with the body moving. The renderer's videos play on top of it, cut out
around the head with a soft edge; the area under them never moves, so the two always line up. Choose a style when
you upload an avatar, or later on its card in Settings > Avatars (under the card's *Settings*, which unfolds its
options; the arrows next to the name change the order of the cards):

| Style | What it does | Made in |
|---|---|---|
| Off | The picture stays still around the face | |
| Simple | The chest rises and falls and the arms sway slightly, by gently warping the picture (no AI model). 10-second loop | about 15 s, processor |
| AI over simple | The same breathing, redrawn by an AI video model so cloth and skin move naturally. Works well for drawings and anime too. 5-second loop | 1 to 2 min, GPU |
| AI | The AI model's own natural movements, made from the picture; starts and ends on it. Best for photos. Its **Movement** slider: *Calm* or *Lively* (below) | 1 to 3 min, GPU |
| Your own video | A video you made from the picture with another AI video generator, uploaded on the card or the *Add an avatar* form (below) | 5 to 30 s, processor |

*AI*'s **Movement** slider:

| Movement | Loop | What happens | Made in |
|---|---|---|---|
| Calm (the default) | 5 s | Gentle breathing; on some pictures almost still | about 1 min |
| Lively | 10 s | More movement: a hand may shift, the head may nod a little before settling back. Now and then the AI invents an action (a hand picks something up) or the whole picture drifts; then try **New take** | 2 to 3 min |

The loop's length is what reliably changes how much the AI moves. Other descriptions of the movement, and pinning
the picture again halfway through the loop, did not give steps in between: a take either barely moves or the AI
takes over. For an amount you can set precisely, use *AI over simple* and its strength slider: the warp decides
the movement and the AI only redraws it. Moving the slider makes the AI movement again. Avatars made with the
earlier *AI calm* and *AI lively* styles show as *AI* at *Calm* and *Lively*, and keep their loops.

*AI* also has a **Motion** choice: *Breathing* (the default) or *Hand gesture*, where one hand lifts a little,
turns and goes back, as when talking. It needs the hands in the picture, below the face area, and *Lively*. With
the arms hanging down, use prompt strength 2: at 1 the AI tended to wave or touch the face in tests, and a hand in
front of the face area is cut off, because the talking face is pinned there. With crossed arms it worked at 1. If
a take still goes wrong, try **New take**. (Avatars set to the earlier *Cross arms* motion go back to *Breathing*.)

Both AI styles have a **Prompt strength (CFG)** slider: 1 (the default), 2 or 3. Above 1 the AI follows the motion
description more closely and is steered away from camera moves, new objects, head movement, hands touching the
face and raised arms. It lowers the odds
of an unwanted action but does not rule it out; in tests, CFG 2 cut a Lively take's movement by about a quarter,
and the AI still invented an action. It runs the model twice per step: on an RTX 3060 a Lively loop took 5 to 10
minutes at CFG 2 instead of 2 to 3. Changing it makes the AI movement again.

*Simple* and *AI over simple* have a strength slider. The AI styles have a **New take** button: the model makes a
different version each time, so if you do not like one, try another. The AI styles are an optional install (about
6 GB, Settings > Status or `install.bat -BodyAI`); until it is installed they use *Simple*. They use [LTX-Video
2B](https://huggingface.co/Lightricks/LTX-Video) (0.9.8 distilled) once per avatar, not while talking, and need
about 9 GB of free GPU memory (13 GB for the 10-second loops); with less they still work, more slowly, by keeping part of
the model in main memory. The model runs in its own process, which exits when the loop is done. vidcomp keeps the
AI's frames (`body_ai_raw.mkv` in the avatar's folder, about 25 MB), so switching renderers or moving the face area
only redoes the last step, in seconds; a new take, another style or another picture makes new frames. With *AI
over simple*, changing its strength or the face area also makes new frames, because they guide the AI. If a local language
model or FlashHead holds much of the GPU, the first loop may take several minutes. AI-made loops can change small
details (a necklace, a fold of clothing) a little; the face itself always comes from the face renderer. Simple's
warp does not know where the body ends, so background right next to the arms and chest moves along a little. With
FlashHead or AURA, everything inside its face box stays still, so a close-up portrait gets little body movement.

**Your own video.** Choose *Your own video* as the body movement, pick the video file and press *Save* (or
*Upload* on the *Add an avatar* form). Make it from the avatar's own picture (image-to-video), ideally starting
and ending on it, with a still camera and background and the head staying in place. Any format ffmpeg reads (MP4, MOV,
WEBM, MKV, GIF; up to 500 MB) and any size or shape: vidcomp lines it up with the picture by matching details,
so a generator that reframed it, zoomed in a little or added borders still fits; where it does not reach, the
picture fills in. If it cannot be matched (another picture, or heavily changed), it is placed centred and the
card says so. It is then turned into 24 frames/s with the picture's colour levels, and only its first 12 seconds
are used. *Speed* plays it slower or faster, from 0.5× (half as fast, so a 10-second video gives a 20-second
loop) to 2×; when it is slowed down, the frames in between are made by following the movement (optical flow),
so it stays smooth instead of repeating frames. Changing the speed converts it again (seconds). If it does not end
where it started, its last half second is crossfaded into the start so it loops.
The head area is then pinned to the picture, as with the AI styles. No model runs, so it needs neither the AI
install nor the GPU. The upload is kept (`body_own.<ext>`, and the converted frames in `body_own_raw.mkv`), so
switching renderers or moving the face area only redoes the last step; choosing another file replaces it, and
the AI styles keep their own frames, so you can switch back and forth. The prompts vidcomp's own AI styles use
are in `scripts/encode_prompts.py`.

**Face area.** The *Face area* button on an avatar's card (or on the *Add an avatar* form, to set it before
uploading: choose the image first) shows the picture with a box: inside it the talking face
video plays, outside it the body loop moves. By default vidcomp chooses it (DITTO: the head as its idle loop moves
it; FlashHead and AURA: a square about three face widths wide, which on half-body pictures takes much of the chest). Drag
the box, resize it from its handles, or draw a new one; it must contain the face (dotted outline). *Automatic*
goes back to vidcomp's choice; a card whose area you set says *Face area \**. With FlashHead and AURA the box also
decides what they animate: the smallest box of the model's shape around it (dashed; FlashHead: a square made at
512 x 512; AURA-1.3B: a square at 576 x 576 or a wide box at 768 x 512), shown only inside your box. A
smaller box gives a larger, sharper face, and the head and expression move a little more; if hair or a hand
crosses the edge of a very tight box, its movement is cut off there. Saving renders the body loop again (with
FlashHead and AURA, the idle loop too). With a drawn area the body moves right up to the box's edge (an automatic area keeps a wider still band
around it, since it is only an estimate of what the renderer moves). A drawn area also applies without a body loop (body movement *Off*, or while its
loop is being made): the talking face shows only inside the box, and the rest of the picture stays still.

### Speed

The video plays at 25 frames/s. With DITTO, if your GPU renders fewer than about 22 frames/s, vidcomp automatically
renders every other frame and repeats it ("half frame rate"). This keeps up in real time, and the lips are a
little less smooth. On an RTX 3060, full rate renders at about 15 frames/s and half rate at about 25 frames/s,
so it uses half rate. You can force either mode, or lower *Quality steps*, under *Settings > Avatars*. You can
also turn the video off.

### GPU memory

The avatar renderer, Whisper and Kokoro together use about 5 GB of GPU memory. When the language model runs on
the same PC, the **GPU memory saver** turns on automatically and saves about 2 GB more:

- Kokoro runs on the processor.
- The avatar's audio analysis runs on the processor, while the previous clip renders on the GPU.
- OmniVoice unloads after 2 idle minutes.

The first words come about a second later. Switch it on, off or back to automatic under *Settings > Status*. The
same page shows how much of the language model fits on the graphics card. If it is less than 100%, part of the
model runs on the processor and replies are several times slower. To fix that, lower the context size, choose a
smaller model, or click *Reload model*. A model that was loaded before vidcomp started may have taken memory the
avatar now needs; reloading it fixes that. *Unload model* frees its memory at once (for a game, say, or another
AI program); it loads again by itself on your next message, or with *Load model*. These buttons work with Ollama.
The avatar renderer's card has an *Unload* button too: it frees the renderer's GPU memory at once, the avatar's
idle loop keeps playing, and the renderer loads again with the next reply (which then takes a little longer to
start) or with *Load now*.

Optional Ollama settings that save more memory: set the Windows environment variables `OLLAMA_FLASH_ATTENTION=1`
and `OLLAMA_KV_CACHE_TYPE=q8_0`, then restart Ollama. Both make the context use less memory.

### Response time

The first sentence of a reply is voiced and rendered on its own. The face starts talking about 3 to 5 seconds
after you finish speaking, not counting the language model's own time. While it talks, the rest renders in the
background, in pieces sized to the renderer's measured speed: each piece gets as much text as can be rendered before
the clips already waiting have played, so the face does not freeze between clips. The pieces start short (a
sentence may be split at a comma) and grow as the renderer gets ahead. The speed is learned from the first reply
after a start, so that one may still pause once. A renderer slower than real time (FlashHead on a smaller GPU,
AURA on most) pauses between clips; DITTO avoids that.

### Other devices

Phones, tablets and other PCs on the same network can open the address shown in the console (for example
`http://192.168.1.20:8900`) and use the talk page right away, without signing in. The settings (the gear
button, or `/admin`) ask for the sign-in: the password is shown at the end of the installation, is also in
`data\config.yaml`, and can be changed in *Settings > Security*. To require the sign-in for the talk page too,
turn off *Settings > Security > Other devices*. On first start, Windows may ask whether to allow vidcomp
through the firewall. Allow it for private networks if you want other devices to connect.

**http or https.** `start.bat` asks how to start (http if you do not answer within 20 seconds;
`start.bat --http` or `start.bat --https` skips the question). Browsers only allow the microphone and camera on
`localhost` or over https:
- **http:** other devices can type, but talking only works on the PC running vidcomp.
- **https:** other devices can talk too, at `https://192.168.1.20:8900`. vidcomp makes its own certificate
  (in `data\tls\`) and renews it when the PC's network address changes. The PC itself keeps using plain
  `http://localhost:8901`, which the browser opens on start, so it shows no warning there.

Each device warns about the certificate the first time ("not private" / "not secure"). You can continue past
the warning (*Advanced > Continue*). To remove the warning for good, install vidcomp's certificate on the device
once: open `https://192.168.1.20:8900/ca.crt` on it, then:
- **Android:** *Settings > Security > More security settings > Install from device storage > CA certificate*,
  then choose the downloaded `vidcomp-ca.crt` (the menu names vary by phone).
- **iPhone / iPad:** open the link in Safari and allow the download. Install it under *Settings > Profile
  Downloaded*, then turn it on under *Settings > General > About > Certificate Trust Settings*.
- **Windows:** double-click `vidcomp-ca.crt`, then *Install Certificate > Current User > Place all certificates in
  the following store > Trusted Root Certification Authorities*.

Only install it on your own devices. It lets them trust any certificate made with the key in `data\tls\`, so
keep that folder private.

## Files

| Folder | Contents |
|---|---|
| `data\` | your settings, characters, avatars, voices, memories, conversation history and logs |
| `models\`, `engines\ditto\checkpoints\`, `engines\flashhead\checkpoints\` | downloaded AI models |
| `.venv\`, `engines\*\.venv\`, `.tools\`, `.cache\` | Python and packages |

To move vidcomp, move the folder and run `install.bat` once to refresh the shortcuts. To uninstall, delete the
folder and the two shortcuts. To keep your characters and settings, copy `data\` first.

## Troubleshooting

- **The installer says the driver is missing or too old:** install the latest NVIDIA driver and run
  `install.bat` again.
- **The page shows "avatar renderer failed":** see `data\logs\ditto.log`. Updating the driver usually helps. To
  use the slower renderer without the TensorRT optimizations, set *Settings > Avatars > Decoder* to *PyTorch*.
- **"Cannot reach the language model":** start LM Studio's server or Ollama, or check the URL under *Settings >
  Language model*.
- **Replies are slow, or "the model used its whole reply budget for thinking":** turn *Thinking* off under
  *Settings > Language model*. Then check *Settings > Status*: if less than 100% of the model is on the graphics
  card, see *GPU memory* above.
- **"The model cannot see pictures":** the model has no vision support. Choose a vision model, or send the
  message without the picture.
- **Company networks:** vidcomp uses the Windows certificate store and the Windows proxy setting, so it usually
  works behind company proxies and TLS inspection without changes.
- **FlashHead or AURA does not start or is very slow:** see `data\logs\flashhead.log` or `data\logs\aura.log`
  (AURA logs how much GPU memory it found and whether it has to move things to system memory). Set *Settings >
  Avatars > Compile for this GPU* to *Off* to rule out the compiler, or switch back to DITTO.
- Logs are in `data\logs\` (`vidcomp.log`, `ditto.log`, `flashhead.log`, `aura.log`, `omnivoice.log`, `install.log`).

## Publishing and updating

The repository contains the source code (about 50 files, under 1 MB), plus the user manual in `docs\`
(`user_manual.html` and its screenshots, about 3.5 MB). `.github\workflows\static.yml` publishes that folder as
the website https://softypo.github.io/vidcomp/ whenever it changes on `main` (once *Settings > Pages > Source* is
set to *GitHub Actions* on GitHub). `.gitignore` keeps the following out of Git:
- Python environments and models, which `install.bat` downloads on each computer.
- The `data\` folder. It holds your API keys, password, avatars, voices and conversations, and must never be
  committed.

`.gitattributes` keeps Windows line endings for the `.bat` and `.ps1` scripts, so they also work from GitHub's
ZIP download.

To update an installation, get the new code (`git pull`, or download and extract the ZIP over the old folder),
then run `install.bat` again. Your `data\` folder is kept.

To share vidcomp without GitHub, build a zip on a computer with the source:

```
powershell -ExecutionPolicy Bypass -File scripts\make_release.ps1
```

This creates `dist\vidcomp-<version>.zip` (about 8 MB, most of it the user manual's screenshots and the AI body
movement's prompts; no environments, models or personal data). Copy the zip to the other computer, extract it, and
double-click `install.bat`.

## Licenses

vidcomp's own code is MIT licensed (see `LICENSE`). It downloads and uses third-party components with their own
licenses: see `THIRD_PARTY_NOTICES.md`. In particular, the **OmniVoice model weights are licensed for
non-commercial use only**. Only clone voices you have permission to use.
