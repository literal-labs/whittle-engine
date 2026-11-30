# Images

Whittle 9B reads images through its vision tower, which is Qwen3.5-9B's own. The tower stayed frozen in
training, so one file serves every Whittle 9B: `whittle-9b-vision.whittlebin` (see
[Model files](model-files.md)). A text-only setup needs neither the file nor the memory it takes.

## Turn images on

Pass the tower to `tg_server` with `--vision`:

```sh
./tg_server whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin --port 8080
./tg_server whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin --vision-precision f32
```

The second line uses the float32 encoder (see [Encoder precision](#encoder-precision)). `make demo` turns
images on by itself when the tower sits beside the model.

## Send an image

Requests use OpenAI's image parts in a user message, up to 16 a request:

```json
{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
```

The server accepts only `data:` URLs and does not fetch remote ones. It reads JPEG, PNG, HEIC and any
other format that ImageIO reads. With the tower loaded, `/v1/models` and `/v1/config` report
`"vision": true`.

In the chat UI, the Image button, pasting, or dropping a file on the message box attaches an image. The
page sends the image's original bytes. The chat history keeps a thumbnail and the browser's IndexedDB
keeps the original, so a conversation you reopen later still sends the full image.

## The same input as the reference model

The engine turns an image into the tower's patch rows exactly as the reference model's processor does
(Pillow 12.3.0, then transformers' `Qwen2VLImageProcessor`). It decodes JPEG with libjpeg-turbo, as the
Pillow wheels do, and PNG with libpng and Pillow's conversions. It resizes with torchvision's antialiased
bicubic on uint8. The result is bit for bit the same on a Mac and an iPhone. iOS's own JPEG decoder
differs from Pillow's and from a Mac's, so the engine does not use it.

## Encoder precision

The encoder (`whittle_vision.h`) has two precisions:

| Precision | Where | Accuracy against transformers in float64 |
|---|---|---|
| bf16 | Default on M5 and A19 GPUs. Linears and attention run on the GPU's matrix units with bf16 activations and a float32 residual stream | within 1 to 3%, closer than the reference model's own bf16 tower (4 to 14%) |
| float32 | `--vision-precision f32` or `WHITTLE_VISION_PRECISION=f32`, and the only option on older GPUs | within 4e-5, closer than transformers' own float32. The CPU path (Accelerate) is the reference |

An image's embeddings enter the language model as bf16, as in the reference model, at Qwen3.5's
multimodal (t, h, w) positions.

## Speed

Seconds to encode one image, with MLX running the same tower for comparison:

| | 640 x 480 image (300 tokens), bf16 / float32 | Largest image (0.8 MP, 3,136 patches), bf16 / float32 | MLX, bf16 / strict float32 |
|---|---|---|---|
| M5 MacBook Pro | 0.16 / 0.39 | 0.53 / 1.28 | 0.17 / 0.47 |
| iPhone 17 Pro | 0.32 / 0.70 | 1.00 / 2.39 | 0.31 / 0.83 |

From the request to the first token (decoding the image, encoding it, and prefilling a prompt of about 375
tokens), an M5 MacBook Pro takes 0.71 s and 14 J an image with bf16, or 0.93 s and 18 J with float32.
These are medians over 40 A-OKVQA images, with energy from macmon (CPU, GPU and Neural Engine, without
DRAM).

## Accuracy

On A-OKVQA, using the reference model's evaluation protocol (300 items) through `tg_server`, the engine
scores 87.7% with the bf16 encoder and 88.3% with float32. The reference model served by vLLM scores
87.0%. With 300 items, each score is uncertain by about 3.7 points either way, so all three agree.

## Memory on an iPhone

`ios/ios_bench.py --only memory --model whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin`
measures the app's memory against iOS's limit with the tower beside the language model, set up as
`tg_server` sets them up. It runs a turn on a 640 x 480 and a 1600 x 1220 image
(`ios/WhittleBench/WhittleVisionMemory.m`).

The model files are memory-mapped and do not count toward the limit, but the context's cache and the
encoder's buffers do. The app may use up to 3.53 GB on an iPhone 17 Pro. With the bf16 tower it used at
most 1.06 GB at an 8k context and 1.97 GB at 32k. With the float32 tower it used 1.03 GB at 8k.

## Comparing runtimes

`tools/vision_bench.py` times images like for like across `tg_server`, llama-server with `--mmproj`, and
mlx-vlm. It measures:

- time to first token for one image and a short question at 448, 672 and 896 px (196, 441 and 784 image
  tokens; median of 5, with a fresh image each time);
- what the image adds over the same question without one;
- the tower's encode time, where the server logs it;
- energy per image request, decode speed after an image, and peak memory.

It needs numpy and Pillow, and its docstring has the commands. Every runtime gets the same prompt, with
no system prompt and thinking off. For mlx-vlm it takes an MLX folder that includes the tower (see
[Images on MLX](mlx.md#images-on-mlx)).

## Tests

`tests/tg_ui_e2e.mjs` has two image cases. One attaches a picture the page draws. The other attaches real
files: pass `--photos DIR` with `big.jpg`, `photo.heic` and `alpha.png` in it. On an iPhone, the
WhittleBench app's `WHITTLE_PROTOCOL=vision` mode checks the encoder and the image decoding against
references made on a Mac (`ios/WhittleBench/WhittleVisionCheck.m`).
