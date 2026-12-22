# Mini-JPEG for Shadertoy
<img width="500" height="325" alt="image" src="https://github.com/user-attachments/assets/8a515a7a-a9ad-462b-9d95-5419c4f54e3e" />

Keeps a picture inside the shader's code as a small JPEG, and unpacks it once, on `iFrame == 0`.
Demo: https://www.shadertoy.com/view/fflfzX

| Part | File | What it does |
|---|---|---|
| Python | `jpeg_to_ivec4.py` | packs a jpg, png or webp into `ivec4` tables (needs numpy and Pillow) |
| GLSL | `minijpeg.glsl` | the decoder, the same for every picture |

## Use it

1. Pack the picture:

   ```bash
   python3 jpeg_to_ivec4.py picture.jpg picture.glsl
   ```

2. In a Shadertoy buffer tab, set `iChannel0` to that same buffer. Paste `picture.glsl`, below it `minijpeg.glsl`, and below that:

   ```glsl
   void mainImage(out vec4 fragColor, in vec2 fragCoord)
   {
       ivec2 p = ivec2(fragCoord);
       if (iFrame == 0) fragColor = vec4(all(lessThan(p, JPG_SIZE)) ? jpgPixel(ivec2(p.x, JPG_SIZE.y - 1 - p.y)) : vec3(0.), 1.);
       else fragColor = texelFetch(iChannel0, p, 0);
   }
   ```

3. Any other tab finds the finished picture in that buffer's lower-left corner, `JPG_SIZE` pixels large.

To see a picture right away, add `--demo try.json` and import that file on Shadertoy. `example/` has two ready: `gold_wings_shadertoy_import.json` and a photo, `cat_shadertoy_import.json` (Chelsea the cat by Stefan van der Walt, CC0).

## Options

- `--size`: the longer side in pixels, 256 unless you say otherwise. Both sides become multiples of 16.
- `--kb`: how much data it may take, 9 KB unless you say otherwise. 1 KB of data is about 3 KB of GLSL text. More data = closer to the picture.
- `--crop X0,Y0,X1,Y1`: the part to use, in shares of the width and height, for example `.1,.1,.9,.9`.

## How small, how close

The gold wings are 256 x 256 pixels: 196.6 KB of colours in 9 KB of data (22 : 1).

The same picture at 128 x 128, about 20 KB of GLSL text each (dB: higher = closer to the picture):

| Way | Closeness |
|---|---|
| RLE, 16 colours | 29.8 dB |
| Smooth wavelet | 33.7 dB |
| Mini-JPEG, first version (no Huffman codes) | 35.9 dB |
| Mini-JPEG | 38.3 dB |

## The quant table is measured

Fitted on 7 photos with SSIMULACRA2, a meter fitted to what people see, then checked on 8 other photos (256 pixels, 9 KB each, higher = closer):

| Table | Score | Enlarged x 2 |
|---|---|---|
| Flat | 65.3 | 43.6 |
| JPEG's own (Annex K) | 67.3 | 46.3 |
| Its square root | 68.7 | 48.1 |
| Slope of the first version, 1 + 0.1 (across + down) | 69.1 | 47.7 |
| Measured (in use) | 69.9 | 49.9 |

It is one step per diagonal of the 8 x 8 tile. To use another table, change `QUANT` in `jpeg_to_ivec4.py` and `JPG_QUANT` in `minijpeg.glsl` together.

## Limits

- It is not a reader for `.jpg` files: the Python script has to pack the picture first.
- At most 64 KB of data for a picture.
- The buffer has to be at least as large as the picture.
