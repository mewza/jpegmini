// ── MINI-JPEG, THE GLSL PART ── the decoder. It is the same for every picture.
// Paste the picture first (the file jpeg_to_ivec4.py wrote: its size, its colours, its ivec4 tables), then this below it, in a buffer tab.
//
// As in a JPEG: brightness at full size + two colours at half size, cut into 8x8 tiles, each tile a sum of cosine waves in zigzag order,
// and Huffman codes: what comes often gets a short code.
//   A tile = a code for its mean, a code for every wave it needs, a code for its end.
//   A code stands for a byte: high 4 bits = how many waves to skip, low 4 bits = how strong this one is (15: the rest is in the next 10 bits).
//   One more bit says plus or minus.
//   The quant table: a wave's step gets coarser with its diagonal (across + down), as in a JPEG.
//   Tiles come in groups of 16, and a tile's mean is stored as the step from the tile before it in the group.
// The data: how many codes are 1, 2 ... 15 bits long | how many there are | their bytes | where each group starts (2 bytes each) | the groups.

// the zigzag order, a byte a wave: across | down << 3
const ivec4 JPG_ZIGZAG[4] = ivec4[](
ivec4(268960000,167969289,421533713,84151058),ivec4(555356940,573124648,101520411,471141895),ivec4(942746147,606810681,386864669,858531102),ivec4(758397754,774315814,909982773,1061041967));

// the quant table, a byte a diagonal, 0 ... 14: the brightness, the colours (16 = as fine as the mean's step). Measured on photos
const ivec4 JPG_QUANT[2] = ivec4[](
ivec4(269554192,589371924,740960037,842149934),
ivec4(353439248,589372440,724117285,842149677));

int jpgByte(int i)
{
    ivec4 v = jpgData(i >> 4);
    return (v[(i >> 2) & 3] >> ((i & 3) * 8)) & 255;
}

// 16 bits of the data, from bit "at" on
int jpgPeek(int at)
{
    int i = at >> 3;
    return ((jpgByte(i) << 16 | jpgByte(i + 1) << 8 | jpgByte(i + 2)) >> (8 - (at & 7))) & 65535;
}

// reads a Huffman code: the byte it stands for
int jpgCode(inout int at)
{
    ivec4 many = jpgData(0);
    int bits = jpgPeek(at), first = 0, k = 16;
    for (int n = 0; n < 15; n++)
    {
        int code = bits >> (15 - n), m = (many[n >> 2] >> ((n & 3) * 8)) & 255;    // its first n + 1 bits; how many codes are that long
        if (code - first < m) { at += n + 1; return jpgByte(k + code - first); }
        k += m;  first = (first + m) << 1;
    }
    return 0;
}

// tile t at x (0 ... 8 across, 0 ... 8 down); colour = 0: the brightness, 1: a colour
float jpgTile(int t, vec2 x, int colour)
{
    int g = 16 + jpgByte(15) + 2*(t >> 4), at = 8*(jpgByte(g) + 256*jpgByte(g + 1));   // where its group starts
    int before = t & 15, k = -1, mean = 0;                                             // the tiles before it are read, but not drawn
    float s = 0.;
    for (int n = min(iFrame, 0); n < 1100; n++)
    {
        int b = jpgCode(at), level = b & 15;
        if (level == 15) { level += jpgPeek(at) >> 6; at += 10; }
        if (level > 0) { if (jpgPeek(at) > 32767) level = -level; at++; }
        if (k < 0) { mean += level; level = mean; k = 0; }                             // a tile starts with its mean
        else if (b == 0) k = 63;                                                       // ... and ends here
        else k += (b >> 4) + 1;                                                        // the waves it skips
        if (before == 0 && level != 0)
        {
            ivec4 zv = JPG_ZIGZAG[(k >> 4) & 3];
            int z = (zv[(k >> 2) & 3] >> ((k & 3) * 8)) & 63, d = (z & 7) + (z >> 3);
            vec2 w = vec2(z & 7, z >> 3);                                              // the wave: how many half turns across, down
            vec2 c = cos(w * x * .39269908) * mix(vec2(.5), vec2(.35355339), vec2(lessThan(w, vec2(.5))));
            float q = float((JPG_QUANT[colour][d >> 2] >> ((d & 3) * 8)) & 255) / 16.;     // its step in the quant table
            s += float(level) * q * c.x * c.y;
        }
        if (k > 62) { if (before == 0) break; before--; k = -1; }                      // on to the next tile
    }
    return s * JPG_STEP[colour];
}

// one pixel of the picture; p from its top left, 0 ... JPG_SIZE - 1
vec3 jpgPixel(ivec2 p)
{
    ivec2 n = JPG_SIZE / 8, m = JPG_SIZE / 16;                                         // tiles across and down: the brightness, a colour
    int t = (p.y >> 4)*m.x + (p.x >> 4), c = n.x*n.y;
    vec2 h = .5*vec2(p & 15) + .25;                                                    // the colours are half size
    float y = jpgTile((p.y >> 3)*n.x + (p.x >> 3), vec2(p & 7) + .5, 0);
    float a = jpgTile(c + t, h, 1), b = jpgTile(c + m.x*m.y + t, h, 1);
    return clamp(JPG_MID + y*JPG_LIGHT + a*JPG_COL1 + b*JPG_COL2, 0., 1.);
}
