"""Fastest maze shortest-path solver.

Reads the mazes of one test from /input/<id>.in (blank line between
mazes) and writes one answer per maze to /output/<id>.out: the number
of moves on a shortest S-to-E path, or -1 when E is unreachable.

Method, per maze, on the flat byte grid whose stride includes the
newline byte (a newline is a wall, so a step right off a row's end or
left off its start lands on a wall and never wraps):

- No walls at all: the answer is the Manhattan distance.
- Mostly open (at least 72% open cells) and large: A* with the
  Manhattan estimate and dial buckets keyed by f = g + h.  Moving
  toward E keeps f, moving away raises it by 2, so buckets are plain
  lists and the LIFO pop prefers deep cells, which keeps the search
  on a near-shortest corridor.  If the search pops more than 15% of
  the open cells without reaching E (a wall line, a cup, a maze whose
  shortest path twists far past the estimate), it gives up and the
  bidirectional search below runs instead, so the worst case stays
  bounded.
- Everything else: bidirectional breadth-first search, one whole
  level at a time from whichever frontier is smaller, over a byte
  grid padded with a wall row above and below.  Marks are 1 from S,
  2 from E, 3 for walls.  The first step into a cell marked by the
  other side closes a shortest path: before that step the two
  visited sets are disjoint, which forces the closing length to be
  the optimum.  This is the route perfect mazes, serpentines and
  dense walls take, where the A* estimate would mislead.
"""

import sys
from os import listdir

# '#' and '\n' become the wall mark 3, every open cell becomes 0.
MARK = bytes(3 if i in (35, 10) else 0 for i in range(256))
# '#' and '\n' become 0, every open cell becomes 1 (for the g array,
# where a stored value is g + 2 and 1 means unvisited).
OPEN1 = bytes(0 if i in (35, 10) else 1 for i in range(256))
# Open cells become the ASCII digit '1', walls '0', so int(..., 2)
# packs the whole maze into one bitset whose popcount is the number
# of open cells.
BITS = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))


def bibfs(chunk, stride, s, e):
    """Bidirectional level BFS; exact shortest length or -1."""
    vis = bytearray(b"\x03" * stride)
    vis += chunk.translate(MARK)
    vis += b"\x03" * stride
    s += stride
    e += stride
    vis[s] = 1
    vis[e] = 2
    fa = [s]
    fb = [e]
    la = lb = 0
    while fa and fb:
        if len(fa) <= len(fb):
            na = []
            ap = na.append
            for p in fa:
                v = p - 1
                m = vis[v]
                if m == 0:
                    vis[v] = 1
                    ap(v)
                elif m == 2:
                    return la + 1 + lb
                v = p + 1
                m = vis[v]
                if m == 0:
                    vis[v] = 1
                    ap(v)
                elif m == 2:
                    return la + 1 + lb
                v = p - stride
                m = vis[v]
                if m == 0:
                    vis[v] = 1
                    ap(v)
                elif m == 2:
                    return la + 1 + lb
                v = p + stride
                m = vis[v]
                if m == 0:
                    vis[v] = 1
                    ap(v)
                elif m == 2:
                    return la + 1 + lb
            fa = na
            la += 1
        else:
            nb = []
            ap = nb.append
            for p in fb:
                v = p - 1
                m = vis[v]
                if m == 0:
                    vis[v] = 2
                    ap(v)
                elif m == 1:
                    return la + 1 + lb
                v = p + 1
                m = vis[v]
                if m == 0:
                    vis[v] = 2
                    ap(v)
                elif m == 1:
                    return la + 1 + lb
                v = p - stride
                m = vis[v]
                if m == 0:
                    vis[v] = 2
                    ap(v)
                elif m == 1:
                    return la + 1 + lb
                v = p + stride
                m = vis[v]
                if m == 0:
                    vis[v] = 2
                    ap(v)
                elif m == 1:
                    return la + 1 + lb
            fb = nb
            lb += 1
    return -1


def astar(chunk, stride, s, e, limit):
    """Dial-bucket A*; exact length, -1, or None past the pop limit."""
    g = [0] * stride + list(chunk.translate(OPEN1)) + [0] * stride
    s += stride
    e += stride
    er, ec = divmod(e, stride)
    sr, sc = divmod(s, stride)
    g[s] = 2
    f = abs(sr - er) + abs(sc - ec)
    buckets = [[] for _ in range(f + 2)]
    buckets[f].append(s)
    seen = 0
    while f < len(buckets):
        if seen > limit:
            return None
        b = buckets[f]
        while b:
            p = b.pop()
            seen += 1
            pg = g[p] - 2
            if p == e:
                return pg
            ng = pg + 3
            r, c = divmod(p, stride)
            v = p + 1
            gv = g[v]
            if gv == 1 or gv > ng:
                g[v] = ng
                nf = f if c < ec else f + 2
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append(v)
            v = p - 1
            gv = g[v]
            if gv == 1 or gv > ng:
                g[v] = ng
                nf = f if c > ec else f + 2
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append(v)
            v = p + stride
            gv = g[v]
            if gv == 1 or gv > ng:
                g[v] = ng
                nf = f if r < er else f + 2
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append(v)
            v = p - stride
            gv = g[v]
            if gv == 1 or gv > ng:
                g[v] = ng
                nf = f if r > er else f + 2
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append(v)
        f += 1
    return -1


def solve(chunk):
    """Answer for one maze chunk (rows joined by '\\n', no blank line)."""
    if not chunk.endswith(b"\n"):
        chunk += b"\n"
    width = chunk.find(b"\n")
    stride = width + 1
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    sr, sc = divmod(s, stride)
    er, ec = divmod(e, stride)
    d0 = abs(sr - er) + abs(sc - ec)
    if d0 == 1:
        return 1
    n = len(chunk)
    if n < 20000:
        return bibfs(chunk, stride, s, e)
    cells = (n // stride) * width
    open_cells = int(chunk.translate(BITS), 2).bit_count()
    if open_cells == cells:
        return d0
    if open_cells * 100 >= cells * 72:
        ans = astar(chunk, stride, s, e, open_cells * 15 // 100)
        if ans is not None:
            return ans
    return bibfs(chunk, stride, s, e)


def main():
    try:
        names = [x for x in listdir("/input") if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    answers = []
    for chunk in data.rstrip(b"\n").split(b"\n\n"):
        if chunk:
            answers.append(str(solve(chunk)))
    out = ("\n".join(answers) + "\n").encode()
    if name is not None:
        with open("/output/" + name[:-3] + ".out", "wb") as fh:
            fh.write(out)
    else:
        sys.stdout.buffer.write(out)


if __name__ == "__main__":
    main()
