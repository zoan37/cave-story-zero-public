"""Hands: the action space, taken from the engine rather than guessed.

What the engine reads (build/CSE2/src/KeyControl.h:10-45, KeyControl.cpp:13-40):
one held bitfield `gKey` plus `gKeyTrg` = keys newly pressed this frame
(`gKeyTrg = gKey & (gKey ^ key_old)`, KeyControl.cpp:35-40), polled once per frame.

What the TAS layer feeds it (Tas.cpp:206-228 `ParseKeys`), one key set per frame:

    L R U D          KEY_LEFT/RIGHT/UP/DOWN
    J                gKeyJump   (physical Z)  - jump (needs a *fresh* press,
                             MyChar.cpp:453; holding it only lowers gravity
                             while rising, MyChar.cpp:553-556); also the game's
                             "Ok" key (gKeyOk = Z) in every menu and in text
    S                gKeyShot   (physical X)  - shoot: machine gun auto-fires
                             while held (Shoot.cpp:316-322), every other weapon
                             fires on the edge, gated to 1 press / 4 frames
                             (Shoot.cpp:1109-1118); also "Cancel"
    A / B            KEY_ARMS / KEY_ARMSREV   - cycle weapon fwd/back, no menu
                             needed (Game.cpp:649-652 -> ArmsItem.cpp:575,607)
    I                KEY_ITEM   - open/close inventory (item use runs a TSC
                             script and can change gMC.equip: ArmsItem.cpp:282)
    M                KEY_MAP    - open the map (needs EQUIP_MAP; view only)
    E                KEY_ESCAPE - escape menu (F1 resume / F2 restart / ESC quit)
    .                nothing

There is no kick key in this engine (`grep -i kick`: no hits), and no
down+jump drop-through (MycHit.cpp:418-590 has no pass-through case).
Interacting with NPCs and doors is **Down alone**, edge-triggered:
`gKeyTrg == gKeyDown && gKey == gKeyDown` (MyChar.cpp:319-323) - Down+Right is
*not* an interact. Up while shooting aims up (held, MyChar.cpp:443-446).

Policy action space: one head per factor, independent.

    h  0=Left    1=none  2=Right
    v  0=Up      1=none  2=Down        (v=none..Down alone == "interact")
    j  jump / Ok
    s  shot / Cancel
    a  cycle weapon forward
    b  cycle weapon backward
    i  inventory

    (M and E are left out on purpose: M is a view-only screen a policy never
    needs, and E opens the escape menu, which needs F1/F2 - keys the TAS layer
    cannot even send - to get out of. Putting them in the action space only
    gives the student a way to strand itself.)

Flat index = ((((h*3+v)*2+j)*2+s)*2+a)*2*2 + b*2 + i, in [0, 288).
"""

KEYS = "LRUDJSABIME"
POLICY_KEYS = "L R U D J S A B I".split()      # what the policy may press

H = {0: "L", 1: "", 2: "R"}
V = {0: "U", 1: "", 2: "D"}
HEADS = ("h", "v", "j", "s", "a", "b", "i")
SIZES = (3, 3, 2, 2, 2, 2, 2)
N_ACT = 288


def factors(key):
    """canonical key string -> (h, v, j, s, a, b, i)

    A key set is a *set of characters*: the movie and the sim's `i` command write it
    with no separators ("RJ", "LJS" - tools/cstas.py:norm), so splitting on whitespace
    would read "RJ" as one unknown token and quietly report "nothing pressed". Any
    spacing is accepted, unknown characters are ignored."""
    s = {c for c in key if c in KEYS}
    h = 0 if ("L" in s and "R" not in s) else (2 if "R" in s and "L" not in s else 1)
    v = 0 if ("U" in s and "D" not in s) else (2 if "D" in s and "U" not in s else 1)
    return (h, v, 1 if "J" in s else 0, 1 if "S" in s else 0, 1 if "A" in s else 0,
            1 if "B" in s else 0, 1 if "I" in s else 0)


def key(h, v, j, s, a, b, i):
    k = H[h] + V[v] + ("J" if j else "") + ("S" if s else "") + ("A" if a else "") \
        + ("B" if b else "") + ("I" if i else "")
    return k or "."


def index(keystr):
    h, v, j, s, a, b, i = factors(keystr)
    return ((((h * 3 + v) * 2 + j) * 2 + s) * 2 + a) * 4 + b * 2 + i


def unindex(n):
    i = n % 2
    b = (n // 2) % 2
    a = (n // 4) % 2
    s = (n // 8) % 2
    j = (n // 16) % 2
    v = (n // 32) % 3
    h = (n // 96) % 3
    return key(h, v, j, s, a, b, i)


def onehot(keystr):
    """list of one-hot vectors, one per head: the training target."""
    f = factors(keystr)
    out = []
    for x, n in zip(f, SIZES):
        oh = [0.0] * n
        oh[x] = 1.0
        out.append(oh)
    return out


def is_interact(keystr):
    """Down alone: the engine's only interact (MyChar.cpp:319-323)."""
    return keystr.strip() == "D"


def selftest():
    """index/unindex must be a bijection, and every way of writing a key set must
    read the same. (The first version of `factors` split on whitespace, so every
    multi-button set - "RJ", "LJS" - collapsed onto the no-key index 128.)"""
    assert len({index(unindex(n)) for n in range(N_ACT)}) == N_ACT, "index is not a bijection"
    assert all(index(unindex(n)) == n for n in range(N_ACT)), "index/unindex disagree"
    assert index(".") == index(" ") == 128
    for k in ("R", "L", "D", "J", "RJ", "LJ", "RUJ", "LJS", "R U J", "DJ", "U S"):
        assert unindex(index(k)) == norm(k), f"round trip lost {k}"
    assert factors("R J") == factors("RJ") and len({index(k) for k in
            ("R", "J", "RJ", "DJ", "SJ", "RUJ", "LJS", "AB", "I")}) == 9
    return True


def norm(k):
    """canonical spelling: KEYS order, no separators, '.' for nothing (== tools/cstas.py:norm)"""
    return "".join(c for c in KEYS if c in k) or "."


if __name__ == "__main__":
    import collections
    import sys
    selftest()
    c = collections.Counter()
    for line in open(sys.argv[1]):
        for tok in line.split("#", 1)[0].split():
            k, _, n = tok.partition(":")
            for _ in range(int(n) if n else 1):
                c[k] += 1
    tot = sum(c.values())
    print(f"{len(c)} distinct key sets over {tot} frames")
    for k, n in c.most_common(45):
        print(f"  {k:5s} {n / tot * 100:6.3f}%  idx {index(k):3d}  h/v/j/s/a/b/i {factors(k)}")
    used = {index(k) for k in c}
    print(f"key sets reachable in our space that the movie never uses: {N_ACT - len(used)}/{N_ACT}")
