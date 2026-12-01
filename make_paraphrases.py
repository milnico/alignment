"""
Build de-templated paraphrases of the 108 BabyAI instructions for the paraphrase
control. Each paraphrase (i) preserves the action/color/object meaning, (ii)
breaks the rigid [Verb]+det+[Color]+[Object] template via varied syntactic
frames (cleft, passive, modal, ...), and (iii) replaces surface content words
with synonyms (blue->azure, ball->sphere, "go to"->"head toward", ...).

Two independent paraphrase sets (para1, para2) use different frame rotations and
different lexical choices, so results can be checked for robustness. Order is
kept 1-to-1 with Missions_ALL.npy so each paraphrase maps to the original ALM
embedding of the same index.

Outputs: paraphrases_108.npy (shape (2,108) str), paraphrases_108.txt (preview)
"""
import numpy as np

COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]
COLOR_SYN = {"blue": "azure", "red": "crimson", "green": "emerald",
             "grey": "slate", "yellow": "amber", "purple": "violet"}
OBJ_SYN = {"ball": "sphere", "box": "crate", "key": "keycard"}

# action class -> (list of finite "bare" verb phrases, passive participle)
ACTIONS = {
    "go to":          (["head toward", "approach", "walk over to", "make your way to"], "approached"),
    "pick up":        (["grab", "pick up", "collect", "retrieve"], "retrieved"),
    "stay away from": (["avoid", "keep away from", "steer clear of", "stay clear of"], "avoided"),
}

# syntactic frames; {act}=finite verb phrase, {np}=noun phrase, {pas}=passive participle
FRAMES = [
    "{act} the {np}",
    "the {np} is what you should {act}",
    "what you should {act} is the {np}",
    "the {np} should be {pas}",
    "make sure to {act} the {np}",
    "your goal is to {act} the {np}",
    "{act} the {np}, that is the objective",
    "it is the {np} that must be {pas}",
]


def parse(s):
    t = s.split()
    ci = [i for i, x in enumerate(t) if x in COLORS][0]
    verb = " ".join(t[:ci - 1])
    return verb, t[ci], t[-1]


def paraphrase(missions, variant):
    out = []
    for idx, s in enumerate(missions):
        verb, color, obj = parse(s)
        bares, pas = ACTIONS[verb]
        np_ = f"{COLOR_SYN[color]} {OBJ_SYN[obj]}"
        # variant-dependent choice of verb synonym and frame, deterministic
        bare = bares[(idx + variant) % len(bares)]
        frame = FRAMES[(idx * 3 + variant * 5) % len(FRAMES)]
        out.append(frame.format(act=bare, np=np_, pas=pas))
    return out


if __name__ == "__main__":
    missions = [str(s) for s in np.load("Missions_ALL.npy", allow_pickle=True)]
    para1 = paraphrase(missions, 0)
    para2 = paraphrase(missions, 1)
    arr = np.array([para1, para2], dtype=object)
    np.save("paraphrases_108.npy", arr)
    with open("paraphrases_108.txt", "w") as fh:
        for i, s in enumerate(missions):
            fh.write(f"[{i:3d}] ORIG : {s}\n")
            fh.write(f"      PARA1: {para1[i]}\n")
            fh.write(f"      PARA2: {para2[i]}\n")
    print("saved paraphrases_108.npy and paraphrases_108.txt\n")
    print("sample (orig -> para1 | para2):")
    for i in [0, 5, 18, 40, 54, 60, 72, 90, 107]:
        print(f"  {missions[i]:28s} -> {para1[i]}  |  {para2[i]}")
