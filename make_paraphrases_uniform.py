"""
Uniform paraphrase sets for a *fair* de-templating control. Unlike the first
attempt (make_paraphrases.py), the syntactic frame is held CONSTANT across all
108 sentences within a set, so the frame cannot become a nuisance axis that
swamps the action signal. Two sets:

  lex : lexical substitution only -- same simple "[verb] [det] [color] [obj]"
        structure, but every content word replaced by a synonym
        (go to->head toward, blue->azure, ball->sphere). Tests the reviewer's
        "shared noun/color/verb token" concern directly.
  tmpl: one consistent ALTERNATIVE template applied to all 108 (cleft:
        "the {col} {obj} is what you should {act}"), with synonym words. Tests
        robustness to a genuine template change (held uniform, so action stays
        the dominant axis).

Order kept 1-to-1 with Missions_ALL.npy.
Output: paraphrases_uniform_108.npy (shape (2,108)), paraphrases_uniform_108.txt
"""
import numpy as np

COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]
COLOR_SYN = {"blue": "azure", "red": "crimson", "green": "emerald",
             "grey": "slate", "yellow": "amber", "purple": "violet"}
OBJ_SYN = {"ball": "sphere", "box": "crate", "key": "keycard"}
VERB_SYN = {"go to": "head toward", "pick up": "grab", "stay away from": "steer clear of"}


def parse(s):
    t = s.split()
    ci = [i for i, x in enumerate(t) if x in COLORS][0]
    return " ".join(t[:ci - 1]), t[ci - 1], t[ci], t[-1]  # verb, det, color, obj


def build(missions):
    lex, tmpl = [], []
    for s in missions:
        verb, d, color, obj = parse(s)
        act = VERB_SYN[verb]; col = COLOR_SYN[color]; ob = OBJ_SYN[obj]
        lex.append(f"{act} {d} {col} {ob}")
        tmpl.append(f"the {col} {ob} is what you should {act}")
    return lex, tmpl


if __name__ == "__main__":
    missions = [str(s) for s in np.load("Missions_ALL.npy", allow_pickle=True)]
    lex, tmpl = build(missions)
    np.save("paraphrases_uniform_108.npy", np.array([lex, tmpl], dtype=object))
    with open("paraphrases_uniform_108.txt", "w") as fh:
        for i, s in enumerate(missions):
            fh.write(f"[{i:3d}] ORIG: {s}\n      LEX : {lex[i]}\n      TMPL: {tmpl[i]}\n")
    print("saved paraphrases_uniform_108.npy / .txt\n")
    for i in [0, 18, 40, 60, 90, 107]:
        print(f"  {missions[i]:28s} -> LEX: {lex[i]:28s} | TMPL: {tmpl[i]}")
