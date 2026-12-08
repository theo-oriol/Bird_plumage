from common import f3, matrix, load

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: does the model notice a second habitat? (copresence_check.json)
CP = load("copresence_check.json")
ORDER = [0, 1, 2, 6, 3, 4, 9, 7, 5, 8]  # by group
SH = {0: "Forest", 1: "Savanna", 2: "Shrubland", 3: "Grassland", 4: "Desert", 5: "Marine Int.", 6: "Artificial-Terr.",
      7: "Neritic", 8: "Wetlands", 9: "Rocky Areas"}
GROUP = {0: 0, 1: 1, 2: 1, 6: 1, 3: 2, 4: 2, 9: 2, 7: 3, 5: 3, 8: 4}


def cells(model="main"):
    # tested cells only (enough birds and families on both sides)
    return {tuple(map(int, k.split(","))): v for k, v in CP[model].items() if "auc" in v}


def section():
    C = cells()
    get = lambda a, b, k: C[a, b][k] if (a, b) in C else None  # noqa: E731
    val = [[get(a, b, "auc") for b in ORDER] for a in ORDER]
    lo = [[get(a, b, "lo") for b in ORDER] for a in ORDER]
    hi = [[get(a, b, "hi") for b in ORDER] for a in ORDER]
    tab = matrix("t_second", "Among birds that use habitat A (row), does the output for habitat B (column) pick out those that "
                 "also use B? AUC of the B output, main model, clean images.", [SH[h] for h in ORDER], val, lo, hi, vhi=0.8,
                 diverging=True, note="Blue: the B output is higher for birds that also use B (interval above 0.5); "
                 "darker = stronger. Grey: interval includes 0.5. Red: the B output is <em>lower</em> for those birds (interval below 0.5). &ndash;: fewer than 30 images or 5 families on one side.")
    tested = list(C.values())
    up = [k for k, v in C.items() if v["lo"] > 0.5]
    down = [k for k, v in C.items() if v["hi"] < 0.5]
    same = [k for k in C if GROUP[k[0]] == GROUP[k[1]]]
    up_same = [k for k in up if k in same]
    beat = [k for k in up if C[k]["b_minus_atyp_lo"] > 0]
    lose = [k for k in up if C[k]["b_minus_atyp_hi"] < 0]
    down_txt = "; ".join(f"among {SH[a]} birds, {SH[b]} ({f3(C[a, b]['auc'])})" for a, b in down)
    return f"""
<section class="sec" id="s3">
<h2><span class=n>3</span>Does the model notice a second habitat?</h2>
<p class=lead>Many birds use more than one habitat. Among the birds of one habitat A, those that also use a habitat B should
get a higher output for B, if the model reads something of B in their plumage.</p>
<p>For each pair (A, B), the birds that use A are split into those that also use B and those that do not, and the AUC of the
model's B output measures how well it separates the two (0.5 = not at all). The question is asked in both directions, since
"among Savanna birds, which also use Grassland?" differs from the reverse.</p>
{tab}
<p>The B output is higher for the birds that also use B in {len(up)} of {len(tested)} tested cells, {len(up) - len(up_same)} of
{len(tested) - len(same)} between groups and {len(up_same)} of {len(same)} within a group. It is <em>lower</em> in {len(down)}
cell{'s' if len(down) != 1 else ''}{': ' + down_txt if down else ''}.</p>
<p>A higher B output can have a simpler cause. Birds that also use B use A less, so they look less typical of A: the model
could pick them out only because its A output is lower, without recognizing anything of B. The check compares the B output with
this simpler score, one minus the A output, which knows nothing of B. In the {len(up)} cells where the second habitat is
detected, the B output does better than the simpler score in {len(beat)}, as well in {len(up) - len(beat) - len(lose)} and worse
in {len(lose)}. Only in these {len(beat)} cells does the model point to the right second habitat; in the others it may only see
that the bird is not a typical A bird.</p>
<p class=concl>Among birds of one habitat, the output of a second habitat is usually higher for those that also use it, as
often within groups as between them. Part of this only reflects that mixed birds are less typical of their main habitat.</p>
</section>"""
