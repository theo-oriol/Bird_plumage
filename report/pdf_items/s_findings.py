from common import f3, val_ci, load

# ── Settings ─────────────────────────────────────────────────────────────────
# Key findings: one paragraph per question, numbers from the result files
RB = load("regression_bootstrap.json")
AN = load("ancestry_check.json")
PC = load("pairwise_check.json")
CP = load("copresence_check.json")
GO = load("group_ovr_ablation_main.json")
HC = load("hist_compare.json")
CA = load("crop_attention.json")
SG = load("sex_groups.json")


def section():
    m, d, s = RB["main"], RB["diff"], RB["sham"]
    mac = AN["macro"]
    pm = PC["main"]
    ok = pm["ok"]
    pv = [pm["auc"][a][b] for i, a in enumerate(ok) for b in ok[i + 1:]]
    cells = [c for c in CP["main"].values() if "auc" in c]
    up = sum(c["lo"] > 0.5 for c in cells)
    g = lambda c: f3(GO["main"][c]["mean_delta"], True)  # noqa: E731
    S, D = HC["sources"], HC["diffs"]
    h1 = D["main_h1 - hist_all"]["pairs"]
    h1_txt = ("about half of the drop under pixel shuffling is the network failing on shuffled images" if h1["mean_ci"][1] < -0.02
              else "the main model reads shuffled images about as well as a model given the same colour and lightness values")
    eq = CA["attention"]
    sd = SG["main"]["diffs"]
    return f"""
<section class="sec" id="findings">
<h2>Key findings</h2>
<ul class=findings>
<li><b>Plumage predicts habitat, beyond ancestry.</b> On families never seen in training the main model reaches a macro AUC of
{val_ci(m['reference']['macro'], m['reference']['macro_lo'], m['reference']['macro_hi'])}; the bird's order alone gives
{f3(mac['order_baseline_all']['auc'])}. On land the model keeps its AUC within orders; at sea and in wetlands habitat and lineage are
confounded (sections 1, 5).</li>
<li><b>Training under ablation makes the model robust, at no cost.</b> On clean images the main model matches its twin trained
on clean images only ({val_ci(d['reference']['macro'], d['reference']['macro_lo'], d['reference']['macro_hi'], True)}), and loses far
less under every ablation: without colour {f3(m['A1']['macro'])} against {f3(s['A1']['macro'])} (section 1).</li>
<li><b>Every pair of habitats is separable; the hard pairs share their birds.</b> Pairwise AUCs range from {f3(min(pv))} to
{f3(max(pv))}; the hard pairs are those whose labels overlap, and they improve once the shared birds are removed (section 2).
Among birds of one habitat, the output of a second habitat is higher for those that also use it in {up} of {len(cells)} cells
(section 3).</li>
<li><b>Specialists are easier to detect.</b> The more a bird depends on a habitat, the higher the AUC; birds that use a habitat
a little keep the per-habitat AUCs moderate (section 4).</li>
<li><b>No single cue is indispensable.</b> For the main model, removing colour costs {g('A1')} group AUC, all light/dark
{g('A7')}, colour and the lightness distribution together {g('A2')}. In mean pair AUC, a model given only the colour histogram
reaches {f3(S['hist_ab']['pairs']['mean'])}, only the lightness histogram {f3(S['hist_L']['pairs']['mean'])}, both
{f3(S['hist_all']['pairs']['mean'])}; the network reaches {f3(S['main_A2']['pairs']['mean'])} from the grey light/dark pattern alone and
{f3(S['main_clean']['pairs']['mean'])} on clean images. The arrangement adds at most
{f3(D['main_clean - hist_all']['pairs']['mean'], True)} on top of colour and lightness; {h1_txt} (section 6).</li>
<li><b>The model combines many crops of the plumage.</b> Large crops take {round(100 * eq['clean']['share_224'])}% of the attention,
but setting every weight equal costs almost nothing (section 7).</li>
<li><b>View and sex change which groups are recognized, not the cues.</b> The back is better for the land groups, the belly for
the sea; averaging the three views gains {f3(sd['3 views - Back']['mean'], True)} over the back. Females are predicted slightly
better ({f3(sd['F - M']['mean'], True)}), only in sexually dimorphic species ({f3(sd['high: F - M']['mean'], True)} in the most
dimorphic third), from the same cues as males (section 8).</li>
<li><b>Limits.</b> A drop under an ablation mixes lost information with the network's difficulty in reading altered images.
Habitat labels are fractional and overlap, which bounds how well some pairs can be separated. Every interval is a 95%
family-bootstrap interval.</li>
</ul>
</section>"""
