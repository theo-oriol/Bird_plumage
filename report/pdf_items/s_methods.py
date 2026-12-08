import csv
import os

from common import RES, f3, cell, table, tr, figure
import figs

# ── Settings ─────────────────────────────────────────────────────────────────
# Methods: models, data, evaluation, how to read the tables, ablations, losses, crop sampling check
ABL = [("A1", "Colour removed", "Hue and saturation set to zero (CIELAB a* = b* = 0); lightness L* kept."),
       ("A2", "Greyscale, standardized lightness", "Colour removed as in A1 and each bird's L* distribution matched to a common "
        "target, so every bird has the same brightness and contrast. Pixels keep their rank, so only the light/dark pattern is left."),
       ("A7", "Light/dark removed", "L* fixed to 50, hue and saturation kept: no light/dark pattern and no shading."),
       ("A5", "Spectral slope flattened", "Fourier amplitude spectrum regraded to a fixed slope (the balance of fine and coarse "
        "detail), phase kept."),
       ("A4", "Directional blur", "Box blur of 17, 41 or 101 px along the body axis or across it, on the whole image before cropping."),
       ("A3", "Block shuffling", "Each crop cut into blocks of 56, 16, 4 or 1 px that are shuffled: texture inside a block and the "
        "colour and lightness histogram are kept, arrangement above the block size is lost. Mean of 3 random shuffles."),
       ("A6", "One colour removed", "One plumage colour class (Delhey et al.) made grey, lightness kept; only birds that have the "
        "colour are affected.")]


def crop_table():
    rows = list(csv.DictReader(open(os.path.join(RES, "crop_sampling.csv"))))
    order = [("8_small", "8 small"), ("8_large", "8 large"), ("4_small_4_large", "4 small + 4 large"),
             ("8_small_8_large", "8 small + 8 large (trained)"), ("16_small_16_large", "16 small + 16 large")]
    out = []
    for key, lab in order:
        r = [x for x in rows if x["config"] == key]
        m = next(x for x in r if x["habitat"] == "macro")
        fl = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
        if key == "8_small_8_large":
            dc = '<td class="na">&ndash;</td>'
        else:
            dc = cell(fl(m["delta"]), fl(m["delta_lo"]), fl(m["delta_hi"]), sign=True)
        out.append(tr(lab, [f"<td>{m['crops_per_bag']}</td>", f"<td>{f3(fl(m['auc']))}</td>", dc,
                            f"<td>{float(m['sd_draws']):.4f}</td>"]))
    return table("t_crops", "Crop sampling check on fold 0 (sham model, clean images): macro AUC with other bags, without "
                 "retraining.", ["Bag (crops per size)", "Crops", "Macro AUC", "&Delta; vs. trained bag", "SD over draws"], out,
                 "&Delta;: macro AUC minus that of the trained bag on the same images, 95% family-bootstrap interval. SD: between "
                 "crop draws (10 for the trained bag, 3 for the others).")


def section(n_img, n_fam):
    abl = [tr(f"{c}", [f'<td class=l>{name}</td>', f'<td class=l style="white-space:normal">{txt}</td>']) for c, name, txt in ABL]
    abl_tab = table("t_abl", "The ablations.", ["Code", "Ablation", "What it does"], abl)
    return f"""
<section class="sec" id="methods">
<h2>Methods</h2>
<p class=noindent><em>This section summarizes the methods; the full protocol of every experiment (data, procedure, measures,
statistics and script) is in the companion document </em>Experiment protocols<em>.</em></p>
<h3>Models and data</h3>
<p>The task is to predict a bird's habitat use, a distribution over ten habitat classes (a species can use several), from
segmented plumage images of the back, belly and side. The model is a multiple-instance network: one prediction from a bag of
16 crops (8 of 128 px resized to 224, 8 of 224 px) taken in equal-length strips along the body, combined by attention. A
regression head predicts the habitat distribution and a classification head the presence of each habitat; this report uses the
regression head.</p>
<p>The <em>main</em> model is trained under ablation: each training bag receives a randomly drawn ablation, or none. For block
shuffling (A3), the block size is drawn once per bag and shared by its 16 crops; only the permutation differs between crops. The
<em>sham</em> model is its twin (same architecture, data, folds, seed and schedule) trained on clean images only. Differences
between the two show what training under ablation changes.</p>
<p>Evaluation uses {n_img:,} images in three folds, each holding out whole families from training ({n_fam} families). Every
image is scored by the model of the fold that held it out.</p>
<h3>How the results are measured</h3>
<p><em>AUC.</em> For one habitat, the ROC-AUC of "habitat present" (share above 0) against the model's output for that habitat:
the probability that a bird that uses the habitat scores higher than one that does not (0.5 = no information). Each fold has
its own model, so only birds of the same fold are compared, and the pairs are summed over the three folds. Groups of habitats
(Forest, Sav/Shrub, Open/arid, Sea, Wetlands) and pairs of groups are scored the same way.</p>
<p><em>Uncertainty.</em> 95% intervals from 500 bootstrap resamples of whole families, the unit the folds hold out. A
difference is called significant when its interval excludes 0. Differences between conditions or models use the same
resamples, so they are paired. Large tables also mark the cells that do not survive Benjamini&ndash;Hochberg control of the false
discovery rate at 5%.</p>
<p><em>Clean images and &Delta;.</em> Clean images are the original images with no ablation. &Delta; is the AUC on the ablated
images minus the AUC on the clean images of the same birds. Removing one colour (A6) only changes the birds that have it, so
its &Delta; is computed on those birds, and their clean AUC is given as <em>before</em>.</p>
{abl_tab}
{figure("f_loss", figs.loss_curves(), "Training and validation loss per epoch, mean of the three folds; band: fold minimum to maximum.")}
{crop_table()}
<p>The trained bag is close to the best: doubling the crops adds a small but consistent gain, small crops alone lose most, and
which crops are drawn hardly matters (the macro AUC varies by less than 0.001 between draws).</p>
</section>"""
