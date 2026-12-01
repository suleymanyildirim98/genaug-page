#!/usr/bin/env python3
"""Build the HR->LR generator (lr_generation) run log for lrgen.html.

One tab per training run (Run 1, Run 2, ...). Each run has a description, its variables, a quantitative-metrics table
and a realism table (both seeds), degradation matching on the hand-cropped references where measured, and two visual
sets: the textured DRealSR reference sweep and the hand-crop sweep.

Reads from WORK_DIR/evaluations (written by hr2lr.realism_stats, hr2lr.reference_sweep and the hand-crop sweep) and
writes assets/lrgen/data.json plus JPEG copies of the figures under assets/lrgen/img/<run>/.

    python scripts/sync_lrgen_results.py [--work-dir /scratch/suleymanyildirim22/lr_generation_work]

Every number on the page comes from these files; the descriptions below are the experiment notes.
"""
import argparse
import datetime as dt
import json
import shutil
import statistics as st
from pathlib import Path

from PIL import Image

PAGE = Path(__file__).resolve().parents[1]
OUT = PAGE / 'assets' / 'lrgen'
P = 'DRealSR_x4_S_'
REALISM = ['DRealSR_x4_S_native_metrics_realism', 'DRealSR_x4_S_native_metrics_deresnet64_realism',
           'DRealSR_x4_S_native_metrics_nce_realism', 'DRealSR_x4_S_native_metrics_nce_weights_realism',
           'DRealSR_x4_S_native_metrics_nce01_gan_realism', 'DRealSR_x4_S_native_metrics_x5nce_s0_realism',
           'DRealSR_x4_S_native_metrics_x5nce_s1_realism'] + [f'DRealSR_x4_S_native_metrics_{t}_s{s}_realism'
                                                            for t in ('ownonly', 'capmean', 'hrneg', 'hrneg005', 'delta', 'delta02', 'delta05', 'delta02b8', 'dsynrec', 'synrec', 'dsynnce', 'dcos01', 'dcos02', 'dcos05', 'dcossyn', 'dcos02syn', 'ownsyn', 'hyb01', 'hyb02', 'crit01', 'crit02', 'branch', 'colpair', 'nonflat', 'enc3e6', 'samecol', 'samecolenc', 'lplpips', 'negk4', 'lplpipsnegk4', 'vgglpips') for s in (0, 1)]
HAND = {64: 'hand_crops_nref64_last'}
N = 'nref64_deresnet_nlpips'

SHARED = [['Data', 'DRealSR ×4 train split, camera-balanced sampling, 256 px HR / 64 px LR crops'],
          ['Training', '50k steps, generator body frozen until 10k, bf16'],
          ['Base losses', 'native low-pass MSE 1.0 and native power spectrum (PSD, YCbCr) 0.1, both on the 64 px output'],
          ['Reference', 'a native LR crop from another capture, encoded by a frozen degradation encoder'],
          ['Evaluation', '744 DRealSR ×4 test crops, last checkpoint, seeds 0 and 1, native 64 px output (256 px output area-downscaled by 4)']]

RUNS = [
    dict(key='nref_x5', size=128, emb=None, base=None,
         title='X5 encoder, 128 px reference, grid LPIPS',
         vars=[['Encoder', 'X5 (frozen, 128-d)'], ['Reference size', '128 px'], ['Perceptual loss', 'LPIPS 2.0 on the 256 px grid'],
               ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='The starting point of this series: the reference-conditioned generator with LPIPS computed on the 256 px HR grid.',
         purpose='Baseline for the perceptual-loss and encoder comparisons.',
         findings=['Reference point for Runs 2–6.'],
         verdict='Baseline.'),
    dict(key='nref_x5_nlpips', size=128, emb=None, base='nref_x5',
         title='Native LPIPS instead of grid LPIPS',
         vars=[['Encoder', 'X5'], ['Reference size', '128 px'], ['Perceptual loss', 'LPIPS 2.0 on the native 64 px output'],
               ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='LPIPS moved from the 256 px grid to the native 64 px LR; everything else as Run 1.',
         purpose='Only the native LR is used. Grid LPIPS also constrains the content inside each 4×4 block, which never reaches the LR.',
         findings=['Best LPIPS and DISTS of the X5 128 px runs on both seeds.',
                   'FID ties with the discriminator run (Run 4), 37.5 vs 37.3.'],
         verdict='Native LPIPS is better than grid LPIPS for the native output.'),
    dict(key='nref_x5_nolpips', size=128, emb=None, base='nref_x5',
         title='No LPIPS',
         vars=[['Encoder', 'X5'], ['Reference size', '128 px'], ['Perceptual loss', 'none'], ['Discriminator', 'none'],
               ['Degradation loss', 'none']],
         summary='Run 1 without any perceptual loss: only native low-pass MSE and PSD.',
         purpose='Check whether LPIPS is needed at all.',
         findings=['Clearly worse quality: FID about 47 vs 38.', 'Outputs change most with the noise input.'],
         verdict='LPIPS is needed.'),
    dict(key='nref_x5_gan002', size=128, emb=None, base='nref_x5',
         title='Grid LPIPS + native discriminator',
         vars=[['Encoder', 'X5'], ['Reference size', '128 px'], ['Perceptual loss', 'LPIPS 2.0 on the 256 px grid'],
               ['Discriminator', 'native, weight 0.02, lr 1e-4, from 10k steps'], ['Degradation loss', 'none']],
         summary='Run 1 plus a discriminator on the native 64 px output.',
         purpose='Test whether adversarial training adds camera-specific realism.',
         findings=['Best camera-detail slope of the X5 runs (about 0.96) and more use of the noise input than Runs 1–2.', 'Small PSNR cost; FID level with Run 2.'],
         verdict='The discriminator helps realism without hurting FID.'),
    dict(key='nref64_x5', size=64, emb=None, base='nref_x5',
         title='X5 encoder, 64 px reference',
         vars=[['Encoder', 'X5'], ['Reference size', '64 px (centre of the 128 px native reference)'],
               ['Perceptual loss', 'LPIPS 2.0 on the 256 px grid'], ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='As Run 1, but the encoder sees a 64 px reference (256 px of HR area).',
         purpose='Hand-picked references are small; measure the cost of a 64 px reference.',
         findings=['Quality within seed noise of Run 1; training loss about 5% higher.',
                   'Slightly less of the per-camera detail spread is reproduced.'],
         verdict='64 px references are usable at a small cost.'),
    dict(key='nref_deresnet', size=128, emb=None, base='nref_x5',
         title='DEResNet encoder, 128 px reference',
         vars=[['Encoder', 'DEResNet (S3Diff, frozen, 256-d)'], ['Reference size', '128 px'],
               ['Perceptual loss', 'LPIPS 2.0 on the 256 px grid'], ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='Run 1 with DEResNet as the degradation encoder.',
         purpose='X5 sees the hand-cropped references as almost identical; DEResNet separates them more.',
         findings=['Ties with X5 (Run 1) within seed noise.'],
         verdict='No gain from switching encoders at 128 px.'),
    dict(key='nref64_deresnet', size=64, emb='grid LPIPS', base='nref64_x5',
         title='DEResNet encoder, 64 px reference',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'LPIPS 2.0 on the 256 px grid'],
               ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='Run 5 with DEResNet as the degradation encoder.',
         purpose='The configuration used for the hand-cropped 64 px references.',
         findings=['Ties with X5 64 px (Run 5) within seed noise.',
                   'On the hand crops, outputs follow how blurry the reference is, not its noise or JPEG artefacts.'],
         verdict='Base for the all-native runs.'),
    dict(key=N, size=64, emb='native LPIPS', base='nref64_deresnet',
         title='All-native DEResNet 64 px',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'LPIPS 2.0 on the native 64 px output'],
               ['Discriminator', 'none'], ['Degradation loss', 'none']],
         summary='Every loss at native resolution: Run 7 with LPIPS moved to the native LR.',
         purpose='Repeat the native-LPIPS gain of Run 2 with the DEResNet 64 px setup.',
         findings=['Better than Run 7 on both seeds: LPIPS about 8% lower, FID about 2.8 points better.',
                   'The native sweep is clean on flat regions. (Stripes seen in an earlier sweep were in the 256 px output inside 4×4 blocks, which average out in the native LR.)'],
         verdict='Best quality of all runs.'),
    dict(key=f'{N}_gan002', size=64, emb='native LPIPS + disc', base=N,
         title='All-native + discriminator',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02, lr 1e-4, from 10k steps'], ['Degradation loss', 'none']],
         summary='Run 8 plus the native discriminator.',
         purpose='Add camera-specific realism on top of the best-quality run.',
         findings=['Per-camera detail spread almost fully reproduced (slope about 0.97); more use of the noise input.',
                   'FID unchanged within seed noise.'],
         verdict='Best realism at no quality cost.'),
    dict(key=f'{N}_nce01', size=64, emb='native LPIPS + deg NCE 0.1', base=N,
         title='All-native + degradation loss 0.1',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'none'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, τ 0.1, τ_t 0.05, K 4, from 10k steps (1k ramp)']],
         summary='Run 8 plus a contrastive degradation loss. Each HR crop is generated with four references from the batch (same '
                 'noise); for each reference, DEResNet must pick the output it produced. Near-identical references share the target.',
         purpose='In Runs 7–9 the outputs did not follow their reference. With identical content in all four outputs, only the '
                 'degradation can decide which output belongs to which reference.',
         findings=['Outputs follow their reference: own reference ranked closest 54% of the time (chance 25%).',
                   'Costs about 4 FID points against Run 8.',
                   'In the native sweep the Canon reference makes grass and edges clearly more contrasty, and the striped-facade reference (panasonic_187) puts a faint repeating pattern on a flat wall: reference texture leaks into the native LR.'],
         verdict='The loss works, at a quality cost.'),
    dict(key=f'{N}_nce005', size=64, emb='native LPIPS + deg NCE 0.05', base=N,
         title='All-native + degradation loss 0.05',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'none'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.05']],
         summary='Run 10 with half the degradation-loss weight.',
         purpose='Find a weight with less quality cost.',
         findings=['Own reference ranked closest 38%.', 'FID cost about 3 points against Run 8.'],
         verdict='In between Runs 8 and 10.'),
    dict(key=f'{N}_nce002', size=64, emb='native LPIPS + deg NCE 0.02', base=N,
         title='All-native + degradation loss 0.02',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'none'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.02']],
         summary='Run 10 with a fifth of the degradation-loss weight.',
         purpose='Lowest weight of the sweep.',
         findings=['Already costs about 3 FID points, with no matching gain (25%, chance).'],
         verdict='Too weak to help, still costs quality.'),
    dict(key=f'{N}_nce005_gan002', size=64, emb='native LPIPS + deg NCE 0.05 + disc', base=f'{N}_gan002',
         title='All-native + degradation loss 0.05 + discriminator',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'], ['Degradation loss', 'soft-target InfoNCE, weight 0.05']],
         summary='Run 11 plus the native discriminator.',
         purpose='Check whether the discriminator recovers the quality lost to the degradation loss.',
         findings=['Recovers part of the FID cost (about 39.5 vs 40.7 for Run 11).',
                   'Keeps 38% own-reference ranking; per-camera detail slope about 0.97.'],
         verdict='The discriminator offsets part of the degradation-loss cost.'),
    dict(key=f'{N}_nce01_gan002', size=64, emb='native LPIPS + deg NCE 0.1 + disc', base=f'{N}_gan002',
         title='All-native + degradation loss 0.1 + discriminator',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'], ['Degradation loss', 'soft-target InfoNCE, weight 0.1']],
         summary='Run 10 plus the native discriminator.',
         purpose='Keep the strongest reference-following while recovering quality.',
         findings=['Keeps 54% own-reference ranking with FID 40.5 vs 41.8 for Run 10.',
                   'Outputs spread much more like the references do: output-vs-output similarity 0.82 vs 0.95 for Run 9 (references: 0.76).',
                   'The texture leak of Run 10 remains in the native sweep but is weaker and blotchier with the discriminator.'],
         verdict='Best trade-off for reference-following.'),
    dict(key='nref64_x5_nlpips_nce01_gan002', size=64, emb='X5 + native LPIPS + deg NCE 0.1 (X5 judge) + disc', base=f'{N}_nce01_gan002',
         title='Run 14 with the X5 encoder (conditioning and degradation loss)',
         vars=[['Encoder', 'X5 (frozen, 128-d), also judges the degradation loss'], ['Reference size', '64 px'],
               ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, on L2-normalised X5 embeddings']],
         summary='Run 14 with DEResNet replaced by X5 everywhere: X5 encodes the reference and X5 embeddings of the output and '
                 'the references define the degradation loss.',
         purpose='Runs 10 and 14 copy reference texture into the output (a lattice on flat walls and doubled edges with the '
                 'panasonic_187 reference). Test whether this comes from DEResNet mixing content into its degradation embedding.',
         findings=['The texture leak is gone. Fine texture on flat regions with the panasonic_187 reference (high-pass std, '
                   'seed 0 sweep, real LR 2.41 for comparison): 3.13, the same as Run 8 without a degradation loss (3.08); Run 14: 3.62.',
                   'Better quality than Run 14 on both seeds: LPIPS 0.0329 vs 0.0385, FID 38.5 vs 40.5.',
                   'Reference following is weak: outputs change little between references, much like Run 8. Judged by '
                   'DEResNet the own reference is ranked closest 25% of the time (chance), vs 54% for Run 14; judged by '
                   'X5 it is 50%, vs 33–42% for the other runs.',
                   'X5 sees the four hand-cropped references as nearly identical (cosine 0.98), so the loss has little to separate.'],
         verdict='Changing the encoder removes the artifacts, but mostly because the X5 loss asks for very little reference '
                 'dependence. It does not give artifact-free reference following.'),
    dict(key=f'{N}_nce01_gan002_ownonly', size=64, emb='deg NCE 0.1 + disc, own-only target', base=f'{N}_nce01_gan002',
         title='Run 14 with an own-reference-only degradation loss',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, own-reference question only, scored against the target LR']],
         summary='As Run 14, but the degradation loss asks only "which of the 4 outputs was made with the own reference?", and '
                 'scores it against the DEResNet embedding of the target LR instead of the reference crop. The 3 cross-reference '
                 'outputs are only distractors.',
         purpose='The target LR shares the reference\'s capture but not its content, so copying reference texture should no '
                 'longer raise the score.',
         findings=['The texture leak is about halved: flat-region fine texture with panasonic_187 3.37 (Run 8: 3.08, Run 14: 3.62), '
                   'but a faint lattice is still visible on the flat wall.',
                   'Reference following drops from 54% to 42% own ranked closest (chance 25%); output-vs-output similarity 0.87 '
                   '(Run 14: 0.82, references: 0.76).',
                   'Quality between Run 8 and Run 14: LPIPS 0.0360, FID 40.0.'],
         verdict='Partial fix: less leak, less reference following. The leak is not fully removed.'),
    dict(key=f'{N}_nce01_gan002_capmean', size=64, emb='deg NCE 0.1 + disc, capture-mean target', base=f'{N}_nce01_gan002',
         title='Run 14 with capture-mean degradation targets',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, each reference scored against the mean embedding of its capture']],
         summary='As Run 14, but each reference\'s target is the mean DEResNet embedding of about 260 crops from the other, '
                 'non-overlapping patches of its capture, instead of the reference crop.',
         purpose='Averaging over many crops of the same photo keeps the degradation and removes the specific texture that leaked.',
         findings=['The averaged targets barely separate cameras (cosine 0.93 same camera vs 0.92 different camera), so the loss '
                   'asks for little.',
                   'Reference following is lost: 21% own ranked closest (chance 25%); output-vs-output similarity 0.96, like Run 8.',
                   'Flat-region fine texture with panasonic_187 3.36: still above Run 8 (3.08), with a faint diagonal pattern on the wall.',
                   'LPIPS 0.0350, FID 39.1.'],
         verdict='Does not work: averaging removes the degradation differences along with the content.'),
    dict(key=f'{N}_nce01_gan002_hrneg', size=64, emb='deg NCE 0.1 + disc, HR negative', base=f'{N}_nce01_gan002',
         title='Run 14 with the reference HR as a negative in the degradation loss',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, plus the reference\'s own HR (downscaled) as an extra negative, '
                'weighted by how far the reference LR is from its HR']],
         summary='As Run 14, but each output must also be farther from the DEResNet embedding of the reference\'s clean HR '
                 '(area-downscaled to native) than from its reference LR. The HR negative is weighted by 1 − cos(ref LR, ref HR) '
                 '/ 0.1, so it is off for near-clean references.',
         purpose='The HR and LR of the reference share content and differ only in degradation, so pushing away from the HR '
                 'should reward the degradation and not the content.',
         findings=['The leak gets worse: flat-region fine texture with panasonic_187 4.29 (Run 14: 3.62, Run 8: 3.08, real LR: 2.41). '
                   'The montage shows bright fragments of the reference copied into the output corners.',
                   'Strongest reference following of all runs: 62% own ranked closest (Run 14: 54%, chance 25%); '
                   'output-vs-output similarity 0.74.',
                   'Worst quality of the DEResNet runs on both seeds: LPIPS 0.0452, FID 43.7 (Run 14: 0.0385, 40.5).'],
         verdict='Does not work: the HR negative pushes the outputs further from clean content, so the generator copies more of '
                 'the reference, not less.'),
    dict(key=f'{N}_nce005_gan002_hrneg', size=64, emb='deg NCE 0.05 + HR negative 0.05 + disc', base=f'{N}_nce01_gan002',
         title='Run 18 with the total degradation weight matched to Run 14',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE + HR negative, weight 0.05 + 0.05, total 0.1 as in Run 14']],
         summary='As Run 18, but both degradation terms at 0.05, so the total degradation weight equals Run 14\'s 0.1 '
                 '(Run 18 had 0.2).',
         purpose='Separate the effect of the HR negative from the doubled loss strength of Run 18. Run 12 (soft-target InfoNCE 0.05 '
                 '+ disc, no HR negative) is the control for the HR term itself.',
         findings=['Matching the weight explains part of Run 18\'s leak, not all: flat-region fine texture with panasonic_187 3.89 '
                   '(Run 18: 4.29, Run 14: 3.62, Run 12: 3.44, real LR: 2.41). The montage still shows the lattice and a bright '
                   'border artefact.',
                   'Reference following as Run 14: 54% own ranked closest (chance 25%); output-vs-output similarity 0.80.',
                   'LPIPS 0.0396, FID 41.3: worse than Run 14 (0.0385, 40.5) and Run 12 (0.0351, 39.5).'],
         verdict='The HR negative itself increases the leak, also at a fair weight. Dropped.'),
    dict(key=f'{N}_nce01_gan002_delta', size=64, emb='deg NCE 0.1 + disc, delta target', base=f'{N}_nce01_gan002',
         title='Run 14 with the degradation direction as the target (delta target)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, target normalize(J(r) − J(h)) with h the reference\'s clean HR']],
         summary='As Run 14, but each reference\'s target is its degradation direction normalize(J(r) − J(h)): the DEResNet '
                 'embedding of the reference LR minus that of its own HR (area-downscaled). The condition stays E(r), so no HR is '
                 'needed at inference.',
         purpose='Copying the reference\'s content raises the similarity to J(r) and J(h) alike, so it no longer raises the score; '
                 'only moving along the reference\'s LR-versus-HR difference does.',
         findings=['The leak is gone: flat-region fine texture with panasonic_187 3.22 (Run 9 without degradation loss: 3.23, '
                   'Run 14: 3.62, real LR: 2.41); no lattice on the flat wall in the montage.',
                   'Reference following is kept at a moderate level: matched minus unmatched similarity 0.11 (Run 14: 0.18, '
                   'Run 12: 0.12, Run 8: 0.04); output-vs-output similarity 0.90 (Run 14: 0.82, Run 8: 0.95); own ranked closest 33% '
                   '(chance 25%; 24 cases, noisy).',
                   'Better quality than Run 14: LPIPS 0.0364, FID 39.7 (Run 14: 0.0385, 40.5); highest output diversity of the '
                   'DEResNet runs (0.016).'],
         verdict='Best trade-off so far: Run 12-level reference following without its leak. Candidate base for the next runs.'),
    dict(key=f'{N}_nce02_gan002_delta', size=64, emb='deg NCE 0.2 + disc, delta target', base=f'{N}_nce01_gan002_delta',
         title='Run 20 with the delta-target weight doubled (0.2)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.2, delta target normalize(J(r) − J(h))']],
         summary='As Run 20, with the degradation loss weight raised from 0.1 to 0.2.',
         purpose='With the delta target, copying reference content no longer pays, so a stronger weight should buy reference '
                 'following without bringing the leak back.',
         findings=['No extra leak: flat-region fine texture with panasonic_187 3.23 on seed 0 (Run 20: 3.22, Run 14: 3.62, real LR: '
                   '2.41); the montage shows only faint horizontal streaks on the flat wall, no lattice.',
                   'Stronger reference following: matched minus unmatched similarity 0.16 (Run 20: 0.11, Run 14: 0.18); own in '
                   'closest 2 88% (Run 20: 67%, Run 14: 100%); output-vs-output similarity 0.84.',
                   'Quality drops: LPIPS 0.0414, FID 43.0 (Run 20: 0.0364, 39.7; Run 14: 0.0385, 40.5).'],
         verdict='Following close to Run 14 without its leak, but quality falls below Run 14.'),
    dict(key=f'{N}_nce05_gan002_delta', size=64, emb='deg NCE 0.5 + disc, delta target', base=f'{N}_nce01_gan002_delta',
         title='Run 20 with the delta-target weight at 0.5',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.5, delta target normalize(J(r) − J(h))']],
         summary='As Run 20, with the degradation loss weight raised from 0.1 to 0.5.',
         purpose='Find where the delta target stops paying off as its weight grows.',
         findings=['Strongest following of the delta runs: matched minus unmatched similarity 0.18 (Run 14: 0.18); own ranked '
                   'closest 63%, own in closest 2 88%; output-vs-output similarity 0.79.',
                   'The leak returns in another form: flat-region fine texture with panasonic_187 4.03 on seed 0 (Run 14: 3.62); the '
                   'montage shows bright border artefacts on the image edges instead of a lattice.',
                   'Much worse quality: LPIPS 0.0585, FID 55.9 (Run 20: 0.0364, 39.7).'],
         verdict='Too strong: the encoder is gamed through border artefacts and quality collapses. Dropped.'),
    dict(key=f'{N}_nce02_gan002_delta_b8', size=64, emb='deg NCE 0.2 + disc, delta target, border 8', base=f'{N}_nce02_gan002_delta',
         title='Run 21 with the degradation loss on the output interior (border crop)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.2, delta target, on the central 48 px (8 px border dropped)']],
         summary='As Run 21 (delta 0.2), but outputs and targets are embedded on their central 48 px only, so edge pixels cannot '
                 'raise the degradation score.',
         purpose='Run 22 (delta 0.5) gamed the encoder with bright borders. Test whether removing the edges from the loss recovers '
                 'quality at weight 0.2.',
         findings=['Quality is not recovered: LPIPS 0.0414, FID 42.2 (Run 21: 0.0414, 43.0; Run 20: 0.0364, 39.7). A check on the '
                   'existing runs showed the same: Run 21 is 14% worse than Run 20 in LPIPS on the full 64 px, the central 48 px and '
                   'the central 32 px alike, so the drop is not at the border.',
                   'Reference following falls back to Run 20\'s level: matched minus unmatched similarity 0.10 (Run 21: 0.16, Run 20: '
                   '0.11), own in closest 2 63%. Part of Run 21\'s extra following was read from the border.',
                   'Leak unchanged: flat-region fine texture with panasonic_187 3.21 on seed 0 (Run 20: 3.22).'],
         verdict='No gain: the border crop removes the extra following but not the quality cost. Dropped.'),
    dict(key=f'{N}_nce01_gan002_delta_synrec', size=64, emb='delta 0.1 + disc + synthetic recon', base=f'{N}_nce01_gan002_delta',
         title='Run 20 + synthetic same-content pairs in the reconstruction losses',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE + synthetic reconstruction, weight 0.1 + 1.0, delta target on real batches']],
         summary='As Run 20, plus synthetic pairs: each step 4 HRs x 4 known degradations (anisotropic blur, x4 area, noise, JPEG; '
                 'blur range matched to DRealSR). The reference is the degradation applied to another HR, the target the same '
                 'degradation applied to the input HR; the native losses (low-pass MSE, LPIPS, PSD) are applied against it. The '
                 'discriminator sees real batches only.',
         purpose='Teach reference following with an exact target: only applying the reference\'s degradation to the input reaches '
                 'it, and copying the reference\'s content raises the loss. No encoder in this term.',
         findings=['Synthetic benchmark (known degradations on test HRs, no encoder): strong following, own target closest 51% '
                   '(Run 20: 29%, chance 25%), low-pass PSNR to the exact target 39.8 dB (Run 20: 33.8); leak over signal 0.40 '
                   '(Run 20: 0.73).',
                   'On real references the following does not improve: matched minus unmatched similarity 0.11 (Run 20: 0.11).',
                   'Real-data quality: LPIPS 0.0366 (Run 20: 0.0364), FID 41.2 (39.7). Diversity halves (0.008, Run 20: 0.016) and '
                   'the outputs carry sharper speckled fine detail than the real LR: flat-region fine texture with panasonic_187 '
                   '3.68 on seed 0 (Run 20: 3.22).'],
         verdict='Follows synthetic degradations well, but this does not transfer to real references and the outputs get an '
                 'oversharp synthetic look.'),
    dict(key=f'{N}_gan002_synrec', size=64, emb='disc + synthetic recon', base=f'{N}_gan002',
         title='Run 9 + synthetic same-content pairs in the reconstruction losses (no encoder in the loss)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'synthetic reconstruction, weight 1.0, no InfoNCE']],
         summary='As Run 9 (no degradation loss), plus the synthetic reconstruction term of Run 24. No encoder anywhere in the loss.',
         purpose='Test whether synthetic pairs alone teach reference following, without the encoder-based loss.',
         findings=['Synthetic benchmark as Run 24: own target closest 51%, low-pass PSNR 39.6 dB, leak over signal 0.43 (Run 9: 28%, '
                   '34.2 dB, 0.68).',
                   'Weak following on real references: matched minus unmatched similarity 0.05 (Run 9: 0.04, Run 20: 0.11); '
                   'output-vs-output similarity 0.95.',
                   'Best LPIPS of the new runs, 0.0346, FID 39.9 (Run 9: 0.0336, 37.9); diversity halves (0.009) and flat-region '
                   'fine texture rises to 3.87 on seed 0 (Run 9: 3.23).'],
         verdict='Synthetic following does not transfer to real references; the synthetic targets add oversharp texture.'),
    dict(key=f'{N}_nce01_gan002_delta_synnce', size=64, emb='delta 0.1 + disc + synthetic InfoNCE', base=f'{N}_nce01_gan002_delta',
         title='Run 20 + synthetic same-content pairs inside the degradation loss only',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE + synthetic InfoNCE, weight 0.1 + 0.1, delta target on real batches']],
         summary='As Run 20, plus a second soft-target InfoNCE on the same synthetic pairs as Run 24: each output G(x, z, E(r_k)) is '
                 'scored against J(y_k), the DEResNet embedding of the exact synthetic target. The target has the output\'s own '
                 'content, so only the degradation can pick the answer. No pixel loss on the synthetic targets.',
         purpose='Use synthetic pairs only in the degradation loss, keeping the image losses on real data.',
         findings=['Lowest leak of all runs: flat-region fine texture with panasonic_187 3.13 on seed 0 and 3.03 on seed 1 (Run 20: '
                   '3.22 / 3.35, Run 9 without degradation loss: 3.23); clean flat wall in the montage. Leak over signal on the '
                   'synthetic benchmark 0.65 (Run 20: 0.73).',
                   'Reference following as Run 20: matched minus unmatched similarity 0.11, own in closest 2 67%.',
                   'Quality as Run 20 or slightly better: LPIPS 0.0357, FID 40.1 (Run 20: 0.0364, 39.7); diversity 0.015.'],
         verdict='Small but consistent gain over Run 20: less leak at equal following and quality. New best base.'),
    dict(key=f'{N}_nce01_gan002_deltacos', size=64, emb='delta-cos 0.1 + disc', base=f'{N}_nce01_gan002_delta',
         title='Run 20 with the delta target compared direction to direction (cosine)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, delta target, output side as direction (cosine)']],
         summary='As Run 20, with one change in the degradation loss. In Runs 20–22 the output side of the delta InfoNCE was the plain embedding n(J(o)). Since J(x) is the same for the four '
                 'outputs of one HR it cancels in the softmax, so the score equals the unnormalised projection of the output\'s '
                 'direction J(o) - J(x) on the target direction, which also rewards overshooting along it. Here the output side is '
                 'the normalised direction n(n(J(o)) - n(J(x_down))), x_down the area-downscaled input HR: the score is the cosine '
                 'between the output\'s and the reference\'s degradation directions.',
         purpose='Remove the reward for exaggerating the degradation, which may explain the quality loss at higher weights.',
         findings=['Less leak and more diversity: flat-region fine texture with panasonic_187 2.91 / 2.76 (Run 20: 3.22 / 3.35, '
                   'real LR 2.41); diversity 0.023 (Run 20: 0.016).',
                   'Slightly lower quality: LPIPS 0.0381, FID 41.4 (Run 20: 0.0364, 39.7).',
                   'Less following on hand crops: matched minus unmatched similarity 0.088 (Run 20: 0.111). Synthetic benchmark '
                   'unchanged (own target closest 28%, leak over signal 0.72).'],
         verdict='Cleaner fine texture and more diversity, but part of Run 20\'s following came from the overshoot and is gone.'),
    dict(key=f'{N}_nce02_gan002_deltacos', size=64, emb='delta-cos 0.2 + disc', base=f'{N}_nce02_gan002_delta',
         title='Run 21 with the delta target compared direction to direction (cosine)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.2, delta target, output side as direction (cosine)']],
         summary='As Run 21 (delta at weight 0.2), with the cosine output side of Run 27.',
         purpose='Test whether a higher weight is safe once overshooting no longer pays.',
         findings=['Quality as Run 21: LPIPS 0.0431, FID 44.4 (Run 21: 0.0414, 43.0).',
                   'Lowest leak of all runs: flat-region fine texture 2.65 / 2.50, closest to the real LR (2.41); diversity 0.025.',
                   'Following 0.110, below Run 21 (0.157) and equal to Run 20 (0.111).'],
         verdict='The quality cost of weight 0.2 is not caused by overshooting; the cosine form mainly lowers leak.'),
    dict(key=f'{N}_nce05_gan002_deltacos', size=64, emb='delta-cos 0.5 + disc', base=f'{N}_nce05_gan002_delta',
         title='Run 22 with the delta target compared direction to direction (cosine)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.5, delta target, output side as direction (cosine)']],
         summary='As Run 22 (delta at weight 0.5), with the cosine output side of Run 27.',
         purpose='Same test at the weight where Run 22 broke down.',
         findings=['Better than Run 22: LPIPS 0.0516, FID 50.4 (Run 22: 0.0585, 55.9); flat-region fine texture 2.77 / 3.06 '
                   '(Run 22: 4.03 / 3.69); no bright borders in the montage.',
                   'Still clearly worse than weight 0.1. Following 0.136 (Run 22: 0.184).'],
         verdict='The cosine form removes part of the damage at high weight, but 0.5 is still too strong.'),
    dict(key=f'{N}_nce01_gan002_deltacos_synnce', size=64, emb='delta-cos 0.1 + disc + synthetic InfoNCE', base=f'{N}_nce01_gan002_deltacos',
         title='Run 26 with the cosine delta target',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE + synthetic InfoNCE, weight 0.1 + 0.1, delta target (cosine)']],
         summary='As Run 26 (delta 0.1 + synthetic InfoNCE 0.1), with the cosine output side of Run 27 in the real branch. The '
                 'synthetic InfoNCE is unchanged.',
         purpose='A/B: synthetic InfoNCE on top of the cosine delta (vs Run 27), and the cosine delta with the synthetic branch on '
                 '(vs Run 26).',
         findings=['vs Run 27: following 0.104 (0.088), leak over signal on the synthetic benchmark 0.64 (0.72), quality equal '
                   '(LPIPS 0.0381, FID 40.7).',
                   'vs Run 26: lower leak (flat-region fine texture 2.84 / 2.87 vs 3.13 / 3.03) and more diversity (0.022 vs 0.015), '
                   'slightly lower quality (LPIPS 0.0381 vs 0.0357) and following (0.104 vs 0.113).'],
         verdict='The synthetic branch again adds a small, consistent gain in following and leak.'),
    dict(key=f'{N}_nce02_gan002_deltacos_synnce', size=64, emb='delta-cos 0.2 + disc + synthetic InfoNCE', base=f'{N}_nce02_gan002_deltacos',
         title='Run 28 + synthetic InfoNCE',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE + synthetic InfoNCE, weight 0.2 + 0.1, delta target (cosine)']],
         summary='As Run 30 with the real delta branch at weight 0.2.',
         purpose='The same A/B at the higher delta weight.',
         findings=['vs Run 28: following 0.118 (0.110), leak over signal 0.67 (0.74), LPIPS 0.0411 (0.0431), FID 44.1 (44.4).',
                   'Flat-region fine texture 2.75 / 2.57; diversity 0.023.'],
         verdict='Same small gain from the synthetic branch; quality still below weight 0.1.'),
    dict(key=f'{N}_nce01_gan002_ownsynth', size=64, emb='own real + 3 synthetic InfoNCE 0.1 + disc', base=f'{N}_nce01_gan002',
         title='Degradation loss on the own real reference plus 3 synthetic references (no cross-image real references)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, own real reference + 3 synthetic references, plain embedding targets']],
         summary='The real cross references of the degradation loss are replaced by synthetic ones. For each of 4 HRs x, the '
                 'candidates are the own real reference (target J(y), y the real LR of x) and 3 synthetic references D(h) on other '
                 'HRs (target J(D(x))). Every target has x\'s content, so the plain embedding is the exact target; no delta. '
                 'Synthetic outputs are used only in this loss.',
         purpose='Use exact same-content targets for every candidate.',
         findings=['Best quality of the reference-conditioned runs: LPIPS 0.0331, FID 38.2.',
                   'Almost no following of real references: matched minus unmatched similarity 0.041 (Run 20: 0.11, Run 27: 0.088); '
                   'the outputs with the matched and the panasonic_187 reference are nearly identical in the montage.',
                   'Synthetic benchmark: own target closest 30%, leak over signal 0.59 (lowest, because the outputs change little '
                   'with the reference). In training the real-reference output picked the real LR 75% of the time.'],
         verdict='Without cross-image real references the model stops following real references; synthetic comparisons do not '
                 'replace them.'),
    dict(key=f'{N}_nce01_gan002_hybrid', size=64, emb='hybrid 0.1 + disc', base=f'{N}_nce01_gan002_deltacos',
         title='Hybrid score: cosine delta minus a spectral transfer distance',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, score = delta cos - spectral distance / d0 (lambda 1)']],
         summary='As Run 27, with the InfoNCE score cos(delta) - d_spec. d_spec compares the 16-band radial power transfer ratio '
                 'log10 P(LR)/P(HR down) of the output with that of the reference, weighted by band reliability and gated on flat '
                 'windows. No synthetic branch.',
         purpose='Stage 1 of the plan: the hybrid score was the best hand-made score without training (76% top-1 of 11 recipes).',
         findings=['Real following, delta top-1 of 10: 16.4% (Run 27: 17.8%, Run 20: 22.1%).',
                   'Quality slightly below Run 27: LPIPS 0.0380, FID 42.4; diversity 0.022; flat-region fine texture 2.59.',
                   'Hand-crop gap 0.058 (Run 27: 0.088); synthetic benchmark leak over signal 0.65.'],
         verdict='Failed: no gain in following and a small loss in quality. The hand-made spectral term does not transfer to real references.'),
    dict(key=f'{N}_nce02_gan002_hybrid', size=64, emb='hybrid 0.2 + disc', base=f'{N}_nce01_gan002_hybrid',
         title='Run 33 at weight 0.2',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.2, hybrid score']],
         summary='As Run 33 with the degradation loss at weight 0.2.',
         purpose='Check whether a stronger hybrid loss helps following.',
         findings=['Real following, delta top-1 of 10: 17.3% (Run 33: 16.4%).',
                   'Lower quality: LPIPS 0.0415, FID 44.6. Hand-crop gap 0.068; leak over signal 0.70.'],
         verdict='Failed: higher weight costs quality for almost no following.'),
    dict(key=f'{N}_nce01_gan002_critic', size=64, emb='critic 0.1 + disc', base=f'{N}_nce01_gan002',
         title='Degradation loss from a learned degradation critic only',
         vars=[['Encoder', 'DEResNet (conditioning only)'], ['Reference size', '64 px, never flat'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.1, score = cos(phi(x down, output), phi(h down, reference))']],
         summary='The only degradation loss is an InfoNCE on a frozen pair critic phi (1.9 M parameters) trained with supervised '
                 'contrastive learning on real same-capture pairs, synthetic same-blur pairs and re-blurred negatives. phi sees '
                 'the clean image and the LR together. References whose clean HR window is flat are never drawn.',
         purpose='Stage 2 of the plan: the critic identifies the own real degradation 82% of the time among 11 candidates '
                 '(DEResNet delta 37%).',
         findings=['The critic loss stayed at chance during training (InfoNCE about ln 4 = 1.39; matched 0.185 vs unmatched 0.167).',
                   'Real following near chance: delta top-1 of 10 11.9%, plain 12.4%, critic-scored 11.5%.',
                   'Quality similar to Run 20: LPIPS 0.0403, FID 40.2; diversity 0.020; flat-region fine texture 2.74.'],
         verdict='Failed: the generator did not learn to satisfy the critic; needs diagnosis before any further critic runs.'),
    dict(key=f'{N}_nce02_gan002_critic', size=64, emb='critic 0.2 + disc', base=f'{N}_nce01_gan002_critic',
         title='Run 35 at weight 0.2',
         vars=[['Encoder', 'DEResNet (conditioning only)'], ['Reference size', '64 px, never flat'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'soft-target InfoNCE, weight 0.2, critic score']],
         summary='As Run 35 with the degradation loss at weight 0.2.',
         purpose='Check whether a stronger critic loss starts to bite.',
         findings=['Critic loss again flat at chance (final InfoNCE 1.51).',
                   'Real following at chance: delta top-1 11.4%, critic-scored 10.8%. Hand-crop gap 0.004 (outputs almost ignore the reference).',
                   'LPIPS 0.0398, FID 41.9.'],
         verdict='Failed, same as Run 35.'),
    dict(key=f'{N}_nce01_gan002_branch', size=64, emb='two-branch 0.1 + disc', base=f'{N}_nce01_gan002_ownsynth',
         title='Two-branch degradation loss: a real branch and a synthetic branch, never-flat crops',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'],
               ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'hard multi-positive InfoNCE (SupCon), weight 0.1, tau 0.1, plain normalised DEResNet embeddings, '
                                    'mean of a real and a synthetic branch'],
               ['Synthetic degradations', 'fitted to DRealSR train captures: gain + luma tone, DoG blur/sharpening, signal-dependent noise']],
         summary='Real branch: o_A = G(x_A | own real reference); positives the real LR y_A and a second non-flat 64 px real crop of '
                 'the same patch (disjoint from A and the reference); negatives two synthetic degradations of x_A and a real crop from '
                 'another camera. Synthetic branch: o_B = G(x_A | D1(h)), a synthetic reference on another HR of the batch; positive '
                 'D1(x_A), negatives D2(x_A), D3(x_A). The synthetic degradations reuse per-capture parameters measured on the DRealSR '
                 'training set (no JPEG: none found). A crops, references and the second real crop all pass the non-flat check.',
         purpose='Keep content-matched real targets (no content leak) while giving the generator a second, exactly known degradation '
                 'to follow through a synthetic reference.',
         findings=['Quality close to the no-degradation-loss runs: LPIPS 0.0344, FID 39.0, DISTS 0.111 (Run 9: 0.0336, 37.9; Run 32: '
                   '0.0331, 38.2); diversity 0.0175, the highest of the top-ranked runs.',
                   'Hand-crop following doubles Run 32\'s: matched minus unmatched similarity 0.095 (Run 32: 0.041, Run 9: 0.042, '
                   'Run 20: 0.11), own reference in the closest 2 67%; outputs differ by 6.2 levels across references (Run 9: 5.4).',
                   'Real-data following with the DEResNet judge barely above Run 32: plain top-1 of 10 17.0% (Run 32: 16.2%, Run 9: '
                   '13.4%), delta top-1 14.7% (Run 32: 15.2%).',
                   'Judge-free check against the true LR (own-image vs other-camera reference, same HR and noise): LPIPS gap 0.0186 '
                   '(Run 32: 0.0163, Run 9: 0.0151, Run 20: 0.0137, Run 14: 0.0227) with own-reference LPIPS 0.0317 (Run 14: 0.0355).',
                   'In training the real branch picked a real positive 82% of the time; the synthetic branch stayed near chance (37%, '
                   'chance 33%). Its ceiling with the frozen DEResNet is only about 41-48%, because realistic degradations differ too '
                   'little for the condition encoder to read them across content.'],
         verdict='Best balance so far: quality near the leak-free baselines with the largest leak-free following gap, but the extra '
                 'following is small and comes from the real branch; the synthetic branch adds little with realistic degradations.'),
    dict(key=f'{N}_nce01_gan002_colpair', size=64, emb='column-pair 0.1 + disc', base=f'{N}_nce01_gan002_branch',
         title='Column-pair degradation loss: own output against a cross-reference output of the same HR, per-column softmax',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'],
               ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'InfoNCE, weight 0.1, tau 0.1, plain normalised DEResNet embeddings, one 2-way softmax per content '
                                    'column: same content 1.0, different content 0.25']],
         summary='Real branch only, no synthetic data. Anchor o_A = G(x_A | own reference). Same-content column: the real LR y_A '
                 '(positive) against o_cross = G_EMA(x_A | reference from another camera), same noise, no gradient (EMA copy of the '
                 'generator, decay 0.999). Different-content column, weight 0.25: a second non-flat real crop of A\'s patch (positive) '
                 'against a real crop from another camera. Each column has its own softmax: with one shared softmax the far '
                 'different-content positive would have to beat the near same-content negative, which content makes impossible about '
                 '70% of the time.',
         purpose='Reward reference dependence directly with a same-content negative from the generator itself, without the synthetic '
                 'degradations whose realistic draws act as false negatives.',
         findings=['The loss trained as intended: same-content top-1 rose from 0.54 to 0.74 and the distance between o_A and o_cross from '
                   '0.21 to 0.27, while the distance to the real LR stayed flat (0.165 to 0.150).',
                   'Judge-free transfer test on the whole test set (1,488 non-flat crops, 4 own-image and 8 other-camera references): '
                   'LPIPS gap 0.0180, own-reference LPIPS 0.0335 (Run 37: 0.0179, 0.0337; Run 39: 0.0175, 0.0332; Run 9: 0.0157, 0.0338).',
                   'Quality as Run 37: FID 38.9, LPIPS 0.0341, DISTS 0.111; diversity 0.0178. Hand-crop gap 0.080, own reference in the '
                   'closest 2 58%.'],
         verdict='Same transfer and quality as Run 37 and no better than Run 39 without any degradation loss: the separation it learns in '
                 'DEResNet space does not bring outputs closer to the true LR. The frozen DEResNet limits every loss built on it.'),
    dict(key=f'{N}_gan002_nonflat', size=64, emb='native LPIPS + disc, never-flat crops', base=f'{N}_gan002',
         title='Run 9 with never-flat training crops and references (no degradation loss)',
         vars=[['Encoder', 'DEResNet'], ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'],
               ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'], ['Degradation loss', 'none']],
         summary='As Run 9, but the training crop A and its reference must both pass the non-flat check (mean band reliability of the '
                 'clean centre 64 px at least 0.2), drawn jointly; the same filtering as Runs 37 and 38.',
         purpose='Separate the effect of the crop filter from the degradation losses of Runs 37 and 38.',
         findings=['The filter alone gives almost all of Runs 37 and 38\'s transfer gain: judge-free LPIPS gap 0.0175 (Run 9: 0.0157; '
                   'Run 37: 0.0179; Run 38: 0.0180), DISTS gap 0.0147 (Run 9: 0.0133).',
                   'Quality better than Runs 37 and 38 and close to Run 9: FID 38.3, LPIPS 0.0335, DISTS 0.110 (Run 9: 37.9, 0.0336, 0.109); '
                   'own-reference LPIPS 0.0332; diversity 0.0179.',
                   'Hand-crop gap 0.054 (Run 9: 0.042, Run 37: 0.095).'],
         verdict='New base: the same transfer as the degradation-loss runs at better quality and with a simpler setup.'),
    dict(key=f'{N}_gan002_nonflat_enc3e6', size=64, emb='never-flat crops + encoder fine-tuned', base=f'{N}_gan002_nonflat',
         title='Run 39 with the DEResNet condition encoder fine-tuned (learning rate 3e-6 from 10k)',
         vars=[['Encoder', 'DEResNet, trainable from the body unfreeze (10k), lr 3e-6 with the body\'s warmup and cosine decay'],
               ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02 (condition detached)'], ['Degradation loss', 'none']],
         summary='Identical to Run 39 (same seeds, data and schedule; training losses match to every logged digit up to 10k), except that '
                 'the condition encoder joins stage 2 and is trained by the reconstruction, perceptual and GAN losses at a learning '
                 'rate 3x below the body\'s. DEResNet has no normalisation layers. The fine-tuned encoder is saved with each checkpoint '
                 'and used by every evaluation.',
         purpose='The degradation losses of Runs 37 and 38 stalled because the frozen DEResNet limits how much degradation '
                 'information reaches the generator; let the main losses adapt the encoder instead.',
         findings=['Best quality of all runs: FID 37.5, LPIPS 0.0304, DISTS 0.106 (Run 39: 38.3, 0.0335, 0.110; Run 9: 37.9, 0.0336, '
                   '0.109); diversity 0.0181.',
                   'Judge-free transfer test on the whole test set (1,488 non-flat crops, 4 own-image and 8 other-camera references): '
                   'LPIPS gap 0.0262 (seeds 0.0269, 0.0256), up from 0.0175 for Run 39 and 0.0180 for Run 38; DISTS gap 0.0232 (Run 39: '
                   '0.0147); low-pass PSNR gap 0.79 dB and full PSNR gap 1.00 dB (Run 39: 0.50, 0.65). Own-reference LPIPS 0.0299 '
                   '(Run 39: 0.0332).',
                   'Hand-crop gap with the original DEResNet as judge 0.061, own reference in the closest 2 54% (Run 39: 0.054, 50%): '
                   'the gain is in the true LR, not in the frozen judge\'s space.',
                   'Scene-leakage check (1,488 crops): LPIPS with the own reference 0.0299, a reference from another image of the same '
                   'camera 0.0349, another camera 0.0562, the own reference rotated 0.0302. The own vs same-camera gap (0.005) is the '
                   'same as Run 39\'s (0.0332 / 0.0379), so the fine-tuned encoder passes no extra scene information.',
                   'Full test sets (paper protocol, see the benchmark tables): DRealSR LPIPS 0.0296, DISTS 0.107, FID 4.58 (BSRGAN-light: '
                   '0.101, 0.159, 10.66); RealSR (cross-dataset) LPIPS 0.0452, FID 7.37 (BSRGAN-light: 0.109, 12.74).',
                   'Out of domain (200 DIV2K / Flickr2K HR images, references from DRealSR): FID 53.1 (Run 39: 53.5, BSRGAN-light: 63.6, '
                   'bicubic: 76.1, Real-ESRGAN: 92.1).'],
         verdict='Largest gain of the series in both quality and reference following: the frozen condition encoder was the bottleneck. '
                 'New best; the scene-leakage check shows no extra leakage.'),
    dict(key=f'{N}_nce01_gan002_colpair_samecol', size=64, emb='', base=f'{N}_nce01_gan002_colpair',
         title='Run 38 without the different-content column (same-content column only)',
         vars=[['Encoder', 'DEResNet (frozen)'], ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'],
               ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'InfoNCE, weight 0.1, tau 0.1, plain normalised DEResNet embeddings, same-content column only: '
                                    'real LR y_A (positive) against o_cross (negative)']],
         summary='Identical to Run 38 except that the different-content column (weight 0.25 in Run 38) is removed. The loss keeps one '
                 '2-way softmax: anchor o_A = G(x_A | own reference), positive the real LR y_A, negative o_cross = G_EMA(x_A | reference '
                 'from another camera), same noise, no gradient through o_cross.',
         purpose='Check whether the different-content column contributes anything to Run 38.',
         findings=['Same-content top-1 in training rose from about 0.40 to 0.80 (Run 38: 0.54 to 0.74).',
                   'Judge-free transfer test (1,488 non-flat crops): LPIPS gap 0.0178, own-reference LPIPS 0.0333, own reference better '
                   'in 74% (Run 38: 0.0180, 0.0335, 74%).',
                   'Quality as Run 38: FID 38.5, LPIPS 0.0337, DISTS 0.110; diversity 0.0182.',
                   'Full DRealSR test set (paper protocol): LPIPS 0.0323, DISTS 0.110, FID 4.75 (Run 38: 0.0326, 0.111, 5.15); RealSR '
                   '(cross-dataset): LPIPS 0.0484, FID 7.30 (Run 38: 0.0499, 7.37).'],
         verdict='No change from Run 38: the different-content column contributed nothing.'),
    dict(key=f'{N}_nce01_gan002_colpair_samecol_enc3e6', size=64, emb='',
         base=f'{N}_nce01_gan002_colpair_samecol',
         title='Run 41 with the condition encoder fine-tuned as in Run 40 (judge: frozen copy of the original DEResNet)',
         vars=[['Encoder', 'DEResNet, trainable from the body unfreeze (10k), lr 3e-6 (as Run 40)'],
               ['Reference size', '64 px, never flat'], ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0'],
               ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'as Run 41; embeddings from a frozen copy of the original DEResNet (the judge), separate from '
                                    'the trained encoder']],
         summary='Run 41\'s same-content column loss combined with Run 40\'s encoder fine-tuning. The judge that embeds o_A, y_A and '
                 'o_cross is a frozen copy of the original DEResNet, so the trained encoder cannot move the loss\'s target; it receives '
                 'the degradation loss only through the condition path.',
         purpose='Test whether the degradation loss adds to the gain of a fine-tuned encoder.',
         findings=['Same-content top-1 in training rose from about 0.45 to 0.90.',
                   'Judge-free transfer test: LPIPS gap 0.0268, own-reference LPIPS 0.0300, own reference better in 83% (Run 40: 0.0263, '
                   '0.0299, 82%).',
                   'Quality as Run 40: FID 37.2, LPIPS 0.0302, DISTS 0.106 (Run 40: 37.5, 0.0304, 0.106); diversity 0.0172.',
                   'Full DRealSR test set (paper protocol): LPIPS 0.0297, DISTS 0.107, FID 4.52 (Run 40: 0.0296, 0.107, 4.58); RealSR: '
                   'LPIPS 0.0433, DISTS 0.119, FID 7.20 (Run 40: 0.0452, 0.120, 7.37).'],
         verdict='Ties Run 40 on DRealSR and is slightly better on RealSR: the degradation loss adds little once the encoder is '
                 'fine-tuned. Run 40 stays the base.'),
    dict(key=f'{N}_nce01_gan002_colpair_samecol_enc3e6_lplpips', size=64, emb='',
         base=f'{N}_nce01_gan002_colpair_samecol_enc3e6',
         title='Run 42 with the DEResNet distance replaced by low-pass L1 + LPIPS',
         vars=[['Encoder', 'DEResNet, trainable from 10k, lr 3e-6'], ['Reference size', '64 px, never flat'],
               ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'weight 0.1, scores -D/tau with tau 0.5; D = (low-pass L1 / 0.0157 + native LPIPS / 0.0218) / 2, '
                                    'Gaussian low-pass sigma 1; real LR y_A positive, o_cross negative (detached)']],
         summary='Same as Run 42, but the distance in the same-content softmax is image-space: the mean of a low-pass (Gaussian, sigma 1) '
                 'L1 and native LPIPS, each normalised by its typical value. No judge network.',
         purpose='Replace the frozen DEResNet judge, which limited Runs 37, 38 and 42, with a distance measured directly on the images.',
         findings=['Calibration on Run 40 before training: the real LR is closer to o_A than o_cross is in only 36% of crops (generated '
                   'outputs share noise and alignment; the real LR has its own noise and misalignment), so the loss pushes o_A away '
                   'from o_cross on most crops.',
                   'Same-content top-1 in training rose from about 0.10 to 0.60-0.65.',
                   'Judge-free transfer test: LPIPS gap 0.0328, the largest of all runs, but own-reference LPIPS worsened to 0.0351 '
                   '(Run 42: 0.0268, 0.0300); own reference better in 81%.',
                   'Quality worse: FID 39.7, LPIPS 0.0365, DISTS 0.113; diversity 0.0192. Full DRealSR test set: LPIPS 0.0352, FID '
                   '5.26; RealSR: LPIPS 0.0527, FID 8.78 (Run 42: 0.0297, 4.52; 0.0433, 7.20).'],
         verdict='Overshoot: the larger gap comes from moving away from o_cross rather than closer to the real LR, and every quality '
                 'metric gets worse. Not adopted.'),
    dict(key=f'{N}_nce01_gan002_colpair_samecol_enc3e6_negk4', size=64, emb='',
         base=f'{N}_nce01_gan002_colpair_samecol_enc3e6',
         title='Run 42 with 4 cross-reference negatives instead of 1',
         vars=[['Encoder', 'DEResNet, trainable from 10k, lr 3e-6'], ['Reference size', '64 px, never flat'],
               ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'as Run 42 (frozen DEResNet judge), but 4 negatives o_cross from 4 references of other cameras: '
                                    'a 5-way softmax instead of 2-way']],
         summary='Same as Run 42, but each crop is contrasted against four generated outputs conditioned on references from other '
                 'cameras (one extra EMA generator pass per negative).',
         purpose='Test whether more negatives give the degradation loss a stronger signal.',
         findings=['Same-content top-1 (5-way, chance 20%) rose from about 0.35 to 0.50-0.55.',
                   'Judge-free transfer test: LPIPS gap 0.0281, own-reference LPIPS 0.0299, own reference better in 83% (Run 42: '
                   '0.0268, 0.0300, 83%; Run 40: 0.0262, 0.0299, 82%).',
                   'Full DRealSR test set (paper protocol): LPIPS 0.0296, DISTS 0.108, FID 4.34 (Run 42: 0.0297, 0.107, 4.52); RealSR: '
                   'LPIPS 0.0442, DISTS 0.121, FID 7.48 (Run 42: 0.0433, 0.119, 7.20).'],
         verdict='Same as Run 42 within seed noise: more negatives do not help while the judge is the frozen DEResNet. Run 40 stays '
                 'the base.'),
    dict(key=f'{N}_nce01_gan002_colpair_samecol_enc3e6_lplpips_negk4', size=64, emb='',
         base=f'{N}_nce01_gan002_colpair_samecol_enc3e6_lplpips',
         title='Run 43 with 4 cross-reference negatives instead of 1',
         vars=[['Encoder', 'DEResNet, trainable from 10k, lr 3e-6'], ['Reference size', '64 px, never flat'],
               ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0'], ['Discriminator', 'native, weight 0.02'],
               ['Degradation loss', 'as Run 43 (low-pass L1 + LPIPS distance, tau 0.5), with 4 negatives: a 5-way softmax']],
         summary='Same as Run 43, but with four cross-camera negatives per crop.',
         purpose='Test whether more negatives change Run 43\'s overshoot.',
         findings=['Same-content top-1 (5-way, chance 20%) rose from about 0.12 to 0.40-0.50.',
                   'Judge-free transfer test: LPIPS gap 0.0337, own-reference LPIPS 0.0378, own reference better in 81% (Run 43: '
                   '0.0328, 0.0351, 81%).',
                   'Full DRealSR test set: LPIPS 0.0380, DISTS 0.118, FID 5.70; RealSR: LPIPS 0.0563, FID 8.80 (Run 43: 0.0352, 0.114, '
                   '5.26; 0.0527, 8.78).'],
         verdict='Worse than Run 43: more negatives push o_A further from o_cross, not closer to the real LR. Not adopted.'),
    dict(key=f'{N}_gan002_nonflat_enc3e6_vgglpips', size=64, emb='',
         base=f'{N}_gan002_nonflat_enc3e6',
         title='Run 40 with the training LPIPS backbone VGG instead of AlexNet',
         vars=[['Encoder', 'DEResNet, trainable from 10k, lr 3e-6'], ['Reference size', '64 px, never flat'],
               ['Training input', 'A crop never flat'], ['Perceptual loss', 'native LPIPS 2.0, VGG16 backbone (Run 40: AlexNet)'],
               ['Discriminator', 'native, weight 0.02'], ['Degradation loss', 'none']],
         summary='Same as Run 40 (low-pass reconstruction 1.0, PSD 0.1, native LPIPS 2.0, discriminator 0.02, fine-tuned encoder); only '
                 'the LPIPS network in the training loss changes from AlexNet to VGG16. VGG LPIPS values are about 3x larger, so at the '
                 'same weight the perceptual term is effectively stronger.',
         purpose='Test whether the VGG LPIPS loss gives more realistic LRs than AlexNet LPIPS.',
         findings=['Full DRealSR test set: LPIPS-VGG 0.0894 (Run 40: 0.0985), LPIPS-Alex 0.0309 (0.0296), DISTS 0.1035 (0.1068), FID '
                   '7.35 (4.58), PSNR 33.06 (32.48).',
                   'RealSR: LPIPS-VGG 0.0956 (Run 40: 0.1038), LPIPS-Alex 0.0462 (0.0452), DISTS 0.1165 (0.1198), FID 7.67 (7.37).',
                   'Judge-free transfer test: LPIPS gap 0.0261, own-reference LPIPS 0.0313, own reference better in 81% (Run 40: '
                   '0.0262, 0.0299, 82%).'],
         verdict='Each LPIPS favours the backbone trained on; DISTS improves slightly but DRealSR FID worsens clearly (7.35 vs 4.58) '
                 'and PSNR / SSIM rise, a sign of smoother outputs. Run 40 stays the base.'),
]


def load(ev):
    models, rt = {}, None
    for name in REALISM:
        if not (ev / name / 'realism_stats.json').exists():   # a seed still being evaluated
            continue
        j = json.loads((ev / name / 'realism_stats.json').read_text())
        for run, m in j['models'].items():
            models.setdefault(run, m)
        rt = rt or j
    floor = {k: st.mean(v[k] for v in rt['round_trip_ratio'].values()) for k in ('noise', 'detail', 'hf_power', 'saturation')}
    floor['fid'] = rt['round_trip_native_fid']
    emb = json.loads((ev / HAND[64] / 'embedding_similarity.json').read_text())['DEResNet']
    return models, floor, emb


def seeds(models, key, keep_missing=False):
    """Seed 0 and 1 results; a seed not evaluated yet is None (kept only with keep_missing)."""
    out = [models.get(f'{P}{key}_s{s}') for s in (0, 1)]
    return out if keep_missing else [m for m in out if m]


def stat(m, kind, k):
    if kind == 'overall':
        return m['overall'][k]
    if kind == 'ratio':
        return st.mean(v[k] for v in m['ratio'].values())
    return m['camera_spread']['x4'][k]['slope']


def metric_table(title, note, spec, models, run, base, labels, extra=None):
    """spec: (label, kind, key, digits, better) with better in 'min', 'max', 'one' (closest to 1) or None."""
    cur, ref = seeds(models, run['key'], keep_missing=True), (seeds(models, base['key']) if base else None)
    headers = ['Metric', 'Seed 0', 'Seed 1', 'Mean']
    if ref:
        headers += [f'{labels[base["key"]]} (mean)', 'Change']
    if extra:
        headers.append(extra[0])
    rows = []
    for label, kind, key, d, better in spec:
        vals = [stat(m, kind, key) if m else None for m in cur]
        mean = st.mean(v for v in vals if v is not None)
        row = [label] + [f'{v:.{d}f}' if v is not None else 'pending' for v in vals] + [f'<strong>{mean:.{d}f}</strong>']
        if ref:
            rm = st.mean(stat(m, kind, key) for m in ref)
            delta = mean - rm
            good = None if better is None else {'min': delta < 0, 'max': delta > 0, 'one': abs(mean - 1) < abs(rm - 1)}[better]
            cls = '' if good is None or abs(delta) < 10 ** -d else (' class="up"' if good else ' class="down"')
            row += [f'{rm:.{d}f}', f'<span{cls}>{delta:+.{d}f}</span>']
        if extra:
            row.append(extra[1].get(key, '—'))
        rows.append(row)
    return dict(title=title, headers=headers, rows=rows, note=note)


def quality(models, run, base, labels):
    spec = [('LPIPS ↓', 'overall', 'native_lpips', 4, 'min'), ('DISTS ↓', 'overall', 'native_dists', 4, 'min'),
            ('FID ↓', 'overall', 'native_fid', 2, 'min'), ('PSNR (dB)', 'overall', 'native_psnr', 2, None)]
    return metric_table('Quantitative metrics', 'Native 64 px output against the real LR of the same crop. Lower LPIPS, DISTS and '
                        'FID is better; FID varies by up to ~4 points between seeds. PSNR rewards smooth outputs and is not used to '
                        'select runs. Change: green = better than the comparison run, red = worse.', spec, models, run, base, labels)


def realism(models, run, base, labels, floor):
    spec = [('Noise ratio', 'ratio', 'noise', 3, 'one'), ('Detail ratio', 'ratio', 'detail', 3, 'one'),
            ('HF power ratio', 'ratio', 'hf_power', 3, 'one'), ('Saturation ratio', 'ratio', 'saturation', 3, 'one'),
            ('Noise camera slope', 'slope', 'noise', 3, 'one'), ('Detail camera slope', 'slope', 'detail', 3, 'one'),
            ('HF camera slope', 'slope', 'hf_power', 3, 'one'), ('Noise use (z_std ÷ real noise) ↑', 'overall', 'z_std_over_real_noise', 3, 'max'),
            ('Diversity (LPIPS between noise draws) ↑', 'overall', 'diversity_lpips', 4, 'max')]
    rt = {k: f'{floor[k]:.2f}' for k in ('noise', 'detail', 'hf_power', 'saturation')}
    return metric_table('Realism statistics', 'Ratios are generated ÷ real, averaged over the six cameras (1 = real). The last column '
                        'is the score of the real LR itself sent through the same measurement, so it is the best reachable. Camera '
                        'slopes: how much of the real difference between cameras is reproduced (1 = all). Noise use: how much the '
                        'output changes with the noise input, relative to the real noise level. Change is green when closer to 1 '
                        '(ratios and slopes) or higher (noise use, diversity).',
                        spec, models, run, base, labels, extra=('Real LR round trip', rt))


def matching(emb, runs, labels):
    def off(m):
        return st.mean(m[i][j] for i in range(4) for j in range(4) if i != j)
    rows = [['Hand-cropped references (target)', f'{off(emb["ref_ref"]):.3f}', '—', '—', '—', '—', '—']]
    for r in runs:
        d = emb['models'][r['emb']]
        own = st.mean(d['gen_ref'][i][i] for i in range(4))
        oth = off(d['gen_ref'])
        rows.append([labels[r['key']], f'{off(d["gen_gen"]):.3f}', f'{own:.3f}', f'{oth:.3f}', f'{own - oth:+.3f}',
                     f'{d["top1_matched_ref"] * 100:.0f}%', f'{d["top2_matched_ref"] * 100:.0f}%'])
    rows[1][0] = f'<strong>{rows[1][0]}</strong>'
    return dict(title='Degradation matching (hand-cropped references, DEResNet cosine similarity)',
                headers=['', 'Output vs output', 'Output vs own reference', 'Output vs other references', 'Gap ↑', 'Own ranked closest ↑', 'Own in closest 2 ↑'],
                rows=rows, note='3 HR crops × 4 references × 2 seeds, native 64 px, DEResNet embeddings. Output vs output should be '
                'near the reference-vs-reference value (the target row). Own ranked closest: chance is 25%; own in closest 2: chance is 50%; lowdeg2 and highdeg2 '
                'are near twins (0.98), so 100% is not reachable.')


def load_follow(ev):
    """Real-data reference following (scratchpad zvar_match*.py): {'plain': {run: {...}}, 'delta': {...}} from all result files."""
    out = {'plain': {}, 'delta': {}}
    for f in sorted(ev.glob('zvar_match*.json')):
        out['delta' if 'delta' in f.name else 'plain'].update(json.loads(f.read_text()))
    return out


def follow_mean(fol, kind, key, q):
    v = [fol[kind].get(f'{P}{key}_s{s}') for s in (0, 1)]
    v = [x['real'][q] for x in v if x]
    return st.mean(v) * 100 if v else None


def following(fol, runs, labels):
    pct = lambda v: f'{v:.1f}%' if v is not None else '—'
    rows = [['Chance', '10%', '20%', '30%', '10%', '20%', '30%']]
    for r in runs:
        rows.append([labels[r['key']]] + [pct(follow_mean(fol, kind, r['key'], f'top{k}')) for kind in ('plain', 'delta') for k in (1, 2, 3)])
    rows[1][0] = f'<strong>{rows[1][0]}</strong>'
    return dict(title='Reference following on real data (10 cross references, 5 noise draws)',
                headers=['', 'Plain top-1 ↑', 'Plain top-2 ↑', 'Plain top-3 ↑', 'Delta top-1 ↑', 'Delta top-2 ↑', 'Delta top-3 ↑'],
                rows=rows, note='186 DRealSR x4 test crops; each gets 10 references from 10 other test images and one output per reference '
                '(same HR and noise). Top-k: share of outputs whose own reference is among the k most similar of the 10, mean of both seeds '
                'and 5 noise draws (std over draws 0.1-0.5 points). Plain: DEResNet cosine between output and reference crop; copying '
                'the reference\'s texture raises it. Delta: cosine between the output\'s change from its clean input, n(J(o)) - n(J(x)), '
                'and the reference\'s change from its own clean HR, n(J(r)) - n(J(h)); content copied from the reference cancels.')


def save(src, dst, width):
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert('RGB')
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, quality=85, optimize=True)
    return str(dst.relative_to(PAGE))


def visuals(ev, run, rid):
    key = run['key']
    out = {'sweep': [], 'hand': []}
    sw = ev / f'{P}{key}_s0_reference_sweep_native'
    if (sw / 'manifest.json').exists():
        man = json.loads((sw / 'manifest.json').read_text())
        refs = ', '.join(r['capture_id'] for r in man['references'])
        out['sweep_note'] = (f'Seed 0. Six DRealSR ×4 test photos (the most textured of 16 random crops each). Each figure keeps the HR '
                             f'crop and the noise fixed and changes only the reference: its own real LR, then cross-capture references '
                             f'({refs}). Rows: reference, generated native 64 px LR (area-downscaled output, nearest-neighbour zoom; the first '
                             f'column is the real native LR), its centre, and the difference to the matched output ×4. The same photos '
                             f'and references are used for every run, so tabs can be compared directly.')
        for i, s in enumerate(man['sources']):
            f = sw / f'HR_{i:02d}_x4' / 'comparison.png'
            if f.exists():
                out['sweep'].append(dict(src=save(f, OUT / 'img' / rid / f'sweep_{i}.jpg', 900), caption=s['image_id'].replace('_x4', '')))
    else:
        out['sweep_note'] = 'The textured reference sweep has not been run for this checkpoint yet.'
    out['hand_note'] = ('Rows: the three hand-cropped HR inputs (fixed noise per row). Columns: the four hand-cropped 64 px references '
                        '(lowdeg, lowdeg2, highdeg, highdeg2). Cells: the generated native 64 px LR, nearest-neighbour zoom.')
    if run['size'] == 128:
        out['hand_note'] = ('Not run: this model was trained with 128 px references, and the hand-cropped references are 64 px. '
                            'See the 64 px runs (Run 5 and Runs 7–32).')
        return out
    for s in (0, 1):
        f = ev / HAND[64] / f'grid_{P}{key}_s{s}.png'
        if f.exists():
            out['hand'].append(dict(src=save(f, OUT / 'img' / rid / f'hand_s{s}.jpg', 1200), caption=f'Seed {s}'))
    if not out['hand']:
        out['hand_note'] = 'The hand-crop sweep is not available for this run.'
    return out


def load_transfer(ev):
    """Judge-free reference transfer (scratchpad own_vs_cross2.py / own_vs_cross3.py, 2026-11-15/16): {run: metrics} merged from all
    result files (own_vs_cross3 adds full PSNR and wins over own_vs_cross2 for the same run), plus the reference rows."""
    out = {}
    for name in sorted(ev.glob('own_vs_cross2*.json')) + sorted(ev.glob('own_vs_cross3*.json')):
        if 'refrows' in name.name:
            continue
        for k, v in json.loads(name.read_text()).items():
            if isinstance(v, dict) and 'lpips' in v:
                out[k] = v
    ref = ev / 'own_vs_cross3_refrows.json'
    return out, (json.loads(ref.read_text()) if ref.exists() else {})


def transfer(tr, runs, labels):
    data, ref = tr
    def row(name, seeds):
        if not seeds:
            return None
        m = lambda q, k: st.mean(x[q][k] for x in seeds) if all(q in x for x in seeds) else None
        f = lambda v, d: f'{v:.{d}f}' if v is not None else '—'
        return [name, f(m('lpips', 'own'), 4), f(m('lpips', 'cross'), 4), f(m('lpips', 'gap'), 4), f(m('dists', 'gap'), 4),
                f(m('lowpass_psnr', 'gap'), 2), f(m('psnr', 'gap'), 2)]
    rows = []
    for r in runs:
        x = row(labels[r['key']], [data[f'{P}{r["key"]}_s{s}'] for s in (0, 1) if f'{P}{r["key"]}_s{s}' in data])
        if x:
            rows.append(x)
    if rows:
        rows[0][0] = f'<strong>{rows[0][0]}</strong>'
    for k, nm in (('kernel follower (bank kernel from the reference)', 'Reference: Gaussian kernel copied from the reference'),
                  ('floor (clean, no degradation)', 'Reference: clean downscale (no following)')):
        if k in ref:
            rows.append(row(nm, [ref[k]]))
    return dict(title='Reference transfer against the true LR (judge-free)',
                headers=['', 'LPIPS own ↓', 'LPIPS other camera', 'LPIPS gap ↑', 'DISTS gap ↑', 'Low-pass PSNR gap ↑', 'Full PSNR gap ↑'],
                rows=rows, note='All 93 DRealSR x4 test images, 1,488 non-flat 64 px crops; each generated with 4 non-overlapping, non-flat '
                'references from its own image and 8 from images of other cameras (same HR and noise), every output scored against '
                'the true LR. Gap = other-camera minus own (PSNR: own minus other-camera): how much the right camera\'s reference '
                'brings the output closer to the truth. Mean of both seeds; — = not computed.')


PAPER_BASE = [('bicubic', 'Bicubic ×1/4'), ('realesrgan', 'Real-ESRGAN degradation pipeline'), ('bsrgan', 'BSRGAN-light degradation pipeline')]


def load_paper(ev):
    """Paper-protocol evaluation (scratchpad paper_eval.py): {dataset: {row: metrics}} from all paper_eval_<dataset>_*.json
    (synthetic-pipeline rows other than the three baselines are not shown)."""
    out = {}
    for D in ('drealsr', 'realsr'):
        out[D] = {}
        for f in sorted(ev.glob(f'paper_eval_{D}_*.json')):
            if f.stem.endswith('_v7'):
                continue
            for k, v in json.loads(f.read_text()).items():
                if isinstance(v, dict) and 'lpips' in v:
                    for q, x in v.items():          # merge: later files add metrics (e.g. lpips_vgg, 2026-12-01)
                        out[D].setdefault(k, {}).setdefault(q, x)
    return out


def lpips_backbones(pe, run, labels):
    """AlexNet vs VGG LPIPS on both benchmarks, for the runs (up to this one) evaluated with both (2026-12-01)."""
    upto = RUNS[:RUNS.index(run) + 1]
    rows = []
    for r in upto:
        cells = []
        for D in ('drealsr', 'realsr'):
            d = pe.get(D, {})
            ss = [d[f'{P}{r["key"]}_s{s}'] for s in (0, 1) if 'lpips_vgg' in d.get(f'{P}{r["key"]}_s{s}', {})]
            if not ss:
                break
            cells += [f'{st.mean(x["lpips"] for x in ss):.4f}', f'{st.mean(x["lpips_vgg"] for x in ss):.4f}']
        if len(cells) == 4:
            nm = labels[r['key']]
            rows.append([f'<strong>{nm}</strong>' if r is run else nm] + cells)
    if not rows or not any('<strong>' in x[0] for x in rows):
        return []
    return [dict(title='LPIPS backbone: AlexNet vs VGG', headers=['', 'DRealSR LPIPS-Alex ↓', 'DRealSR LPIPS-VGG ↓',
                                                                  'RealSR LPIPS-Alex ↓', 'RealSR LPIPS-VGG ↓'],
                 rows=rows, note='Paper protocol as the benchmark tables; LPIPS v0.1 with AlexNet and with VGG16 features. Mean of both seeds.')]


def paper(pe, run, labels):
    """Benchmark tables: the three baselines and every run up to this one with paper-protocol results."""
    upto = RUNS[:RUNS.index(run) + 1]
    tables = []
    for D, title, note in (('drealsr', 'Benchmark: DRealSR ×4 test set',
                            'All 93 DRealSR ×4 test images, every 64 px crop (stride 48, edges included). Runs: one random non-flat 128 px '
                            'reference from the same image per crop, last checkpoint, bf16, mean of both seeds. Baselines see only the HR. '
                            'Metrics against the real LR of the same crop; FID over all crops.'),
                           ('realsr', 'Benchmark: RealSR V3 ×4 (cross-dataset)',
                            'All of RealSR V3 ×4 (Canon and Nikon, train + val + test), never seen in training; same protocol as DRealSR.')):
        d = pe.get(D, {})
        rows = []
        f = lambda m: [f'{m["psnr"]:.2f}', f'{m["ssim"]:.3f}', f'{m["lpips"]:.4f}', f'{m["dists"]:.4f}', f'{m["fid"]:.2f}', f'{m["clip"]:.3f}']
        for k, nm in PAPER_BASE:
            if k in d:
                rows.append([nm] + f(d[k]))
        for r in upto:
            ss = [d[f'{P}{r["key"]}_s{s}'] for s in (0, 1) if f'{P}{r["key"]}_s{s}' in d]
            if not ss:
                continue
            m = {q: st.mean(x[q] for x in ss) for q in ('psnr', 'ssim', 'lpips', 'dists', 'fid', 'clip')}
            nm = labels[r['key']]
            rows.append([f'<strong>{nm}</strong>' if r is run else nm] + f(m))
        if any(labels[r['key']] in row[0] for row in rows for r in [run]):
            tables.append(dict(title=title, headers=['', 'PSNR', 'SSIM ↑', 'LPIPS ↓', 'DISTS ↓', 'FID ↓', 'CLIP ↑'], rows=rows,
                               note=note + ' PSNR is not used to select runs.'))
    return tables


def ood_table(ev, run, labels):
    f = ev / 'ood_eval.json'
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    rows = []
    for k, nm in PAPER_BASE:
        if k in d:
            rows.append([nm, f'{d[k]["div2k_flickr2k"]["fid"]:.1f}', f'{d[k]["drealsr_hr_control"]["fid"]:.1f}'])
    for r in RUNS:
        ss = [d[f'{P}{r["key"]}_s{s}'] for s in (0, 1) if f'{P}{r["key"]}_s{s}' in d]
        if ss:
            nm = labels[r['key']]
            rows.append([f'<strong>{nm}</strong>' if r is run else nm] + [f'{st.mean(x[q]["fid"] for x in ss):.1f}'
                                                                            for q in ('div2k_flickr2k', 'drealsr_hr_control')])
    return [dict(title='Out of domain: DIV2K / Flickr2K HR', headers=['', 'FID ↓ (DIV2K / Flickr2K)', 'FID ↓ (DRealSR HR control)'],
                 rows=rows, note='200 DIV2K / Flickr2K HR images (no real LR exists); runs use real DRealSR references. FID of the '
                 'generated LRs against real DRealSR LRs; the control applies the same protocol to DRealSR HR. Mean of both seeds.')]


FIGURES = {   # run key -> [(file in WORK_DIR/evaluations/figures, caption)]
    f'{N}_gan002_nonflat_enc3e6': [
        ('ood_visual.png', 'Out of domain: DIV2K / Flickr2K crops. Columns: HR, clean downscale, bicubic, Real-ESRGAN, BSRGAN, then '
                           'Runs 39 and 40 with a Canon and a Sony (DSC) reference.'),
        ('ladder_runs.png', 'Two DRealSR training captures (P1160574, IMG_119): clean downscale, real LR, Runs 38 / 39 / 40 '
                            '(own-capture reference); second row |error| ×4. Titles: mean PSNR / LPIPS over 4 references × 2 noise draws.')],
    f'{N}_nce01_gan002_colpair_samecol_enc3e6_lplpips': [
        ('ladder_runs_r38_43.png', 'Two DRealSR training captures: clean downscale, real LR, Runs 38-43 (own-capture reference); '
                                   'second row |error| ×4. Titles: mean PSNR / LPIPS over 4 references × 2 noise draws.'),
        ('ladder_base.png', 'Capture P1160574: real LR, Runs 40 / 42 / 43, then the HR-only baselines Real-ESRGAN, BSRGAN and '
                            'bicubic (8 random draws each); second row |error| ×4.')],
}


def figures(ev, run, rid):
    items = [(ev / 'figures' / fn, c) for fn, c in FIGURES.get(run['key'], []) if (ev / 'figures' / fn).exists()]
    if not items:
        return []
    rows = [[f'<a href="{src}" target="_blank" rel="noopener"><img src="{src}" alt="{c}" loading="lazy" style="width:100%;max-width:1400px"></a>'
             f'<br>{c}'] for src, c in ((save(f, OUT / 'img' / rid / f'fig_{f.stem}.jpg', 1800), c) for f, c in items)]
    return [dict(title='Comparison figures', headers=[''], rows=rows, note='Click a figure to open it at full size.')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default='/scratch/suleymanyildirim22/lr_generation_work')
    ev = Path(ap.parse_args().work_dir) / 'evaluations'
    models, floor, emb = load(ev)
    fol = load_follow(ev)
    tr = load_transfer(ev)
    pe = load_paper(ev)
    ids = {r['key']: f'run{i + 1}' for i, r in enumerate(RUNS)}
    labels = {k: f'Run {v[3:]}' for k, v in ids.items()}
    byk = {r['key']: r for r in RUNS}
    shutil.rmtree(OUT / 'img', ignore_errors=True)
    runs = []
    for r in RUNS:
        base = byk.get(r['base'])
        tables = [quality(models, r, base, labels), realism(models, r, base, labels, floor)]
        if r['emb']:
            tables.append(matching(emb, [r] + ([base] if base and base['emb'] else []), labels))
        if follow_mean(fol, 'plain', r['key'], 'top1') is not None:
            tables.append(following(fol, [r] + ([base] if base and follow_mean(fol, 'plain', base['key'], 'top1') is not None else []), labels))
        if f'{P}{r["key"]}_s0' in tr[0]:
            comp = [r]                            # this run, its base, Run 40 (current best) and Run 9 (no degradation loss) when tested
            best = next((x for x in RUNS if x['key'] == f'{N}_gan002_nonflat_enc3e6'), None)   # Run 40, the current best, for later runs
            if best is not None and RUNS.index(r) < RUNS.index(best):
                best = None
            for x in (base, best, next((x for x in RUNS if x['key'] == f'{N}_gan002'), None)):
                if x is not None and x not in comp:
                    comp.append(x)
            tables.append(transfer(tr, comp, labels))
        tables += paper(pe, r, labels)
        tables += lpips_backbones(pe, r, labels)
        if r['key'] == f'{N}_gan002_nonflat_enc3e6':
            tables += ood_table(ev, r, labels)
        tables += figures(ev, r, ids[r['key']])
        runs.append(dict(id=ids[r['key']], name=labels[r['key']], title=r['title'], summary=r['summary'], purpose=r['purpose'],
                         checkpoint=f'{P}{r["key"]}_s0, _s1', variables=r['vars'],
                         compared_to=(f'{labels[base["key"]]} · {base["title"]}' if base else 'none (baseline)'),
                         findings=r['findings'], verdict=r['verdict'], tables=tables, visuals=visuals(ev, r, ids[r['key']])))

    def mean(r, k):
        return st.mean(m['overall'][k] for m in seeds(models, r['key']))

    def short(v):
        return {'LPIPS 2.0 on the 256 px grid': 'grid LPIPS', 'LPIPS 2.0 on the native 64 px output': 'native LPIPS',
                'native LPIPS 2.0': 'native LPIPS'}.get(v, v)
    overview = dict(title='All runs at a glance (mean of both seeds)',
                    headers=['Run', 'Encoder', 'Reference', 'Perceptual loss', 'Discriminator', 'Degradation loss', 'LPIPS ↓', 'DISTS ↓',
                             'FID ↓', 'Own ranked closest ↑', 'Own in closest 2 ↑', 'Real top-1, plain ↑', 'Real top-1, delta ↑'],
                    rows=[[f'<a href="#{ids[r["key"]]}">{labels[r["key"]]}</a>', r['vars'][0][1].split(' (')[0], r['vars'][1][1].split(' (')[0],
                           short(r['vars'][2][1]), 'yes' if r['vars'][3][1] != 'none' else '—',
                           '—' if r['vars'][4][1] == 'none' else r['vars'][4][1].split('weight ')[1].split(',')[0],
                           f'{mean(r, "native_lpips"):.4f}', f'{mean(r, "native_dists"):.4f}', f'{mean(r, "native_fid"):.1f}',
                           f'{emb["models"][r["emb"]]["top1_matched_ref"] * 100:.0f}%' if r['emb'] else '—',
                           f'{emb["models"][r["emb"]]["top2_matched_ref"] * 100:.0f}%' if r['emb'] else '—']
                          + [(lambda v: f'{v:.1f}%' if v is not None else '—')(follow_mean(fol, kind, r['key'], 'top1')) for kind in ('plain', 'delta')]
                          for r in RUNS],
                    note='Own ranked closest / in closest 2 are measured on the hand-cropped references, for the 64 px DEResNet runs only (chance 25% / 50%). '
                         'Real top-1: the own reference ranked closest among 10 cross references on 186 real test crops (chance 10%), plain DEResNet '
                         'cosine or delta (content copied from the reference cancels); 64 px reference runs only.')
    glossary = [['LPIPS / DISTS', 'perceptual difference between the generated and the real native LR of the same crop (lower is better)'],
                ['FID', f'distribution distance between generated and real native LRs (lower is better); the real LR round trip scores {floor["fid"]:.2f}'],
                ['PSNR', 'pixel agreement with the real LR; rewards smooth outputs, not used for selection'],
                ['Noise / detail / HF power / saturation ratio', 'the statistic of generated LRs divided by that of real LRs, per camera, then averaged (1 = real)'],
                ['Camera slope', 'regression slope of generated per-camera values on real per-camera values (1 = cameras differ as much as in real data)'],
                ['Noise use', 'standard deviation of the output across noise draws on flat regions, divided by the real noise level'],
                ['Own ranked closest', 'share of outputs whose DEResNet embedding is closest to the reference they were generated with'],
                ['Real top-k (plain / delta)', 'reference following on real test crops with 10 cross references: share of outputs whose own reference is among the k most similar; plain compares embeddings directly, delta compares each image\'s change from its clean version, so copied content cancels'],
                ['Native', 'the 256 px generator output area-downscaled by 4 to the 64 px LR; all numbers on this page are native']]
    data = dict(generated=dt.date.today().isoformat(), shared=SHARED, overview=overview, glossary=glossary, runs=runs)
    (OUT / 'data.json').write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {OUT / "data.json"}: {len(runs)} runs')
    for r in runs:
        print(r['id'], 'sweep', len(r['visuals']['sweep']), 'hand', len(r['visuals']['hand']))


if __name__ == '__main__':
    main()
