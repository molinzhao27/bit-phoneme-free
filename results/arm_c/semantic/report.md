# Arm C Stage 1 as a sentence-embedding decoder (BIT-test, 713 trials)

Descriptive. `stage1_neural` is the neural embedding; the other rows embed a run's decoded text.

## Cosine to the intended sentence (shared 512-d space)

| source | matched | shuffled |
|---|---|---|
| stage1_neural | 0.554 [0.543, 0.565] | 0.028 |
| A_ssl_s42 | 0.943 [0.935, 0.950] | 0.125 |
| A_ssl_aero-1-audio-diffusion_s42 | 0.943 [0.937, 0.950] | 0.125 |
| B_ssl_s42 | 0.876 [0.863, 0.889] | 0.120 |
| B_ssl_s43 | 0.896 [0.886, 0.906] | 0.122 |
| B_ssl_s44 | 0.883 [0.870, 0.895] | 0.122 |
| B_ssl_aero-1-audio-diffusion_s42 | 0.914 [0.904, 0.923] | 0.123 |
| B_ssl_aero-1-audio-diffusion_s42__shuffled | 0.119 [0.101, 0.135] | 0.125 |
| C_ssl_l14_b1024_s42 | 0.895 [0.883, 0.906] | 0.122 |
| C_ssl_aero-1-audio-diffusion_s42 | 0.914 [0.904, 0.922] | 0.124 |

## Decoded text vs intended sentence, no lookup (centred layer-14 space; sentence-embedding model)

| source | layer-14 | shuffled | sentence model | shuffled |
|---|---|---|---|---|
| A_ssl_s42 | 0.876 [0.861, 0.890] | 0.004 | 0.764 [0.741, 0.786] | 0.078 |
| A_ssl_aero-1-audio-diffusion_s42 | 0.877 [0.863, 0.890] | 0.005 | 0.745 [0.723, 0.766] | 0.079 |
| B_ssl_s42 | 0.763 [0.743, 0.784] | 0.003 | 0.579 [0.553, 0.605] | 0.078 |
| B_ssl_s43 | 0.788 [0.769, 0.806] | 0.003 | 0.584 [0.560, 0.609] | 0.079 |
| B_ssl_s44 | 0.776 [0.755, 0.796] | 0.004 | 0.594 [0.567, 0.621] | 0.079 |
| B_ssl_aero-1-audio-diffusion_s42 | 0.824 [0.808, 0.841] | 0.003 | 0.663 [0.640, 0.686] | 0.079 |
| B_ssl_aero-1-audio-diffusion_s42__shuffled | 0.007 [-0.005, 0.019] | 0.005 | 0.077 [0.071, 0.084] | 0.080 |
| C_ssl_l14_b1024_s42 | 0.792 [0.773, 0.811] | 0.003 | 0.614 [0.588, 0.641] | 0.077 |
| C_ssl_aero-1-audio-diffusion_s42 | 0.817 [0.800, 0.834] | 0.003 | 0.655 [0.631, 0.679] | 0.079 |

## Nearest sentence of 8565 (intended sentence in the corpus)

| source | exact | layer-14 cosine | permuted | sentence-model cosine | permuted | WER | BERTScore F1 |
|---|---|---|---|---|---|---|---|
| stage1_neural | 9.1% | 0.380 [0.357, 0.403] | 0.003 | 0.206 [0.186, 0.228] | 0.075 | 93.6% | 0.305 |
| A_ssl_s42 | 86.8% | 0.919 [0.902, 0.935] | 0.003 | 0.885 [0.863, 0.906] | 0.076 | 11.2% | 0.893 |
| A_ssl_aero-1-audio-diffusion_s42 | 87.8% | 0.923 [0.906, 0.939] | 0.004 | 0.893 [0.871, 0.914] | 0.075 | 11.1% | 0.899 |
| B_ssl_s42 | 69.8% | 0.802 [0.777, 0.826] | 0.003 | 0.740 [0.709, 0.769] | 0.077 | 28.9% | 0.764 |
| B_ssl_s43 | 75.0% | 0.836 [0.813, 0.859] | 0.003 | 0.782 [0.754, 0.810] | 0.076 | 23.0% | 0.802 |
| B_ssl_s44 | 70.8% | 0.816 [0.792, 0.839] | 0.003 | 0.753 [0.724, 0.782] | 0.076 | 26.4% | 0.773 |
| B_ssl_aero-1-audio-diffusion_s42 | 81.2% | 0.878 [0.858, 0.897] | 0.004 | 0.837 [0.812, 0.862] | 0.075 | 16.6% | 0.851 |
| B_ssl_aero-1-audio-diffusion_s42__shuffled | 0.0% | 0.010 [-0.002, 0.022] | 0.005 | 0.074 [0.067, 0.080] | 0.077 | 115.6% | 0.159 |
| C_ssl_l14_b1024_s42 | 73.4% | 0.830 [0.808, 0.852] | 0.003 | 0.769 [0.740, 0.797] | 0.076 | 24.6% | 0.791 |
| C_ssl_aero-1-audio-diffusion_s42 | 79.2% | 0.869 [0.848, 0.889] | 0.004 | 0.820 [0.794, 0.845] | 0.076 | 17.4% | 0.838 |

## Nearest sentence with the intended one left out

| source | exact | layer-14 cosine | permuted | sentence-model cosine | permuted | WER | BERTScore F1 |
|---|---|---|---|---|---|---|---|
| stage1_neural | 0.0% | 0.329 [0.311, 0.348] | 0.003 | 0.132 [0.123, 0.142] | 0.075 | 102.3% | 0.241 |
| A_ssl_s42 | 0.0% | 0.573 [0.557, 0.590] | 0.003 | 0.227 [0.214, 0.240] | 0.076 | 81.7% | 0.334 |
| A_ssl_aero-1-audio-diffusion_s42 | 0.0% | 0.573 [0.556, 0.590] | 0.003 | 0.225 [0.212, 0.238] | 0.075 | 81.7% | 0.330 |
| B_ssl_s42 | 0.0% | 0.538 [0.519, 0.556] | 0.002 | 0.216 [0.203, 0.230] | 0.077 | 83.5% | 0.324 |
| B_ssl_s43 | 0.0% | 0.549 [0.531, 0.566] | 0.003 | 0.217 [0.204, 0.230] | 0.076 | 82.5% | 0.330 |
| B_ssl_s44 | 0.0% | 0.547 [0.529, 0.566] | 0.003 | 0.221 [0.208, 0.235] | 0.076 | 82.3% | 0.331 |
| B_ssl_aero-1-audio-diffusion_s42 | 0.0% | 0.562 [0.545, 0.579] | 0.004 | 0.224 [0.211, 0.237] | 0.076 | 81.8% | 0.333 |
| B_ssl_aero-1-audio-diffusion_s42__shuffled | 0.0% | 0.010 [-0.002, 0.022] | 0.005 | 0.074 [0.067, 0.080] | 0.077 | 115.6% | 0.159 |
| C_ssl_l14_b1024_s42 | 0.0% | 0.555 [0.537, 0.573] | 0.003 | 0.222 [0.209, 0.236] | 0.077 | 82.3% | 0.333 |
| C_ssl_aero-1-audio-diffusion_s42 | 0.0% | 0.560 [0.542, 0.577] | 0.003 | 0.223 [0.210, 0.237] | 0.076 | 81.1% | 0.334 |

## Six categories (k-means on train sentences' sentence-model embeddings; majority 23.3%, chance 16.7%)

| source | method | accuracy | balanced |
|---|---|---|---|
| stage1_neural | prototype | 0.268 [0.236, 0.300] | 0.305 |
| stage1_neural | logreg_val | 0.276 [0.244, 0.310] | 0.261 |
| A_ssl_s42 | text_cluster | 0.780 [0.748, 0.811] | 0.778 |
| A_ssl_aero-1-audio-diffusion_s42 | text_cluster | 0.794 [0.763, 0.823] | 0.797 |
| B_ssl_s42 | text_cluster | 0.641 [0.604, 0.676] | 0.644 |
| B_ssl_s43 | text_cluster | 0.654 [0.619, 0.689] | 0.649 |
| B_ssl_s44 | text_cluster | 0.658 [0.623, 0.693] | 0.658 |
| B_ssl_aero-1-audio-diffusion_s42 | text_cluster | 0.727 [0.693, 0.759] | 0.731 |
| B_ssl_aero-1-audio-diffusion_s42__shuffled | text_cluster | 0.191 [0.163, 0.220] | 0.174 |
| C_ssl_l14_b1024_s42 | text_cluster | 0.684 [0.651, 0.718] | 0.681 |
| C_ssl_aero-1-audio-diffusion_s42 | text_cluster | 0.714 [0.679, 0.748] | 0.714 |

### The clusters

- **0** (1036 train sentences, 131 test trials): what had gone on; this was a long time ago; what was going on there; it was a really good time; it was a huge mess; there was only like two or three; it must have been sort of interesting to us; and then everything went away for a couple years
- **1** (1167 train sentences, 113 test trials): we live in the country; i've got a place in the country; there is a place to stay close to my house; we have a big old farmhouse; my family is in the city right now; it's our first home; in a town adjacent to ours; we often like to eat local food
- **2** (1799 train sentences, 163 test trials): i do not do it like that; i just kind of do it; i do it like that; i do not like that; how do you like that; i don't do much with it; i do not do that; do you like that
- **3** (1295 train sentences, 74 test trials): my family will come home now; my family is here; my kids will come home soon; please leave some food for me to eat; my family is coming; okay am i going; is my family coming; i'll be here in case you need me
- **4** (1308 train sentences, 166 test trials): we should think twice about it before making a decision; i have other views on the subject; i believe this is not our problem; we know the consequences of that decision; i think people are right about this; i kind of look at it this way; we should change the way we think; it's a business decision
- **5** (702 train sentences, 66 test trials): i hope they are hungry; how they're going to feel about it; i hope they feel good; they were told that; they never go to see them; they do not; they have hope; they need success
