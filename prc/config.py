"""All fixed settings of the study in one place. Nothing here is tuned on results."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../dip
REPO = os.path.dirname(ROOT)                                                  # .../vggt_dust3r_robustness
DATA = os.environ.get("DIP_DATA", f"{ROOT}/data")                              # TUM archives (tgz/) + extracted frames (seq/)
EXT = os.environ.get("DIP_EXT", f"{ROOT}/third_party")                         # model code + checkpoints (setup_third_party.sh)
TGZ = f"{DATA}/tgz"
SEQ_DIR = f"{DATA}/seq"
RESULTS = f"{ROOT}/results"
FIGURES = f"{ROOT}/figures"
LOGS = f"{ROOT}/logs"
MANIFEST = f"{ROOT}/manifest/pairs.json"

CKPT = dict(
    dust3r=f"{EXT}/ckpt/dust3r",                    # naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt (config.json + safetensors)
    mast3r=f"{EXT}/ckpt/mast3r",                    # naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
    vggt=f"{EXT}/ckpt/vggt_model.pt",               # facebook/VGGT-1B
)
MODELS = ["dust3r", "mast3r", "vggt"]

# ---------------- TUM RGB-D ----------------
# Intrinsics / distortion of the RGB camera from the TUM file-format page. Depth is registered to RGB (factor 5000).
# fr1 images are distorted (OpenCV k1,k2,p1,p2,k3) and are undistorted to a pinhole camera with the same K before use.
CAMERAS = {
    "fr1": dict(fx=517.306408, fy=516.469215, cx=318.643040, cy=255.313989, dist=[0.262383, -0.953104, -0.005358, 0.002628, 1.163314]),
    "fr3": dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6, dist=[0.0, 0.0, 0.0, 0.0, 0.0]),
}
DEPTH_FACTOR = 5000.0
SEQUENCES = {   # name -> (camera, scene category)
    "rgbd_dataset_freiburg1_desk": ("fr1", "cluttered"),
    "rgbd_dataset_freiburg1_desk2": ("fr1", "cluttered"),
    "rgbd_dataset_freiburg3_structure_texture_far": ("fr3", "textured"),
    "rgbd_dataset_freiburg3_nostructure_texture_far": ("fr3", "textured"),
    "rgbd_dataset_freiburg3_structure_notexture_far": ("fr3", "low-texture"),
    "rgbd_dataset_freiburg3_cabinet": ("fr3", "low-texture"),
}
SEQ_SHORT = {
    "rgbd_dataset_freiburg1_desk": "fr1_desk", "rgbd_dataset_freiburg1_desk2": "fr1_desk2",
    "rgbd_dataset_freiburg3_structure_texture_far": "fr3_str_tex_far", "rgbd_dataset_freiburg3_nostructure_texture_far": "fr3_nostr_tex_far",
    "rgbd_dataset_freiburg3_structure_notexture_far": "fr3_str_notex_far", "rgbd_dataset_freiburg3_cabinet": "fr3_cabinet",
}
MAX_ASSOC_DT = 0.02          # s, rgb<->depth association
MAX_GT_GAP = 0.05            # s, max distance to a ground-truth sample used for pose interpolation
DEPTH_RANGE = (0.1, 10.0)    # m, valid GT depth

# Pairs: three baselines by frame gap, frozen in a manifest. Sequences move at very different speeds, so the gap is set
# per sequence from its median camera speed so that each baseline means a similar camera displacement everywhere:
# gap_b = max(2, round(target_b / median per-frame translation)).
BASELINES = {"small": 0.08, "medium": 0.16, "large": 0.32}   # target camera displacement (m)
MIN_TRANSLATION = 0.05       # m; below this the translation direction is ill-conditioned (checked: errors
                             # of 15-60 deg on clean 2-7 cm pairs while rotation errors were 1-2 deg)
MIN_OVERLAP = 0.5            # fraction of view-1 GT pixels visible (and unoccluded) in view 2
N_CLEAN_PAIRS = 100
N_DEGRADE_PAIRS = 60
MANIFEST_SEED = 0

# ---------------- degradations (applied at native 640x480 in linear intensity) ----------------
DEGRADATIONS = ["exposure", "noise", "motion_blur", "low_light", "haze"]
LEVELS = [1, 2, 3, 4]
SEEDS = [0, 1, 2]
SYMMETRY = ["one", "both"]   # one: only view 2 degraded (view 1 = clean reference); both: both views degraded
EXPOSURE_EV = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}             # stops; direction (over/under) drawn per pair and seed
NOISE_SIGMA = {1: 0.01, 2: 0.02, 3: 0.04, 4: 0.08}          # additive Gaussian, linear intensity in [0,1]
BLUR_LEN_640 = {1: 5, 2: 11, 3: 21, 4: 35}                   # px at 640 px width, random angle per view
LOWLIGHT_SCALE = {1: 0.25, 2: 0.10, 3: 0.04, 4: 0.015}       # exposure scaling before Poisson-Gaussian noise
LOWLIGHT_FULL_WELL = 1000.0                                  # electrons at linear intensity 1
LOWLIGHT_READ = 0.002                                        # read noise std, linear units (2 e-)
HAZE_BETA = {1: 0.15, 2: 0.30, 3: 0.60, 4: 1.20}             # 1/m, t = exp(-beta d)
HAZE_AIRLIGHT = 0.85                                         # linear intensity of the airlight A

# ---------------- enhancement ----------------
ENHANCE_FOR = {"exposure": "clahe", "low_light": "nlm+clahe", "noise": "nlm", "haze": "dcp"}   # motion blur: none
CLAHE_CLIP, CLAHE_TILES = 2.0, (8, 8)
NLM_TEMPLATE, NLM_SEARCH, NLM_H_PER_SIGMA = 7, 21, 1.0
DCP_PATCH, DCP_OMEGA, DCP_T0, DCP_TOP = 15, 0.95, 0.1, 0.001
GUIDED_RADIUS, GUIDED_EPS = 40, 1e-3

# ---------------- reprojection consistency P ----------------
ALPHA = 0.85                 # SSIM / L1 weight (Monodepth convention)
SSIM_WIN = 3                 # uniform window; SSIM matches skimage(win_size=3, sample covariance)
CONF_QUANTILE = 0.20         # per-model confidence threshold = this quantile of the model's confidence over all
                             # pixels of the 100 clean pairs (fixed before any degraded run; results/conf_thresholds.json)
CONF_THR_GT = 1.5            # threshold used with ground-truth geometry (harness validation), where conf is 0 or 10
OCC_TOL = 0.10               # relative depth tolerance of the occlusion test
MIN_COVERAGE = 0.005         # below this fraction of valid pixels a direction scores P = 1 (worst)

# ---------------- pose ----------------
PNP_REPROJ_PX = 3.0
PNP_ITERS = 1000
PNP_CONF = 0.999
PNP_MAX_POINTS = 5000
PNP_MIN_POINTS = 100
FAIL_ROT_DEG = 10.0          # primary failure (proposal): rotation error exceeds this
FAIL_MAX_DEG = 20.0          # secondary failure (fixed before results): max(rotation, translation-direction) error exceeds this
AUC_THRESHOLDS = [5, 10, 20]
N_BOOT = 1000
