"""Two-view inference with the released DUSt3R, MASt3R and VGGT checkpoints. Each wrapper takes two native-resolution
RGB uint8 images and returns, at the model's own resolution:
  A1, A2  images the model saw (float [0,1]);  X11, X21  points of view-1 / view-2 pixels in camera-1 frame;
  C1, C2  confidences (1 + exp(.) for all three);  K  intrinsics after the model's resize;  t_infer  seconds.
VGGT additionally returns its camera-head estimate of the camera-1 -> camera-2 transform (head_R, head_t)."""
import sys, time
import numpy as np
import torch
from . import config as C
from .imaging import model_image, model_K

sys.path[:0] = [f"{C.EXT}/mast3r", f"{C.EXT}/mast3r/dust3r", f"{C.EXT}/vggt"]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _PairModel:
    """DUSt3R and MASt3R: one forward pass on the ordered pair (view 1, view 2)."""

    def __init__(self, name, device="cuda"):
        self.name, self.device = name, device
        if name == "dust3r":
            from dust3r.model import AsymmetricCroCo3DStereo
            self.model = AsymmetricCroCo3DStereo.from_pretrained(C.CKPT["dust3r"]).to(device).eval()
        else:
            import mast3r.utils.path_to_dust3r  # noqa: F401
            from mast3r.model import AsymmetricMASt3R
            self.model = AsymmetricMASt3R.from_pretrained(C.CKPT["mast3r"]).to(device).eval()

    def _view(self, A, i):
        t = torch.from_numpy(A).permute(2, 0, 1)[None].float() * 2 - 1      # == ToTensor + Normalize(0.5, 0.5)
        return dict(img=t, true_shape=np.int32([A.shape[:2]]), idx=i, instance=str(i))

    @torch.no_grad()
    def __call__(self, img1, img2, K_native):
        from dust3r.inference import inference
        A1, A2 = model_image(self.name, img1), model_image(self.name, img2)
        _sync(); t0 = time.perf_counter()
        out = inference([(self._view(A1, 0), self._view(A2, 1))], self.model, self.device, batch_size=1, verbose=False)
        _sync(); dt = time.perf_counter() - t0
        p1, p2 = out["pred1"], out["pred2"]
        return dict(A1=A1, A2=A2, K=model_K(self.name, K_native), t_infer=dt,
                    X11=p1["pts3d"][0].float().cpu().numpy(), X21=p2["pts3d_in_other_view"][0].float().cpu().numpy(),
                    C1=p1["conf"][0].float().cpu().numpy(), C2=p2["conf"][0].float().cpu().numpy())


class _VGGT:
    def __init__(self, device="cuda"):
        from vggt.models.vggt import VGGT
        self.name, self.device = "vggt", device
        m = VGGT()
        m.load_state_dict(torch.load(C.CKPT["vggt"], map_location="cpu"))
        self.model = m.to(device).eval()
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    @torch.no_grad()
    def __call__(self, img1, img2, K_native):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        A1, A2 = model_image("vggt", img1), model_image("vggt", img2)
        x = torch.from_numpy(np.stack([A1, A2])).permute(0, 3, 1, 2).to(self.device)
        _sync(); t0 = time.perf_counter()
        with torch.cuda.amp.autocast(dtype=self.dtype):
            pred = self.model(x)
        _sync(); dt = time.perf_counter() - t0
        ext, _ = pose_encoding_to_extri_intri(pred["pose_enc"], x.shape[-2:])
        E = ext[0].float().cpu().numpy()                      # (2, 3, 4) world->camera, world = camera 1
        T1 = np.eye(4); T1[:3] = E[0]
        T2 = np.eye(4); T2[:3] = E[1]
        T21 = T2 @ np.linalg.inv(T1)                            # camera-1 -> camera-2 (T1 is ~identity by design)
        wp = pred["world_points"][0].float().cpu().numpy()
        wc = pred["world_points_conf"][0].float().cpu().numpy()
        return dict(A1=A1, A2=A2, K=model_K("vggt", K_native), t_infer=dt, X11=wp[0], X21=wp[1], C1=wc[0], C2=wc[1],
                    head_R=T21[:3, :3], head_t=T21[:3, 3])


def load_model(name, device="cuda"):
    return _VGGT(device) if name == "vggt" else _PairModel(name, device)
