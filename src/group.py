import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- utility: per-batch Gram–Schmidt to orthonormalize rows ---
def gram_schmidt_rows(E, eps=1e-8):
    """
    Orthonormalize rows of E per batch using Gram–Schmidt.
    E: (B, k, N) with k = #generators, N = flattened feature size.
    Returns Q: (B, k, N) with orthonormal rows.
    """
    B, k, N = E.shape
    Q = []
    for i in range(k):
        v = E[:, i, :]                     # (B,N)
        for q in Q:                        # subtract projections on previous rows
            proj = (v * q).sum(dim=1, keepdim=True) * q
            v = v - proj
        v = v / (v.norm(dim=1, keepdim=True) + eps)
        Q.append(v)
    return torch.stack(Q, dim=1)           # (B,k,N)


# --- custom autograd function ---
class _SE2ProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rho, kx, ky):
        # save input & params for backward
        ctx.save_for_backward(x, torch.tensor(rho, device=x.device), kx, ky)
        return x.detach()  # identity forward

    @staticmethod
    def backward(ctx, g):
        x, rho_t, kx, ky = ctx.saved_tensors
        rho = float(rho_t.item())


        if rho <= 0.0:
            return g, None, None, None

        B, C, H, W = x.shape

        # --- spatial gradients with reflect padding (Sobel) ---
        def grad_xy(inp, k):
            inp = F.pad(inp, (1,1,1,1), mode='reflect')
            return F.conv2d(inp, k.expand(C,1,3,3), groups=C)

        ex = grad_xy(x, kx)   # ∂x S
        ey = grad_xy(x, ky)   # ∂y S

        # --- rotation generator: x∂y - y∂x ---
        ys = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype)
        ygr, xgr = torch.meshgrid(ys, xs, indexing="ij")
        xgr = xgr.view(1,1,H,W).expand(B,C,-1,-1)
        ygr = ygr.view(1,1,H,W).expand(B,C,-1,-1)
        eθ = xgr * ey - ygr * ex

        # --- flatten generators ---
        def flat(t): return t.reshape(B, -1)
        E = torch.stack([flat(ex), flat(ey), flat(eθ)], dim=1)   # (B,3,N)

        # --- orthonormalize ---
        Q = gram_schmidt_rows(E)

        # --- project g onto tangent span ---
        g_flat = flat(g)                                        # (B,N)
        coeffs = (Q * g_flat.unsqueeze(1)).sum(dim=2)           # (B,3)
        g_tan = (coeffs.unsqueeze(2) * Q).sum(dim=1)            # (B,N)
        g_proj = g_flat - rho * g_tan                           # (B,N)

        g_proj = g_proj.view_as(g)

        # --- diagnostics ---
        with torch.no_grad():
            gg = g_flat.norm(dim=1).mean().item()
            gpn = g_proj.flatten(1).norm(dim=1).mean().item()
            leak = (g_tan.norm(dim=1) / (g_flat.norm(dim=1)+1e-12)).mean().item()
            cos = ((g_flat*g_proj.flatten(1)).sum(dim=1) / 
                   (g_flat.norm(dim=1)*g_proj.flatten(1).norm(dim=1)+1e-12)).mean().item()

            if np.random.randint(100) > 95:
                print(f"[SE2proj] |g|={gg:.3e} |g⊥|={gpn:.3e} leak={leak:.3f} cos={cos:.4f}")

        return g_proj, None, None, None   # only grad wrt x


# --- nn.Module wrapper ---
class SE2Projector(nn.Module):
    def __init__(self, rho=1.0):
        super().__init__()
        self.rho = rho
        # Sobel kernels
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)/8.0
        ky = kx.transpose(2,3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x):
        return _SE2ProjectFn.apply(x, self.rho, self.kx, self.ky)





class _AffineProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rho, kx, ky, use_weights, wvec):
        # stash tensors; keep graph via clone (no detach)
        ctx.save_for_backward(x, torch.tensor(rho, device=x.device), kx, ky,
                              torch.tensor(int(use_weights), device=x.device),
                              wvec if wvec is not None else torch.tensor([], device=x.device))
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        x, rho_t, kx, ky, use_w_t, wvec = ctx.saved_tensors
        rho = float(rho_t.item())
        use_weights = bool(int(use_w_t.item()))
        if rho <= 0.0:
            return g, None, None, None, None, None

        B, C, H, W = x.shape

        # Sobel with reflect padding
        def grad_xy(inp, k):
            ip = F.pad(inp, (1,1,1,1), mode='reflect')
            return F.conv2d(ip, k.expand(C,1,3,3), groups=C)

        ex = grad_xy(x, kx)   # ∂x X
        ey = grad_xy(x, ky)   # ∂y X

        # grid in [-1,1]
        ys = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype)
        ygr, xgr = torch.meshgrid(ys, xs, indexing="ij")
        xgr = xgr.view(1,1,H,W).expand(B,C,-1,-1)
        ygr = ygr.view(1,1,H,W).expand(B,C,-1,-1)

        # --- Affine generators (6) ---
        e_Tx   = ex
        e_Ty   = ey
        e_R    = -ygr * ex + xgr * ey
        e_Siso =  xgr * ex + ygr * ey
        e_Sani =  xgr * ex - ygr * ey
        e_Hx   =  ygr * ex
        e_Hy   =  xgr * ey

        gens = [e_Tx, e_Ty, e_R, e_Siso, e_Sani, e_Hx, e_Hy]  # k=7
        # If you prefer strictly 6 DOF, you can drop S_aniso or one shear; keeping 7 often helps practice.

        def flat(t): return t.reshape(B, -1)
        E = torch.stack([flat(g_i) for g_i in gens], dim=1)  # (B, k, N)

        # Optional per-generator weights (stabilize/softly prefer some)
        if use_weights and wvec.numel() == E.size(1):
            E = wvec.view(1, -1, 1) * E

        # Orthonormalize row basis
        Q = gram_schmidt_rows(E)  # (B,k,N)

        # Project incoming grad onto tangent span, then remove with rho
        g_flat = g.reshape(B, -1)                           # (B,N)
        coeffs = (Q * g_flat.unsqueeze(1)).sum(dim=2)       # (B,k)
        g_tan  = (coeffs.unsqueeze(2) * Q).sum(dim=1)       # (B,N)

        with torch.no_grad():
            gn = g_flat.norm(dim=1, keepdim=True) + 1e-12
            leak = g_tan.norm(dim=1, keepdim=True) / gn              # (B,1)   


        g_proj = g_flat - rho * g_tan                       # (B,N)
        g_proj = g_proj.view_as(g)

        # Diagnostics (batch means)
        # with torch.no_grad():       
        #     gg   = g_flat.norm(dim=1)
        #     gt   = g_tan.norm(dim=1)

        #     gp   = g_proj.flatten(1).norm(dim=1)
        #     cos  = ((g_flat * g_proj.flatten(1)).sum(dim=1) /
        #             (gg * gp + 1e-12)).mean().item()

            # if np.random.randint(100) > 95:
            #     print(f"[AffineProj] |g|={gg.mean():.3e} |g⊥|={gp.mean():.3e} leak={leak.mean().item():.3f} cos={cos:.4f}")

        # g_proj = g_proj * ( 1/(abs(cos) + 1e-12) )

        return g_proj, None, None, None, None, None

class AffineProjector(nn.Module):
    """
    Activation-space projector for the 2D affine group (translations, rotation, scales, shears).
    Place it BETWEEN learnable layers with spatial maps (e.g., after conv2 + ReLU).
    """
    def __init__(self, rho=1.0, weights=None):
        super().__init__()
        self.rho = float(rho)
        # Sobel kernels
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)/8.0
        ky = kx.transpose(2,3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        if weights is not None:
            w = torch.as_tensor(weights, dtype=torch.float32)
            self.register_buffer("wvec", w)
            self.use_weights = True
        else:
            self.register_buffer("wvec", torch.tensor([]))
            self.use_weights = False

    def forward(self, x):
        return _AffineProjectFn.apply(x, self.rho, self.kx, self.ky, self.use_weights, self.wvec)