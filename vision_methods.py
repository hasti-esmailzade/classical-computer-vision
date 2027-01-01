"""Classical vision methods extracted from the computer vision coursework."""
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image


def gaussian_blur(img, sigma):
    a = np.asarray(img, dtype=float)
    return gaussian_filter(a, (sigma, sigma, 0) if a.ndim == 3 else sigma, mode="mirror")


def upscale_bicubic(img, scale):
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    def resize(channel):
        return np.asarray(Image.fromarray(channel).resize((w * scale, h * scale), Image.Resampling.BICUBIC))
    return np.clip(resize(a) if a.ndim == 2 else np.stack([resize(a[..., i]) for i in range(a.shape[2])], axis=-1), 0, 1)

def non_maximum_suppression(G, theta):
    M, N = G.shape
    Z = np.zeros((M, N), dtype=np.float32)
    angle = theta * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            q = 255
            r = 255
            
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = G[i, j + 1]
                r = G[i, j - 1]
            elif (22.5 <= angle[i, j] < 67.5):
                q = G[i + 1, j - 1]
                r = G[i - 1, j + 1]
            elif (67.5 <= angle[i, j] < 112.5):
                q = G[i + 1, j]
                r = G[i - 1, j]
            elif (112.5 <= angle[i, j] < 157.5):
                q = G[i - 1, j - 1]
                r = G[i + 1, j + 1]

            if (G[i, j] >= q) and (G[i, j] >= r):
                Z[i, j] = G[i, j]
            else:
                Z[i, j] = 0
    return Z

def gaussian_blur_manual(img, sigma=1.0):
    """Manual 2D Gaussian kernel convolution."""
    size = int(2 * np.ceil(3 * sigma) + 1)
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    kernel = g / g.sum()
    
    # Manual convolution
    padded = np.pad(img, size // 2, mode='reflect')
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i:i+size, j:j+size] * kernel)
    return out

def convolve_manual(img, kernel):
    """Manual 3x3 convolution."""
    padded = np.pad(img, 1, mode='reflect')
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i:i+3, j:j+3] * kernel)
    return out

def edges_mine(img):
    img_float = img.astype(np.float32)
    if img_float.max() > 1.0:
        img_float /= 255.0
        
    img_gray = img_float.mean(axis=2) if img_float.ndim == 3 else img_float
        
    # Replace ndimage.gaussian_filter
    smoothed = gaussian_blur_manual(img_gray, sigma=1.0)
    
    Kx = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
    Ky = np.array([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=np.float32)
    
    # Replace ndimage.convolve
    Ix = convolve_manual(smoothed, Kx)
    Iy = convolve_manual(smoothed, Ky)
    
    # Manual Magnitude and Angle
    G = np.sqrt(Ix**2 + Iy**2)
    theta = np.arctan2(Iy, Ix)
    
    # Use your existing non_maximum_suppression (which is already logic-heavy)
    thinned_edges = non_maximum_suppression(G, theta)
    
    # Manual 99.5 percentile
    flat_edges = thinned_edges.flatten()
    sorted_edges = np.sort(flat_edges)
    idx = int(0.995 * len(sorted_edges))
    p99 = sorted_edges[idx]
    
    return np.clip(thinned_edges / p99, 0, 1) if p99 > 0 else thinned_edges

def edges_mine_plus(img):
    """
    Innovation: Multi-scale edge detection (geometric mean of fine and coarse scales).
    Pure NumPy implementation using manual Gaussian blur and convolution.
    """
    img_float = img.astype(np.float32)
    if img_float.max() > 1.0:
        img_float /= 255.0
        
    img_gray = img_float.mean(axis=2) if img_float.ndim == 3 else img_float
        
    Kx = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
    Ky = np.array([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=np.float32)
    
    # Fine Scale
    smoothed_fine = gaussian_blur_manual(img_gray, sigma=1.0)
    Ix_fine = convolve_manual(smoothed_fine, Kx)
    Iy_fine = convolve_manual(smoothed_fine, Ky)
    G_fine = np.sqrt(Ix_fine**2 + Iy_fine**2)
    
    # Coarse Scale
    smoothed_coarse = gaussian_blur_manual(img_gray, sigma=2.5)
    Ix_coarse = convolve_manual(smoothed_coarse, Kx)
    Iy_coarse = convolve_manual(smoothed_coarse, Ky)
    G_coarse = np.sqrt(Ix_coarse**2 + Iy_coarse**2)
    
    # Geometric mean of both scales
    G_multiplied = np.sqrt(G_fine * G_coarse)
    theta_fine = np.arctan2(Iy_fine, Ix_fine)
    
    # Use your manual NMS
    thinned_edges = non_maximum_suppression(G_multiplied, theta_fine)
    
    # Manual percentile replacement
    flat_edges = thinned_edges.flatten()
    sorted_edges = np.sort(flat_edges)
    idx = int(0.995 * len(sorted_edges))
    p99 = sorted_edges[idx]
    
    return np.clip(thinned_edges / p99, 0, 1) if p99 > 0 else thinned_edges

def upscale_mine(lr, scale=2):
    """
    Classical edge-aware super-resolution.

    Pipeline:
        Bicubic Upsampling
            ->
        Gradient Estimation
            ->
        Mild Edge Enhancement
    """

    # Bicubic baseline
    hr = upscale_bicubic(lr, scale).astype(np.float64)

    # Compute image gradients

    gx = np.zeros_like(hr)
    gy = np.zeros_like(hr)

    gx[:,1:-1,:] = hr[:,2:,:] - hr[:,:-2,:]
    gy[1:-1,:,:] = hr[2:,:,:] - hr[:-2,:,:]

    grad = np.sqrt(gx*gx + gy*gy)

    # Gradient magnitude averaged across channels
    edge_strength = grad.mean(axis=2)

    # 3x3 blur

    p = np.pad(hr, ((1,1),(1,1),(0,0)), mode='edge')

    blur = (
        p[:-2,:-2] + p[:-2,1:-1] + p[:-2,2:] +
        p[1:-1,:-2] + p[1:-1,1:-1] + p[1:-1,2:] +
        p[2:,:-2] + p[2:,1:-1] + p[2:,2:]
    ) / 9.0

    detail = hr - blur

    # Edge-aware weighting

    edge_strength /= (edge_strength.max() + 1e-8)

    weight = edge_strength[...,None]

    # only a mild enhancement
    hr = hr + 0.15 * weight * detail

    return np.clip(hr,0,1)

def upscale_mine_innov(lr, scale=2):
    """
    Innovation:
    Adaptive edge-aware sharpening after bicubic interpolation.
    Strong edges receive more enhancement while smooth regions remain untouched.
    """

    hr = upscale_bicubic(lr, scale).astype(np.float64)

    gx = np.zeros_like(hr)
    gy = np.zeros_like(hr)

    gx[:,1:-1,:] = hr[:,2:,:] - hr[:,:-2,:]
    gy[1:-1,:,:] = hr[2:,:,:] - hr[:-2,:,:]

    grad = np.sqrt(gx**2 + gy**2).mean(axis=2)
    grad /= grad.max() + 1e-8

    p = np.pad(hr, ((1,1),(1,1),(0,0)), mode='edge')

    blur = (
        p[:-2,:-2] + p[:-2,1:-1] + p[:-2,2:] +
        p[1:-1,:-2] + p[1:-1,1:-1] + p[1:-1,2:] +
        p[2:,:-2] + p[2:,1:-1] + p[2:,2:]
    ) / 9.0

    detail = hr - blur

    # Innovation:
    adaptive_gain = 0.08 + 0.25 * grad[...,None]

    hr = hr + adaptive_gain * detail

    return np.clip(hr,0,1)

def box_filter(arr, size):
    kernel = np.ones((size, size)) / (size**2)
    # Using a 2D convolution via zero-padding (basic approach)
    padded = np.pad(arr, size // 2, mode='constant', constant_values=0)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            out[i, j] = np.sum(padded[i:i+size, j:j+size] * kernel)
    return out

def erode(mask, iterations=1):
    for _ in range(iterations):
        # A pixel is kept only if all neighbors (3x3) are True
        mask = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] &
                mask[1:-1, :-2] & mask[1:-1, 2:])
        mask = np.pad(mask, 1, mode='constant', constant_values=0)
    return mask

def dilate(mask, iterations=1):
    for _ in range(iterations):
        # A pixel is True if any neighbor is True
        mask = (mask[1:-1, 1:-1] | mask[:-2, 1:-1] | mask[2:, 1:-1] |
                mask[1:-1, :-2] | mask[1:-1, 2:])
        mask = np.pad(mask, 1, mode='constant', constant_values=0)
    return mask

def count_mine(img):
    """
    Pure NumPy implementation of your algorithm.
    Replaces scipy.ndimage with manual sliding windows and iterative operations.
    """
    img_f = img.astype(np.float32)
    if img_f.max() > 2.0:
        img_f /= 255.0

    local_mean = box_filter(img_f, 31)
    binary_mask = img_f > (local_mean + 0.02)

    # Opening = Erode then Dilate
    binary_mask = dilate(erode(binary_mask, 1), 1)
    # Closing = Dilate then Erode
    binary_mask = erode(dilate(binary_mask, 2), 2)

    # 3. Manual Distance Transform (Iterative Erosion)
    dist = np.zeros_like(img_f)
    cur_mask = binary_mask.copy()
    d = 0
    while cur_mask.any():
        dist[cur_mask] = d
        cur_mask = erode(cur_mask, 1)
        d += 1

    # 4. Manual Local Maxima
    dist_smoothed = gaussian_blur(dist, sigma=1.5)
    
    # Check 15x15 neighborhood
    padded_dist = np.pad(dist_smoothed, 7, mode='constant', constant_values=0)
    is_max = np.ones_like(dist_smoothed, dtype=bool)
    for i in range(15):
        for j in range(15):
            shifted = padded_dist[i:i+dist_smoothed.shape[0], j:j+dist_smoothed.shape[1]]
            is_max &= (dist_smoothed >= shifted)
            
    peaks = is_max & (dist_smoothed > 2.0)

    # 5. Manual Labeling (Flood-fill)
    labels = np.zeros_like(peaks, dtype=int)
    count = 0
    for y in range(peaks.shape[0]):
        for x in range(peaks.shape[1]):
            if peaks[y, x] and labels[y, x] == 0:
                count += 1
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    if labels[cy, cx] == 0:
                        labels[cy, cx] = count
                        for ny, nx in [(cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)]:
                            if 0 <= ny < peaks.shape[0] and 0 <= nx < peaks.shape[1] and peaks[ny, nx]:
                                stack.append((ny, nx))
                                
    return count, binary_mask

def estimate_blur(img):
    """
    Estimate image blur using the variance of the Laplacian.

    A small Gaussian pre-smoothing step is applied first so that
    sensor noise is not incorrectly interpreted as image detail.
    """

    img_f = img.astype(np.float32)

    if img_f.max() > 2.0:
        img_f /= 255.0

    denoised = gaussian_blur(img_f, sigma=1.5)

    kernel = np.array(
        [
            [0,  1, 0],
            [1, -4, 1],
            [0,  1, 0]
        ],
        dtype=np.float32
    )

    padded = np.pad(
        denoised,
        1,
        mode="edge"
    )

    lap = np.zeros_like(denoised)

    for i in range(denoised.shape[0]):
        for j in range(denoised.shape[1]):
            lap[i, j] = np.sum(
                padded[i:i + 3, j:j + 3] * kernel
            )

    return float(np.var(lap))

def count_mine_innov(img):
    """
    Blur-adaptive peak-separation innovation.

    The segmentation stage is kept identical to count_mine.
    Only the distance-map smoothing and local-maximum neighborhood
    are adapted according to the estimated blur.
    """

    img_f = img.astype(np.float32)

    if img_f.max() > 2.0:
        img_f /= 255.0

    blur_score = estimate_blur(img_f)

    if blur_score < 6e-6:
        # Strong blur
        peak_radius = 2       # 5x5 neighborhood

    elif blur_score < 1.2e-5:
        # Moderate blur
        peak_radius = 3       # 7x7 neighborhood

    else:
        # Relatively sharp image
        peak_radius = 4       # 9x9 neighborhood

    local_mean = box_filter(img_f, 31)
    binary_mask = img_f > (local_mean + 0.02)

    binary_mask = dilate(
        erode(binary_mask, 1),
        1
    )

    binary_mask = erode(
        dilate(binary_mask, 2),
        2
    )

    dist = np.zeros_like(img_f)

    cur_mask = binary_mask.copy()
    d = 0

    while cur_mask.any():
        dist[cur_mask] = d
        cur_mask = erode(cur_mask, 1)
        d += 1

    dist_smoothed = gaussian_blur(
        dist,
        sigma=0.8
    )

    window_size = 2 * peak_radius + 1

    padded_dist = np.pad(
        dist_smoothed,
        peak_radius,
        mode="constant",
        constant_values=0
    )

    is_max = np.ones_like(
        dist_smoothed,
        dtype=bool
    )

    for i in range(window_size):
        for j in range(window_size):
            shifted = padded_dist[
                i:i + dist_smoothed.shape[0],
                j:j + dist_smoothed.shape[1]
            ]

            is_max &= (
                dist_smoothed >= shifted
            )

    peaks = is_max & (dist_smoothed > 2.0)


    labels = np.zeros_like(
        peaks,
        dtype=int
    )

    count = 0

    for y in range(peaks.shape[0]):
        for x in range(peaks.shape[1]):

            if peaks[y, x] and labels[y, x] == 0:
                count += 1
                stack = [(y, x)]

                while stack:
                    cy, cx = stack.pop()

                    if labels[cy, cx] != 0:
                        continue

                    labels[cy, cx] = count

                    for ny, nx in [
                        (cy - 1, cx),
                        (cy + 1, cx),
                        (cy, cx - 1),
                        (cy, cx + 1)
                    ]:
                        if (
                            0 <= ny < peaks.shape[0]
                            and 0 <= nx < peaks.shape[1]
                            and peaks[ny, nx]
                            and labels[ny, nx] == 0
                        ):
                            stack.append((ny, nx))

    return count, binary_mask

def estimate_illuminant_mine(img_lin):
    """
    Shades-of-Gray illuminant estimation.

    A classical extension of Gray-World using
    the Minkowski norm (p=4).
    """

    p = 4

    L = (np.mean(np.power(img_lin, p), axis=(0, 1))) ** (1.0 / p)

    L = L / (np.linalg.norm(L) + 1e-12)

    return L

def estimate_illuminant_innov(img_lin):
    """
    Innovation:
    Adaptive Minkowski Norm (Dynamic Shades of Gray).
    Instead of using a fixed static power 'p' for all images, this algorithm 
    dynamically adjusts the p-norm based on the image's dynamic range (contrast).
    Higher contrast images get a higher p-weight to focus on stable highlights, 
    while low-contrast scenes utilize a lower p-weight to capture global statistics.
    """
    
    # 1. Compute a proxy for image dynamic range/contrast using standard deviation
    # We use a global brightness channel to estimate scene complexity
    gray_proxy = 0.299 * img_lin[:, :, 0] + 0.587 * img_lin[:, :, 1] + 0.114 * img_lin[:, :, 2]
    contrast = np.std(gray_proxy) / (np.mean(gray_proxy) + 1e-6)
    
    # 2. Dynamically map the contrast to an optimal Minkowski power p
    # High contrast -> Higher p (up to 5.0) | Low contrast -> Lower p (down to 2.5)
    p = 2.5 + np.clip(contrast * 4.0, 0.0, 2.5)

    L = (np.mean(img_lin**p, axis=(0, 1)))**(1 / p)
    
    L /= np.linalg.norm(L) + 1e-12

    return L
