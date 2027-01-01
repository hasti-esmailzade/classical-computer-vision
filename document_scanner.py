"""Classical document rectification and cleaning pipeline from coursework."""
from pathlib import Path
import time
import numpy as np
from PIL import Image

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def load_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def rgb2gray(image):
    return np.asarray(image) @ np.array([0.299, 0.587, 0.114])


# ======================= CAPSTONE FUNCTIONS =======================
# NumPy-only classical document rectification and cleaning pipeline.
# The functions are defined once; the next three cells run the full
# method, the baseline, and their comparison.


def cap_convolve2d(image, kernel):
    """Vectorized 2D convolution for a single-channel image."""

    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("cap_convolve2d expects a 2D image.")

    if kernel.ndim != 2:
        raise ValueError("kernel must be 2D.")

    kh, kw = kernel.shape

    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd.")

    padded = np.pad(
        image,
        ((kh // 2, kh // 2), (kw // 2, kw // 2)),
        mode="edge"
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kh, kw)
    )

    return np.einsum(
        "ijkl,kl->ij",
        windows,
        kernel,
        optimize=True
    ).astype(np.float32)


def cap_gaussian_kernel_1d(size, sigma):
    """Create a normalized one-dimensional Gaussian kernel."""

    if size <= 0 or size % 2 == 0:
        raise ValueError("Gaussian kernel size must be positive and odd.")

    if sigma <= 0:
        raise ValueError("Gaussian sigma must be positive.")

    radius = size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)

    kernel = np.exp(
        -(x ** 2) / (2.0 * sigma ** 2)
    )

    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def cap_gaussian_blur(image, size, sigma):
    """Separable Gaussian filtering implemented with NumPy."""

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("cap_gaussian_blur expects a 2D image.")

    kernel = cap_gaussian_kernel_1d(size, sigma)
    radius = size // 2

    padded_x = np.pad(
        image,
        ((0, 0), (radius, radius)),
        mode="edge"
    )

    windows_x = np.lib.stride_tricks.sliding_window_view(
        padded_x,
        size,
        axis=1
    )

    horizontal = np.tensordot(
        windows_x,
        kernel,
        axes=([-1], [0])
    ).astype(np.float32)

    padded_y = np.pad(
        horizontal,
        ((radius, radius), (0, 0)),
        mode="edge"
    )

    windows_y = np.lib.stride_tricks.sliding_window_view(
        padded_y,
        size,
        axis=0
    )

    return np.tensordot(
        windows_y,
        kernel,
        axes=([-1], [0])
    ).astype(np.float32)


def cap_sobel(gray):
    """Return Sobel x/y gradients and normalized edge magnitude."""

    gray = np.asarray(gray, dtype=np.float32)

    if gray.ndim != 2:
        raise ValueError("cap_sobel expects a 2D grayscale image.")

    kernel_x = np.array(
        [
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ],
        dtype=np.float32
    )

    kernel_y = np.array(
        [
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1]
        ],
        dtype=np.float32
    )

    gx = cap_convolve2d(gray, kernel_x)
    gy = cap_convolve2d(gray, kernel_y)

    magnitude = np.hypot(gx, gy).astype(np.float32)
    maximum = float(np.max(magnitude))

    if maximum > 1e-8:
        magnitude /= maximum
    else:
        magnitude.fill(0.0)

    return gx, gy, magnitude


def cap_hough_transform(
    edge_magnitude,
    weighted,
    edge_threshold=0.25,
    num_thetas=180
):
    """
    Hough transform used by both methods.

    weighted=True  -> proposed edge-strength-weighted voting
    weighted=False -> standard one-vote-per-edge-pixel ablation
    """

    edge_magnitude = np.asarray(
        edge_magnitude,
        dtype=np.float32
    )

    if edge_magnitude.ndim != 2:
        raise ValueError("edge_magnitude must be 2D.")

    if not 0.0 <= edge_threshold <= 1.0:
        raise ValueError("edge_threshold must be in [0, 1].")

    height, width = edge_magnitude.shape

    diagonal = int(
        np.ceil(np.hypot(height, width))
    )

    rhos = np.arange(
        -diagonal,
        diagonal + 1,
        dtype=np.float32
    )

    thetas = np.deg2rad(
        np.linspace(
            -90.0,
            90.0,
            num_thetas,
            endpoint=False
        )
    ).astype(np.float32)

    accumulator = np.zeros(
        (len(rhos), len(thetas)),
        dtype=np.float32
    )

    ys, xs = np.nonzero(
        edge_magnitude > edge_threshold
    )

    cos_theta = np.cos(thetas)
    sin_theta = np.sin(thetas)
    theta_indices = np.arange(len(thetas))

    for y, x in zip(ys, xs):
        rho_indices = (
            np.rint(
                x * cos_theta + y * sin_theta
            ).astype(np.int32)
            + diagonal
        )

        vote = (
            float(edge_magnitude[y, x])
            if weighted
            else 1.0
        )

        np.add.at(
            accumulator,
            (rho_indices, theta_indices),
            vote
        )

    return accumulator, rhos, thetas


def cap_hough_peaks(
    accumulator,
    num_peaks=12,
    suppression_rho=20,
    suppression_theta=10,
    min_peak_ratio=0.25
):
    """Extract separated Hough peaks using non-maximum suppression."""

    accumulator = np.asarray(
        accumulator,
        dtype=np.float32
    )

    if accumulator.ndim != 2:
        raise ValueError("accumulator must be 2D.")

    work = accumulator.copy()
    peaks = []

    global_maximum = float(np.max(work))

    if global_maximum <= 0:
        return peaks

    minimum_value = min_peak_ratio * global_maximum

    for _ in range(num_peaks):
        rho_index, theta_index = np.unravel_index(
            int(np.argmax(work)),
            work.shape
        )

        peak_value = float(
            work[rho_index, theta_index]
        )

        if peak_value < minimum_value:
            break

        peaks.append((rho_index, theta_index))

        rho_indices = np.arange(
            max(0, rho_index - suppression_rho),
            min(
                work.shape[0],
                rho_index + suppression_rho + 1
            )
        )

        theta_indices = (
            np.arange(
                theta_index - suppression_theta,
                theta_index + suppression_theta + 1
            )
            % work.shape[1]
        )

        work[np.ix_(rho_indices, theta_indices)] = 0.0

    return peaks


def cap_split_lines(peaks, rhos, thetas):
    """Separate approximately vertical and horizontal lines."""

    vertical = []
    horizontal = []

    for rho_index, theta_index in peaks:
        theta_degrees = float(
            np.rad2deg(thetas[theta_index])
        )

        line = (
            float(rhos[rho_index]),
            theta_degrees
        )

        if abs(theta_degrees) < 25.0:
            vertical.append(line)

        elif abs(theta_degrees) > 65.0:
            horizontal.append(line)

    return vertical, horizontal


def cap_select_document_lines(
    vertical,
    horizontal,
    image_shape
):
    """Select outer page lines using their image-centre positions."""

    if len(vertical) < 2:
        raise ValueError(
            "Document detection failed: fewer than two vertical lines."
        )

    if len(horizontal) < 2:
        raise ValueError(
            "Document detection failed: fewer than two horizontal lines."
        )

    height, width = image_shape[:2]
    centre_x = (width - 1) / 2.0
    centre_y = (height - 1) / 2.0

    def x_position(line):
        rho, theta_degrees = line
        theta = np.deg2rad(theta_degrees)
        cosine = np.cos(theta)
        sine = np.sin(theta)

        if abs(cosine) < 1e-8:
            return np.inf

        return (rho - centre_y * sine) / cosine

    def y_position(line):
        rho, theta_degrees = line
        theta = np.deg2rad(theta_degrees)
        cosine = np.cos(theta)
        sine = np.sin(theta)

        if abs(sine) < 1e-8:
            return np.inf

        return (rho - centre_x * cosine) / sine

    vertical_sorted = sorted(
        vertical,
        key=x_position
    )

    horizontal_sorted = sorted(
        horizontal,
        key=y_position
    )

    return (
        vertical_sorted[0],
        vertical_sorted[-1],
        horizontal_sorted[0],
        horizontal_sorted[-1]
    )


def cap_intersect_lines(line_1, line_2):
    """Return the intersection of two Hough lines."""

    rho_1, theta_1 = line_1
    rho_2, theta_2 = line_2

    theta_1 = np.deg2rad(theta_1)
    theta_2 = np.deg2rad(theta_2)

    matrix = np.array(
        [
            [np.cos(theta_1), np.sin(theta_1)],
            [np.cos(theta_2), np.sin(theta_2)]
        ],
        dtype=np.float64
    )

    if abs(np.linalg.det(matrix)) < 1e-8:
        return None

    return np.linalg.solve(
        matrix,
        np.array([rho_1, rho_2], dtype=np.float64)
    )


def cap_compute_homography(source_points, destination_points):
    """Compute a homography using normalized DLT."""

    source_points = np.asarray(
        source_points,
        dtype=np.float64
    )

    destination_points = np.asarray(
        destination_points,
        dtype=np.float64
    )

    if source_points.shape != (4, 2):
        raise ValueError("source_points must have shape (4, 2).")

    if destination_points.shape != (4, 2):
        raise ValueError("destination_points must have shape (4, 2).")

    def normalize_points(points):
        centroid = np.mean(points, axis=0)
        shifted = points - centroid

        mean_distance = float(
            np.mean(
                np.linalg.norm(shifted, axis=1)
            )
        )

        if mean_distance < 1e-12:
            raise ValueError("Degenerate point configuration.")

        scale = np.sqrt(2.0) / mean_distance

        transform = np.array(
            [
                [scale, 0.0, -scale * centroid[0]],
                [0.0, scale, -scale * centroid[1]],
                [0.0, 0.0, 1.0]
            ],
            dtype=np.float64
        )

        homogeneous = np.column_stack(
            [
                points,
                np.ones(len(points), dtype=np.float64)
            ]
        )

        normalized = (
            transform @ homogeneous.T
        ).T

        return normalized[:, :2], transform

    source_normalized, source_transform = normalize_points(
        source_points
    )

    destination_normalized, destination_transform = normalize_points(
        destination_points
    )

    rows = []

    for (x, y), (u, v) in zip(
        source_normalized,
        destination_normalized
    ):
        rows.append(
            [
                -x, -y, -1.0,
                0.0, 0.0, 0.0,
                u * x, u * y, u
            ]
        )

        rows.append(
            [
                0.0, 0.0, 0.0,
                -x, -y, -1.0,
                v * x, v * y, v
            ]
        )

    matrix = np.asarray(rows, dtype=np.float64)

    if np.linalg.matrix_rank(matrix) < 8:
        raise ValueError("Homography configuration is degenerate.")

    _, _, right_vectors = np.linalg.svd(matrix)

    normalized_homography = right_vectors[-1].reshape(3, 3)

    homography = (
        np.linalg.inv(destination_transform)
        @ normalized_homography
        @ source_transform
    )

    if abs(homography[2, 2]) > 1e-12:
        homography /= homography[2, 2]
    else:
        homography /= np.linalg.norm(homography)

    return homography.astype(np.float64)


def cap_apply_homography(homography, points):
    """Apply a homography to an array of 2D points."""

    points = np.asarray(points, dtype=np.float64)

    homogeneous = np.column_stack(
        [
            points,
            np.ones(len(points), dtype=np.float64)
        ]
    )

    mapped = (
        np.asarray(homography, dtype=np.float64)
        @ homogeneous.T
    ).T

    mapped /= mapped[:, 2:3]
    return mapped[:, :2]


def cap_warp_perspective(image, homography, output_size):
    """Vectorized inverse perspective mapping with bilinear sampling."""

    image = np.asarray(image, dtype=np.float32)
    output_height, output_width = map(int, output_size)

    if output_height <= 0 or output_width <= 0:
        raise ValueError("Output dimensions must be positive.")

    inverse_homography = np.linalg.inv(
        np.asarray(homography, dtype=np.float64)
    )

    output_y, output_x = np.indices(
        (output_height, output_width),
        dtype=np.float64
    )

    destination = np.stack(
        [
            output_x.ravel(),
            output_y.ravel(),
            np.ones(output_height * output_width)
        ],
        axis=0
    )

    source = inverse_homography @ destination
    denominator = source[2]

    valid = np.abs(denominator) > 1e-12

    source_x = np.zeros_like(denominator)
    source_y = np.zeros_like(denominator)

    source_x[valid] = source[0, valid] / denominator[valid]
    source_y[valid] = source[1, valid] / denominator[valid]

    valid &= (
        (source_x >= 0)
        & (source_y >= 0)
        & (source_x < image.shape[1] - 1)
        & (source_y < image.shape[0] - 1)
    )

    x_0 = np.floor(source_x[valid]).astype(np.int32)
    y_0 = np.floor(source_y[valid]).astype(np.int32)
    x_1 = x_0 + 1
    y_1 = y_0 + 1

    delta_x = (
        source_x[valid] - x_0
    ).astype(np.float32)

    delta_y = (
        source_y[valid] - y_0
    ).astype(np.float32)

    valid_indices = np.flatnonzero(valid)

    if image.ndim == 2:
        output = np.zeros(
            output_height * output_width,
            dtype=np.float32
        )

        values = (
            (1.0 - delta_y)
            * (
                (1.0 - delta_x) * image[y_0, x_0]
                + delta_x * image[y_0, x_1]
            )
            + delta_y
            * (
                (1.0 - delta_x) * image[y_1, x_0]
                + delta_x * image[y_1, x_1]
            )
        )

        output[valid_indices] = values
        return output.reshape(output_height, output_width)

    if image.ndim == 3:
        output = np.zeros(
            (output_height * output_width, image.shape[2]),
            dtype=np.float32
        )

        delta_x = delta_x[:, None]
        delta_y = delta_y[:, None]

        values = (
            (1.0 - delta_y)
            * (
                (1.0 - delta_x) * image[y_0, x_0]
                + delta_x * image[y_0, x_1]
            )
            + delta_y
            * (
                (1.0 - delta_x) * image[y_1, x_0]
                + delta_x * image[y_1, x_1]
            )
        )

        output[valid_indices] = values

        return output.reshape(
            output_height,
            output_width,
            image.shape[2]
        )

    raise ValueError("image must be grayscale or RGB.")


def cap_integral_image(image):
    """Return an integral image with a zero top/left border."""

    image = np.asarray(image, dtype=np.float64)

    integral = np.zeros(
        (image.shape[0] + 1, image.shape[1] + 1),
        dtype=np.float64
    )

    integral[1:, 1:] = np.cumsum(
        np.cumsum(image, axis=0),
        axis=1
    )

    return integral


def cap_adaptive_threshold(gray, window=31, C=0.05):
    """Vectorized adaptive mean threshold using an integral image."""

    gray = np.asarray(gray, dtype=np.float32)

    if gray.ndim != 2:
        raise ValueError("cap_adaptive_threshold expects a 2D image.")

    if window <= 0 or window % 2 == 0:
        raise ValueError("window must be positive and odd.")

    height, width = gray.shape
    radius = window // 2
    integral = cap_integral_image(gray)

    y = np.arange(height)
    x = np.arange(width)

    y_1 = np.maximum(y - radius, 0)
    y_2 = np.minimum(y + radius + 1, height)
    x_1 = np.maximum(x - radius, 0)
    x_2 = np.minimum(x + radius + 1, width)

    local_sum = (
        integral[y_2[:, None], x_2[None, :]]
        - integral[y_1[:, None], x_2[None, :]]
        - integral[y_2[:, None], x_1[None, :]]
        + integral[y_1[:, None], x_1[None, :]]
    )

    area = (
        (y_2 - y_1)[:, None]
        * (x_2 - x_1)[None, :]
    )

    local_mean = local_sum / area

    return (
        gray > local_mean - C
    ).astype(np.uint8)


def cap_load_input(image_or_path, image_id=None):
    """Load a path or normalize an already loaded RGB array."""

    if isinstance(image_or_path, (str, Path)):
        image = load_image(image_or_path)
        label = Path(image_or_path).name
    else:
        image = np.asarray(image_or_path, dtype=np.float32)
        label = image_id or "array_input"

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Capstone input must be an RGB image.")

    image = image.astype(np.float32)

    if image.max() > 1.0:
        image /= 255.0

    image = np.clip(image, 0.0, 1.0)
    return image, label


def cap_detect_geometry(
    image,
    weighted,
    edge_threshold=0.25,
    num_peaks=12,
    min_peak_ratio=0.25
):
    """Shared geometry pipeline; only Hough weighting is ablated."""

    gray = rgb2gray(image).astype(np.float32)

    blurred = cap_gaussian_blur(
        gray,
        size=5,
        sigma=1.2
    )

    gx, gy, edge_magnitude = cap_sobel(blurred)

    binary_edges = edge_magnitude > edge_threshold

    accumulator, rhos, thetas = cap_hough_transform(
        edge_magnitude,
        weighted=weighted,
        edge_threshold=edge_threshold,
        num_thetas=180
    )

    peaks = cap_hough_peaks(
        accumulator,
        num_peaks=num_peaks,
        suppression_rho=20,
        suppression_theta=10,
        min_peak_ratio=min_peak_ratio
    )

    vertical, horizontal = cap_split_lines(
        peaks,
        rhos,
        thetas
    )

    left, right, top, bottom = cap_select_document_lines(
        vertical,
        horizontal,
        image.shape
    )

    corner_list = [
        cap_intersect_lines(left, top),
        cap_intersect_lines(right, top),
        cap_intersect_lines(right, bottom),
        cap_intersect_lines(left, bottom)
    ]

    if any(point is None for point in corner_list):
        raise ValueError(
            "Document detection failed: invalid line intersections."
        )

    corners = np.asarray(
        corner_list,
        dtype=np.float32
    )

    if not np.all(np.isfinite(corners)):
        raise ValueError("Detected corners contain invalid values.")

    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])

    output_width = max(
        2,
        int(np.ceil(max(width_top, width_bottom)))
    )

    output_height = max(
        2,
        int(np.ceil(max(height_left, height_right)))
    )

    if (
        output_width > 2 * image.shape[1]
        or output_height > 2 * image.shape[0]
    ):
        raise ValueError(
            "Detected page geometry is implausibly large."
        )

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1]
        ],
        dtype=np.float32
    )

    homography = cap_compute_homography(
        corners,
        destination
    )

    rectified = cap_warp_perspective(
        image,
        homography,
        (output_height, output_width)
    )

    return {
        "image": image,
        "gray": gray,
        "blurred": blurred,
        "gx": gx,
        "gy": gy,
        "edge_magnitude": edge_magnitude,
        "binary_edges": binary_edges,
        "accumulator": accumulator,
        "rhos": rhos,
        "thetas": thetas,
        "peaks": peaks,
        "vertical_lines": vertical,
        "horizontal_lines": horizontal,
        "selected_lines": {
            "left": left,
            "right": right,
            "top": top,
            "bottom": bottom
        },
        "corners": corners,
        "destination": destination,
        "homography": homography,
        "rectified": rectified,
        "output_size": (output_height, output_width)
    }


def cap_run_full(image_or_path, image_id=None):
    """Run the proposed weighted-Hough + adaptive-cleaning method."""

    start = time.perf_counter()

    image, label = cap_load_input(
        image_or_path,
        image_id=image_id
    )

    result = cap_detect_geometry(
        image,
        weighted=True
    )

    rectified_gray = rgb2gray(
        result["rectified"]
    ).astype(np.float32)

    background = cap_gaussian_blur(
        rectified_gray,
        size=41,
        sigma=8.0
    )

    corrected = rectified_gray / np.maximum(
        background,
        1e-6
    )

    normalization_value = float(
        np.percentile(corrected, 99.0)
    )

    if normalization_value > 1e-8:
        corrected /= normalization_value
    else:
        corrected = np.zeros_like(
            corrected,
            dtype=np.float32
        )

    corrected = np.clip(
        corrected,
        0.0,
        1.0
    ).astype(np.float32)

    scan = cap_adaptive_threshold(
        corrected,
        window=31,
        C=0.05
    )

    result.update(
        {
            "image_id": label,
            "method": "Full method",
            "corrected": corrected,
            "scan": scan,
            "runtime_seconds": time.perf_counter() - start
        }
    )

    return result


def cap_run_baseline(image_or_path, image_id=None):
    """Run unweighted Hough + global mean threshold baseline."""

    start = time.perf_counter()

    image, label = cap_load_input(
        image_or_path,
        image_id=image_id
    )

    result = cap_detect_geometry(
        image,
        weighted=False
    )

    rectified_gray = rgb2gray(
        result["rectified"]
    ).astype(np.float32)

    valid_pixels = rectified_gray[
        rectified_gray > 0
    ]

    global_threshold = (
        float(np.mean(valid_pixels))
        if valid_pixels.size > 0
        else 0.5
    )

    scan = (
        rectified_gray > global_threshold
    ).astype(np.uint8)

    result.update(
        {
            "image_id": label,
            "method": "Baseline",
            "corrected": None,
            "scan": scan,
            "global_threshold": global_threshold,
            "runtime_seconds": time.perf_counter() - start
        }
    )

    return result


def cap_mapping_rmse(result):
    """Numerical sanity check for the estimated homography."""

    mapped = cap_apply_homography(
        result["homography"],
        result["corners"]
    )

    return float(
        np.sqrt(
            np.mean(
                (mapped - result["destination"]) ** 2
            )
        )
    )


def cap_dark_pixel_ratio(scan, margin=5):
    """Fraction of black pixels, excluding the thin warp border."""

    scan = np.asarray(scan)

    if (
        scan.shape[0] > 2 * margin
        and scan.shape[1] > 2 * margin
    ):
        scan = scan[
            margin:-margin,
            margin:-margin
        ]

    return float(np.mean(scan == 0))


def cap_plot_corners(axis, image, corners, title):
    """Display one image with detected page corners."""

    axis.imshow(image)
    axis.scatter(
        corners[:, 0],
        corners[:, 1],
        s=55,
        c="red"
    )

    for label, point in zip(
        ["TL", "TR", "BR", "BL"],
        corners
    ):
        axis.text(
            point[0] + 8,
            point[1] + 8,
            label,
            color="yellow",
            fontsize=9
        )

    axis.set_title(title)
    axis.axis("off")


def cap_show_full(result):
    """Show all important outputs from one full-method run."""

    mapping_rmse = cap_mapping_rmse(result)

    print("Image:", result["image_id"])
    print("Input shape:", result["image"].shape)
    print("Valid weighted-Hough peaks:", len(result["peaks"]))
    print(
        "Vertical / horizontal candidates:",
        len(result["vertical_lines"]),
        "/",
        len(result["horizontal_lines"])
    )
    print("Detected corners:\n", result["corners"])
    print("Rectified output size (H, W):", result["output_size"])
    print("Homography mapping RMSE:", mapping_rmse)
    print("Full-method dark-pixel ratio:", cap_dark_pixel_ratio(result["scan"]))
    print("Runtime (seconds):", result["runtime_seconds"])

    figure, axes = plt.subplots(
        2,
        4,
        figsize=(18, 9)
    )

    axes[0, 0].imshow(result["image"])
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(
        result["gray"],
        cmap="gray"
    )
    axes[0, 1].set_title("Grayscale")

    axes[0, 2].imshow(
        result["edge_magnitude"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title("Sobel Magnitude")

    cap_plot_corners(
        axes[0, 3],
        result["image"],
        result["corners"],
        "Weighted-Hough Corners"
    )

    axes[1, 0].imshow(
        np.log1p(result["accumulator"]),
        cmap="gray",
        aspect="auto"
    )
    axes[1, 0].set_title("Weighted Hough Accumulator")

    axes[1, 1].imshow(result["rectified"])
    axes[1, 1].set_title("Rectified")

    axes[1, 2].imshow(
        result["corrected"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("Illumination Corrected")

    axes[1, 3].imshow(
        result["scan"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 3].set_title("Full Final Scan")

    for axis in axes.ravel():
        axis.axis("off")

    plt.tight_layout()
    plt.show()


def cap_show_baseline(result):
    """Show all important outputs from one baseline run."""

    mapping_rmse = cap_mapping_rmse(result)

    print("Image:", result["image_id"])
    print("Valid unweighted-Hough peaks:", len(result["peaks"]))
    print(
        "Vertical / horizontal candidates:",
        len(result["vertical_lines"]),
        "/",
        len(result["horizontal_lines"])
    )
    print("Baseline corners:\n", result["corners"])
    print("Rectified output size (H, W):", result["output_size"])
    print("Global threshold:", result["global_threshold"])
    print("Homography mapping RMSE:", mapping_rmse)
    print("Baseline dark-pixel ratio:", cap_dark_pixel_ratio(result["scan"]))
    print("Runtime (seconds):", result["runtime_seconds"])

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(18, 5)
    )

    cap_plot_corners(
        axes[0],
        result["image"],
        result["corners"],
        "Unweighted-Hough Corners"
    )

    axes[1].imshow(
        np.log1p(result["accumulator"]),
        cmap="gray",
        aspect="auto"
    )
    axes[1].set_title("Unweighted Hough Accumulator")

    axes[2].imshow(result["rectified"])
    axes[2].set_title("Baseline Rectified")

    axes[3].imshow(
        result["scan"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[3].set_title("Global-Threshold Scan")

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()
    plt.show()


def cap_polygon_area(points):
    """Return the absolute area of a four-point polygon."""

    points = np.asarray(points, dtype=np.float64)
    x = points[:, 0]
    y = points[:, 1]

    return float(
        0.5
        * abs(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )
    )


def cap_side_edge_support(
    edge_magnitude,
    start,
    end,
    edge_threshold=0.18,
    radius=3,
    samples=240
):
    """
    Measure how continuously a detected page side is supported by edges.

    At every sampled point, a small neighbourhood is checked for an edge.
    The returned value is the fraction of supported samples.
    """

    edge_magnitude = np.asarray(
        edge_magnitude,
        dtype=np.float32
    )

    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    sample_count = max(
        2,
        int(
            min(
                samples,
                np.ceil(np.linalg.norm(end - start)) + 1
            )
        )
    )

    t = np.linspace(
        0.0,
        1.0,
        sample_count
    )

    points = (
        start[None, :] * (1.0 - t[:, None])
        + end[None, :] * t[:, None]
    )

    height, width = edge_magnitude.shape
    supported = 0

    for x, y in points:
        x_center = int(round(x))
        y_center = int(round(y))

        x_1 = max(0, x_center - radius)
        x_2 = min(width, x_center + radius + 1)
        y_1 = max(0, y_center - radius)
        y_2 = min(height, y_center + radius + 1)

        if x_1 >= x_2 or y_1 >= y_2:
            continue

        if np.max(
            edge_magnitude[y_1:y_2, x_1:x_2]
        ) >= edge_threshold:
            supported += 1

    return float(supported / sample_count)


def cap_validate_document_result(
    result,
    min_area_ratio=0.25,
    min_span_ratio=0.45,
    min_side_support=0.25,
    corner_tolerance_ratio=0.03
):
    """
    Validate whether the detected quadrilateral is a plausible document.

    A result is marked as failed when one or more required properties are
    absent: four finite corners near the image, a sufficiently large and
    convex quadrilateral, and continuous edge evidence on every page side.
    """

    image = np.asarray(result["image"])
    corners = np.asarray(
        result["corners"],
        dtype=np.float64
    )

    height, width = image.shape[:2]

    tolerance_x = corner_tolerance_ratio * width
    tolerance_y = corner_tolerance_ratio * height

    corners_inside = bool(
        np.all(corners[:, 0] >= -tolerance_x)
        and np.all(corners[:, 0] <= width - 1 + tolerance_x)
        and np.all(corners[:, 1] >= -tolerance_y)
        and np.all(corners[:, 1] <= height - 1 + tolerance_y)
    )

    area_ratio = (
        cap_polygon_area(corners)
        / float(height * width)
    )

    span_x_ratio = float(
        (np.max(corners[:, 0]) - np.min(corners[:, 0]))
        / width
    )

    span_y_ratio = float(
        (np.max(corners[:, 1]) - np.min(corners[:, 1]))
        / height
    )

    edges = np.roll(corners, -1, axis=0) - corners

    cross_products = (
        edges[:, 0] * np.roll(edges[:, 1], -1)
        - edges[:, 1] * np.roll(edges[:, 0], -1)
    )

    convex = bool(
        np.all(cross_products > 0)
        or np.all(cross_products < 0)
    )

    side_pairs = {
        "top": (corners[0], corners[1]),
        "right": (corners[1], corners[2]),
        "bottom": (corners[3], corners[2]),
        "left": (corners[0], corners[3])
    }

    side_support = {
        name: cap_side_edge_support(
            result["edge_magnitude"],
            start,
            end
        )
        for name, (start, end) in side_pairs.items()
    }

    minimum_support = float(
        min(side_support.values())
    )

    reasons = []

    if not corners_inside:
        reasons.append(
            "one or more detected corners lie outside the image"
        )

    if not convex:
        reasons.append(
            "the detected four-corner polygon is not convex"
        )

    if area_ratio < min_area_ratio:
        reasons.append(
            "the detected page occupies too little of the image"
        )

    if (
        span_x_ratio < min_span_ratio
        or span_y_ratio < min_span_ratio
    ):
        reasons.append(
            "the detected page does not span enough of the image"
        )

    weak_sides = [
        name
        for name, support in side_support.items()
        if support < min_side_support
    ]

    if weak_sides:
        reasons.append(
            "insufficient continuous edge support on: "
            + ", ".join(weak_sides)
        )

    diagnostics = {
        "corners_inside": corners_inside,
        "convex": convex,
        "area_ratio": float(area_ratio),
        "span_x_ratio": span_x_ratio,
        "span_y_ratio": span_y_ratio,
        "side_support": side_support,
        "minimum_side_support": minimum_support
    }

    return len(reasons) == 0, reasons, diagnostics


def cap_evaluate_failure_image(image_or_path):
    """
    Run the final method on a real failure-case photograph.

    Explicit detection exceptions and failed geometry validation are both
    recorded as failures. No artificial crop or image modification is used.
    """

    if isinstance(image_or_path, (str, Path)):
        image_path = Path(image_or_path)

        if not image_path.exists():
            print("\nFAILURE-CASE IMAGE WAS NOT FOUND")
            print("Set FAILURE_IMAGE_PATH to the actual filename.")
            print("Current path:", image_path)

            return {
                "image": image_path.name,
                "status": "not run",
                "failure_detected": False,
                "error": "file not found",
                "reasons": [],
                "diagnostics": {}
            }

    image, label = cap_load_input(image_or_path)

    failure_record = {
        "image": label,
        "status": None,
        "failure_detected": False,
        "error": None,
        "reasons": [],
        "diagnostics": {}
    }

    try:
        result = cap_run_full(
            image,
            image_id=label
        )

        passed, reasons, diagnostics = (
            cap_validate_document_result(result)
        )

        failure_record["diagnostics"] = diagnostics
        failure_record["reasons"] = reasons

        if passed:
            failure_record["status"] = (
                "unexpected pass: a plausible four-sided document "
                "was still detected"
            )
        else:
            failure_record["status"] = (
                "failure detected by geometry validation"
            )
            failure_record["failure_detected"] = True

        figure, axes = plt.subplots(
            1,
            3,
            figsize=(16, 5)
        )

        axes[0].imshow(image)
        axes[0].set_title("Real Failure-Case Input")

        cap_plot_corners(
            axes[1],
            image,
            result["corners"],
            "Detected Corners"
        )

        axes[2].imshow(
            result["scan"],
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[2].set_title("Produced Output")

        for axis in axes:
            axis.axis("off")

        plt.tight_layout()
        plt.show()

    except Exception as error:
        failure_record["status"] = (
            "explicit detection failure"
        )

        failure_record["failure_detected"] = True
        failure_record["error"] = (
            f"{type(error).__name__}: {error}"
        )

        figure, axis = plt.subplots(
            1,
            1,
            figsize=(8, 5)
        )

        axis.imshow(image)
        axis.set_title("Real Failure-Case Input")
        axis.axis("off")

        plt.tight_layout()
        plt.show()

    print("\nREAL FAILURE-CASE ANALYSIS")
    print("-" * 46)
    print("Image:", failure_record["image"])
    print("Status:", failure_record["status"])
    print(
        "Failure detected:",
        failure_record["failure_detected"]
    )

    if failure_record["error"] is not None:
        print("Observed error:", failure_record["error"])

    if failure_record["reasons"]:
        print("Validation reasons:")

        for reason in failure_record["reasons"]:
            print("-", reason)

    diagnostics = failure_record["diagnostics"]

    if diagnostics:
        print(
            "Area ratio:",
            f"{diagnostics['area_ratio']:.4f}"
        )

        print(
            "Horizontal / vertical span:",
            f"{diagnostics['span_x_ratio']:.4f}",
            "/",
            f"{diagnostics['span_y_ratio']:.4f}"
        )

        print("Side edge support:")

        for side, value in diagnostics["side_support"].items():
            print(
                f"  {side}: {value:.4f}"
            )

    print("\nReport-ready failure row:")
    print(
        "| "
        f"{failure_record['image']} | "
        f"{failure_record['status']} | "
        f"{failure_record['failure_detected']} |"
    )

    print(
        "\nInterpretation: the final method requires four visible, "
        "well-supported, approximately rectangular page boundaries."
    )

    return failure_record


def cap_compare_methods(
    full_result,
    baseline_result
):
    """
    Print all report-ready quantitative values and display comparisons.

    The corner distance is method disagreement, not ground-truth error.
    """

    if full_result["image_id"] != baseline_result["image_id"]:
        raise ValueError(
            "Full method and baseline must use the same image."
        )

    corner_disagreement = float(
        np.mean(
            np.linalg.norm(
                full_result["corners"]
                - baseline_result["corners"],
                axis=1
            )
        )
    )

    full_peak_count = len(full_result["peaks"])
    baseline_peak_count = len(baseline_result["peaks"])

    peak_reduction_percent = (
        100.0
        * (baseline_peak_count - full_peak_count)
        / baseline_peak_count
        if baseline_peak_count > 0
        else 0.0
    )

    full_dark_ratio = cap_dark_pixel_ratio(
        full_result["scan"]
    )

    baseline_dark_ratio = cap_dark_pixel_ratio(
        baseline_result["scan"]
    )

    metrics = {
        "image": full_result["image_id"],
        "full_success": True,
        "baseline_success": True,
        "weighted_peak_count": full_peak_count,
        "unweighted_peak_count": baseline_peak_count,
        "peak_reduction_percent": peak_reduction_percent,
        "corner_disagreement_pixels": corner_disagreement,
        "full_dark_pixel_ratio": full_dark_ratio,
        "baseline_dark_pixel_ratio": baseline_dark_ratio,
        "full_homography_rmse": cap_mapping_rmse(full_result),
        "baseline_homography_rmse": cap_mapping_rmse(baseline_result),
        "full_runtime_seconds": float(full_result["runtime_seconds"]),
        "baseline_runtime_seconds": float(baseline_result["runtime_seconds"]),
        "full_output_size": full_result["output_size"],
        "baseline_output_size": baseline_result["output_size"]
    }

    print("\nCAPSTONE QUANTITATIVE COMPARISON")
    print("-" * 46)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nReport-ready ablation row:")
    print(
        "| "
        f"{metrics['image']} | "
        f"{metrics['weighted_peak_count']} | "
        f"{metrics['unweighted_peak_count']} | "
        f"{metrics['peak_reduction_percent']:.2f}% | "
        f"{metrics['corner_disagreement_pixels']:.2f} px | "
        f"{metrics['full_dark_pixel_ratio']:.4f} | "
        f"{metrics['baseline_dark_pixel_ratio']:.4f} |"
    )

    print(
        "\nNote: corner_disagreement_pixels compares the two methods; "
        "it is not ground-truth corner error."
    )

    figure, axes = plt.subplots(
        2,
        4,
        figsize=(19, 10)
    )

    axes[0, 0].imshow(full_result["image"])
    axes[0, 0].set_title("Original")

    cap_plot_corners(
        axes[0, 1],
        full_result["image"],
        full_result["corners"],
        "Full: Weighted Corners"
    )

    cap_plot_corners(
        axes[0, 2],
        baseline_result["image"],
        baseline_result["corners"],
        "Baseline: Unweighted Corners"
    )

    axes[0, 3].imshow(full_result["image"])
    axes[0, 3].scatter(
        full_result["corners"][:, 0],
        full_result["corners"][:, 1],
        s=55,
        marker="o",
        label="Full"
    )

    axes[0, 3].scatter(
        baseline_result["corners"][:, 0],
        baseline_result["corners"][:, 1],
        s=55,
        marker="x",
        label="Baseline"
    )

    axes[0, 3].set_title("Corner Comparison")
    axes[0, 3].legend()

    axes[1, 0].imshow(full_result["rectified"])
    axes[1, 0].set_title("Full Rectification")

    axes[1, 1].imshow(baseline_result["rectified"])
    axes[1, 1].set_title("Baseline Rectification")

    axes[1, 2].imshow(
        full_result["scan"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("Full: Adaptive Scan")

    axes[1, 3].imshow(
        baseline_result["scan"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 3].set_title("Baseline: Global Scan")

    for axis in axes.ravel():
        axis.axis("off")

    plt.tight_layout()
    plt.show()

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Rectify and clean a photographed document")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = cap_run_full(args.image)
    Image.fromarray((np.clip(result["scan"], 0, 1) * 255).astype(np.uint8)).save(args.output)
