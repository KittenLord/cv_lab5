import cv2
import matplotlib.pyplot as plt
import numpy as np
import os





# UTILS

def calculate_luminance(color):
    return (0.299 * color[0] +
            0.587 * color[1] +
            0.114 * color[2])

def get_sample_path(id):
    return f"./samples/{id}.jpg"

def get_output_name(id):
    return f"{id}.png"

def load_image(path):
    pixels_bgr = cv2.imread(path)
    pixels_rgb = cv2.cvtColor(pixels_bgr, cv2.COLOR_BGR2RGB)
    return pixels_rgb
    
def save_image(directory, name, image):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

def apply_mask_hide(image, mask):
    result = image.copy()
    result[mask == 255] = (0, 0, 0)
    return result

def display_images(images, labels):
    SUBPLOT_SIZE = 6
    plt.figure(figsize=(len(images) * SUBPLOT_SIZE, 8))

    for i in range(0, len(images)):
        image = images[i]
        label = labels[i]

        plt.subplot(1, len(images), (i + 1))
        plt.imshow(image)
        plt.title(label)

    plt.show()




# NOTE: not really necessary tbh
def blur_gaussian(image, kernel_side=5, sigma=3):
    result = cv2.GaussianBlur(image, (kernel_side, kernel_side), sigma, sigma)
    return result

def clusterize_kmeans(image, k, attempts):
    samples = np.float32(image.reshape((-1, 3)))

    _, labels, centers = cv2.kmeans(
        samples, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
        attempts, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    clusters = centers[labels.flatten()]
    result = clusters.reshape((image.shape))

    return result

def mask_closest_clusters(pixels, clusters_image, target_color, color_tolerance=80.0, noise_min=30.0, noise_max=300.0, secondary_color_tolerance=80.0):
    clusters = clusters_image.reshape(-1, 3)
    unique_colors = np.unique(clusters, axis=0)

    # print("UNIQUE")
    # print(unique_colors)

    luminance = np.apply_along_axis(calculate_luminance, axis=1, arr=unique_colors)
    sorted_indices = np.argsort(luminance)

    # print("LUM")
    # print(luminance)

    # print("SORTED")
    # print(sorted_indices)

    target_color_arr = np.array(target_color, dtype=np.float32)

    first_color_candidates = [idx for idx in sorted_indices if np.linalg.norm(unique_colors[idx].astype(np.float32) - target_color_arr) < color_tolerance]
    first_within_tolerance = len(first_color_candidates) != 0
    first_color_index = 0 if not first_within_tolerance else first_color_candidates[0]

    first_color = unique_colors[first_color_index]
    first_dist = float(np.linalg.norm(first_color.astype(np.float32) - target_color_arr))
    first_color_arr = first_color.astype(np.float32)

    # print("TARGET")
    # print(first_color)



    second_color_candidates = [idx for idx in sorted_indices if idx != first_color_index and np.linalg.norm(unique_colors[idx].astype(np.float32) - first_color_arr) < secondary_color_tolerance]
    second_within_tolerance = len(second_color_candidates) != 0

    second_color_index = 0 if not second_within_tolerance else second_color_candidates[0]
    second_color = unique_colors[second_color_index]
    second_dist = float(np.linalg.norm(second_color.astype(np.float32) - first_color_arr))


    color_mask = np.all(clusters_image == first_color.reshape(1, 1, 3), axis=2).astype(np.uint8) * 255

    if second_within_tolerance:
        second_mask = np.all(clusters_image == second_color.reshape(1, 1, 3), axis=2).astype(np.uint8) * 255

        inner_mask = cv2.erode(second_mask, np.ones((3, 3), np.uint8), iterations=2)
        if not np.any(inner_mask):
            inner_mask = second_mask

        lap = cv2.Laplacian(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), cv2.CV_64F)
        lap_values = lap[inner_mask.astype(bool)]

        noise_level = float(lap_values.var())

        if noise_min <= noise_level <= noise_max:
            color_mask = cv2.bitwise_or(color_mask, second_mask)

    return color_mask

def merge_clusters(clusters, color_tolerance=20.0):
    pixels = clusters.reshape(-1, 3)
    unique_colors = np.unique(pixels, axis=0)

    if len(unique_colors) <= 1:
        return clusters.copy()

    work_list = unique_colors.copy()
    while True:
        if len(work_list) <= 1:
            break

        colors = work_list.astype(np.float32)
        diffs = colors[:, None, :] - colors[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        np.fill_diagonal(dists, 9999999999)

        index = np.argmin(dists)
        i, j = divmod(index, dists.shape[1])
        dist = dists[i, j]

        if dist > color_tolerance:
            break

        avg_color = ((colors[i] + colors[j]) / 2.0).astype(np.uint8).reshape(1, 3)

        temp_mask = np.ones(len(work_list), dtype=bool)
        temp_mask[i] = False
        temp_mask[j] = False
        work_list = np.concatenate([work_list[temp_mask], avg_color], axis=0)

    remaining_colors = work_list

    x, y, _ = clusters.shape
    centers = remaining_colors.astype(np.float32)
    pixels_f = pixels.astype(np.float32)

    diff = pixels_f[:, None, :] - centers[None, :, :]
    dist = np.sum(diff ** 2, axis=2)
    cluster_indexes = np.argmin(dist, axis=1)

    reclusterized_pixels = centers[cluster_indexes].astype(np.uint8)
    reclusterized_image = reclusterized_pixels.reshape(x, y, 3)

    return reclusterized_image

def mask_edges(image, merge_kernel_size):
    blurred = blur_gaussian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 3, 1.0)
    edges = cv2.Canny(blurred, threshold1=10, threshold2=20, apertureSize=3, L2gradient=True)

    edges_blurred = blur_gaussian(edges, merge_kernel_size, 0)
    _, edges = cv2.threshold(edges_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return edges

def mask_usable_clusters(pixels, clusters_image, target_colors, color_tolerance, min_area, max_hole_ratio, rect_fill_min, rect_fill_max):
    target_colors_arr = np.array(target_colors, dtype=np.float32).reshape(-1, 3)

    h, w, _ = clusters_image.shape
    clusters = clusters_image.reshape(-1, 3)
    unique_colors = np.unique(clusters, axis=0)

    result_mask = np.zeros((h, w), dtype=np.uint8)

    for color in unique_colors:
        color_mask = np.all(clusters_image == color.reshape(1, 1, 3), axis=2).astype(np.uint8) * 255

        num_labels, labels = cv2.connectedComponents(color_mask)

        for label in range(1, num_labels):
            region_mask = (labels == label).astype(np.uint8) * 255
            area = int(np.count_nonzero(region_mask))

            if area < min_area:
                continue

            color_f = color.astype(np.float32)
            dists = np.linalg.norm(target_colors_arr - color_f, axis=1)
            min_dist = float(np.min(dists))
            if min_dist <= color_tolerance:
                continue

            contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            filled = np.zeros_like(region_mask)
            cv2.drawContours(filled, contours, -1, 255, thickness=-1)

            filled_area = int(np.count_nonzero(filled))
            if filled_area == 0:
                continue

            hole_ratio = (filled_area - area) / float(filled_area)

            contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(contour)
            (w_rect, h_rect) = rect[1]
            rect_area = float(w_rect * h_rect) if w_rect > 0 and h_rect > 0 else 0.0
            rect_fill_ratio = 0.0 if rect_area <= 0 else area / rect_area

            used = (hole_ratio <= max_hole_ratio) and (rect_fill_min <= rect_fill_ratio <= rect_fill_max)

            if used:
                result_mask = cv2.bitwise_or(result_mask, region_mask)

    return result_mask

def overlay_masks_with_colors(pixels, masks, colors, overlay_transparency):
    h, w = pixels.shape[:2]
    overlayed = pixels.copy().astype(np.float32)

    for i in range(0, len(masks)):
        mask = masks[i]
        color = np.array(colors[i], dtype=np.float32)
        mask_b = mask > 0
        overlayed[mask_b] = (1.0 - overlay_transparency) * overlayed[mask_b] + overlay_transparency * color

    return np.clip(overlayed, 0, 255).astype(np.uint8)


sample_ids = [ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 ]
# sample_ids = [ 1, 2, 5, 6 ]
# sample_ids = [ 5 ]
def main():
    for sample_id in sample_ids:
        pixels = load_image(get_sample_path(sample_id))
        edge_mask = mask_edges(pixels, merge_kernel_size=21)

        # mask forest
        forest_blurred = blur_gaussian(pixels, 15, 15)
        forest_clusterized = clusterize_kmeans(forest_blurred, 4, 5)
        forest_mask = mask_closest_clusters(pixels, forest_clusterized, (48, 55, 25), noise_min=2.5, noise_max=3, secondary_color_tolerance=30)

        # display_images([ pixels, forest_clusterized, forest_mask ], [ "a", "b", "c" ])

        # clusterize everything else (fields)
        # NOTE: fields require slightly more work, cuz they're much more prone to blending with everything else
        fields_isolated = apply_mask_hide(pixels, forest_mask)
        fields_blurred = blur_gaussian(fields_isolated, 15, 15)
        fields_clusterized = clusterize_kmeans(fields_blurred, 5, 5)
        fields_clusterized2 = merge_clusters(fields_clusterized, color_tolerance=20)
        fields_edged = apply_mask_hide(fields_clusterized2, edge_mask)
        fields_mask = mask_usable_clusters(pixels, fields_edged, [ (195, 195, 195), (0, 0, 0) ], 60, 3000, 0.1, 0.45, 1)

        # display_images([ pixels, fields_clusterized2, fields_edged, fields_mask ], [ "a", "b", "c", "d" ])

        # output
        result = overlay_masks_with_colors(pixels, [ forest_mask, fields_mask ], [ (255, 255, 255), (0, 255, 0) ], 0.6)

        display_images([ pixels, result ], [ "original", "classified and overlayed" ])
        save_image("./out", get_output_name(sample_id), result)

main()
