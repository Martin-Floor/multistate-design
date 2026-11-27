# Filter by distances
dynamic_distances = distances.copy()
while True:
    # apply the filters to the dataframe
    max_restrictive = 0
    filtered_dist_data = data.copy()
    for col in data.columns:
        if col.startswith('distance_'):
            prev_len = len(filtered_dist_data)
            # Filter by threshold for the specific distance
            filtered_dist_data = filtered_dist_data[filtered_dist_data[col] < dynamic_distances[col]]
            post_len = len(filtered_dist_data)
            # Look for the most restrictive column
            if (prev_len - post_len) >= max_restrictive:
                max_restrictive = prev_len - post_len
                dist_restrictive = col
    if to_keep < len(filtered_dist_data):
        break
    dynamic_distances[dist_restrictive] += filter_incr