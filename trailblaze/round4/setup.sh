#!/bin/bash
S=<scratch>/layers
cd /home/peter/wam2layers/claude_fork/WAM2layers
while IFS='|' read -r name bounds; do
  mkdir -p $S/$name
  sed -e "s|^preprocessed_data_folder:.*|preprocessed_data_folder: $S/$name/prep|" -e "s|^output_folder:.*|output_folder: $S/$name/out|" config-eiffel-local.yaml > $S/$name/config.yaml
  echo "layer_boundaries: $bounds" >> $S/$name/config.yaml
done <<'LIST'
even3|[0.667, 0.333]
moist3|[0.907, 0.769]
even5|[0.8, 0.6, 0.4, 0.2]
moist5|[0.948, 0.886, 0.804, 0.682]
even10|[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
moist10|[0.975, 0.948, 0.918, 0.886, 0.847, 0.804, 0.751, 0.682, 0.581]
level22|[0.9976, 0.995, 0.9921, 0.989, 0.9857, 0.982, 0.978, 0.9711, 0.9576, 0.9417, 0.9218, 0.8806, 0.8145, 0.7305, 0.6331, 0.5318, 0.4376, 0.325, 0.1767, 0.0623, 0.0152]
LIST
