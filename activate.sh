 #!/usr/bin bash
if command -v apptainer > /dev/null 2>&1; then
  apptainer shell \
    --containall --cleanenv --nv \
    --bind ./:/working \
    --pwd /working ${@} ./env.sif
elif command -v singularity > /dev/null 2>&1; then
  singularity shell \
    --containall --cleanenv --nv \
    --bind ./:/working \
    --pwd /working ${@:1} ./env.sif
else
  echo "neither apptainer nor singularity found"
fi