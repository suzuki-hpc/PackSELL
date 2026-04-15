import sys
import os
import ssgetpy
import subprocess

colbounds=(2**16-1, None)
exclude = ["MOLIERE_2016", "GAP-urand", "GAP-kron"]

matrices = ssgetpy.search(
  dtype="real", limit=2000, colbounds=colbounds)

def get_dataset():
  if len(sys.argv) == 1:
    return None
  else:
    dataset = []
    with open(sys.argv[1], mode="r") as f:
      for line in f:
        dataset.append(line.split()[0])
    return dataset
dataset = get_dataset()

exist = [f[:-4] for f in os.listdir(".") if f.endswith(".mtx")]

print(dataset)
print(exist)

def download(name, group):
  subprocess.run(f"curl -o {name}.tar.gz http://sparse-files.engr.tamu.edu/MM/{group}/{name}.tar.gz", shell=True)
  subprocess.run(f"tar -zxvf {name}.tar.gz", shell=True)
  subprocess.run(f"rm {name}.tar.gz", shell=True)
  subprocess.run(f"mv {name}/{name}.mtx ./", shell=True)
  subprocess.run(f"rm -r {name}", shell=True)

for matrix in matrices:
  if matrix.name in exclude:
    continue
  if matrix.name in exist:
    continue
  if dataset:
    if matrix.name in dataset:
      # matrix.download(format="MM", destpath="./") # sometimes slow
      download(matrix.name, matrix.group)
  else:
    # matrix.download(format="MM", destpath="./")
    download(matrix.name, matrix.group)
