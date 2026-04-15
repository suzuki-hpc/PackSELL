RESULT_DIR=spmv16
mkdir -p "$RESULT_DIR"

MATRIX_DIR="../matrix"
MATRIX_LIST="../matrix/functional.txt"
WARMUP="50"
ITER="500"
FULL="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --matrix_dir)
      MATRIX_DIR="$2"; shift 2 ;;
    --matrix_list)
      MATRIX_LIST="$2"; shift 2 ;;
    --num_warmups)
      WARMUP="$2"; shift 2 ;;
    --num_iters)
      ITER="$2"; shift 2 ;;
    --full)
      FULL="$2"; shift 2 ;;
    *)
      echo "unknown arg: $1"; exit 1 ;;
  esac
done

nmat=$(wc -l < "$MATRIX_LIST" | xargs)
if [ ${FULL} = "true" ]; then
  total=$((nmat * 6))
  echo "${MATRIX_LIST}: ${nmat} matrices, 6 tests per matrix"
else
  total=$((nmat * 3))
  echo "${MATRIX_LIST}: ${nmat} matrices, 3 tests per matrix"
fi
count=0
while read -r name rest; do
  RESULT_FILE="${RESULT_DIR}/${name}.csv"
  > $RESULT_FILE
  echo "matrix,nrows,ncols,nnzs,actnnzs,method,sigma,D,elapsed,flops,error,host,device" >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/cucsr16.out  ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/cusell16.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/pack16.out   ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} 0 >> $RESULT_FILE
  if [ ${FULL} = "true" ]; then
    ((count++))
    echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
    ./bin/cucoo16.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
    ((count++))
    echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
    ./bin/cubsr2-16.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
    ((count++))
    echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
    ./bin/cubsr4-16.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  fi
done < $MATRIX_LIST
echo ""