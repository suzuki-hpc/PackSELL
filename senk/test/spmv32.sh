RESULT_DIR=spmv32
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
  total=$((nmat * 18))
  echo "${MATRIX_LIST}: ${nmat} matrices, 18 tests per matrix"
else
  total=$((nmat * 7))
  echo "${MATRIX_LIST}: ${nmat} matrices, 7 tests per matrix"
fi
count=0
while read -r name rest; do
  RESULT_FILE="${RESULT_DIR}/${name}.csv"
  > $RESULT_FILE
  echo "matrix,nrows,ncols,nnzs,actnnzs,method,sigma,D,elapsed,flops,error,host,device" >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/cusell32.out     ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/cusell1632.out   ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
  ./bin/cusellbf1632.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} >> $RESULT_FILE
  if [ ${FULL} = "true" ]; then
    for i in {1..15}; do
      ((count++))
      echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
      ./bin/pack32.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} $i >> $RESULT_FILE
    done
  else
    for i in 1 7 12 15; do
      ((count++))
      echo -ne "\r\033[KProcessing: ${name} ($count/$total)"
      ./bin/pack32.out ${MATRIX_DIR}/${name}.mtx ${WARMUP} ${ITER} $i >> $RESULT_FILE
    done
  fi
done < $MATRIX_LIST
echo ""