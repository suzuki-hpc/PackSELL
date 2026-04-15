RESULT_DIR=f3r
mkdir -p "$RESULT_DIR"

MATRIX_DIR="../matrix"
MATRIX_LIST="../matrix/functional.txt"
REP="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --matrix_dir)
      MATRIX_DIR="$2"; shift 2 ;;
    --matrix_list)
      MATRIX_LIST="$2"; shift 2 ;;
    --repetition)
      REP="$2"; shift 2 ;;
    *)
      echo "unknown arg: $1"; exit 1 ;;
  esac
done

nmat=$(wc -l < "$MATRIX_LIST" | xargs)
total=$((nmat * 4))
echo "${MATRIX_LIST}: ${nmat} matrices, 4 tests per matrix"
count=0
while read -r name param rest; do
  RESULT_FILE="${RESULT_DIR}/${name}.csv"
  > $RESULT_FILE
  echo "matrix,sigma,D1,D2,tol,alpha,method,_iter,implres,explres,num_rep,elapsed,host,device" >> $RESULT_FILE
  ((count++))
  echo -ne "\r\033[KSolving: ${name} ($count/$total)"
  ./bin/f3r64.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} 0 0 ${REP} >> $RESULT_FILE
   ((count++))
  echo -ne "\r\033[KSolving: ${name} ($count/$total)"
  ./bin/f3r16.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} 0 0 ${REP} >> $RESULT_FILE
   ((count++))
  echo -ne "\r\033[KSolving: ${name} ($count/$total)"
  ./bin/f3rpack.out ${MATRIX_DIR}/${name}.mtx 0.1 ${param} 0 0 ${REP} >> $RESULT_FILE
   ((count++))
  echo -ne "\r\033[KSolving: ${name} ($count/$total)"
  ./bin/gmres.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} ${REP} >> $RESULT_FILE
done < $MATRIX_LIST
echo ""