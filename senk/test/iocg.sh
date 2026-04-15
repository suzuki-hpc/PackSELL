RESULT_DIR=iocg
mkdir -p "$RESULT_DIR"

MATRIX_DIR="../matrix"
MATRIX_LIST="../matrix/functional.txt"
REP="1"
LOG="0" # 0: false, 1: true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --matrix_dir)
      MATRIX_DIR="$2"; shift 2 ;;
    --matrix_list)
      MATRIX_LIST="$2"; shift 2 ;;
    --repetition)
      REP="$2"; shift 2 ;;
    --logging)
      LOG="$2"; shift 2 ;;
    *)
      echo "unknown arg: $1"; exit 1 ;;
  esac
done

nmat=$(wc -l < "$MATRIX_LIST" | xargs)
total=$((nmat * 13))
echo "${MATRIX_LIST}: ${nmat} matrices, 13 tests per matrix"
count=0
while read -r name param b20 b50 b80 rest; do
  if [[ -z "$b80" ]]; then
    continue
  fi
  RESULT_FILE="${RESULT_DIR}/${name}.csv"
  > $RESULT_FILE
  echo "matrix,sigma,D,tol,alpha,method,inner,outer,implres,explres,num_rep,elapsed,host,device" >> $RESULT_FILE
  declare -A bmap=([20]=$b20 [50]=$b50 [80]=$b80)
  ((count++))
  echo -ne "\r\033[KSolving: ${name} ($count/$total)"
  ./bin/cg.out ${MATRIX_DIR}/${name}.mtx 0.1 ${param} 0 0 ${REP} ${LOG} >> $RESULT_FILE
  for m in 20 50 80; do
    b=${bmap[$m]}
    ((count++))
    echo -ne "\r\033[KSolving: ${name} ($count/$total)"
    ./bin/iocg64.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} ${m} 0 ${REP} ${LOG} >> $RESULT_FILE
    ((count++))
    echo -ne "\r\033[KSolving: ${name} ($count/$total)"
    ./bin/iocg32.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} ${m} 0 ${REP} ${LOG} >> $RESULT_FILE
    ((count++))
    echo -ne "\r\033[KSolving: ${name} ($count/$total)"
    ./bin/iocg16.out   ${MATRIX_DIR}/${name}.mtx 0.1 ${param} ${m} 0 ${REP} ${LOG} >> $RESULT_FILE
    ((count++))
    echo -ne "\r\033[KSolving: ${name} ($count/$total)"
    ./bin/iocge8my.out ${MATRIX_DIR}/${name}.mtx 0.1 ${param} ${m} ${b} ${REP} ${LOG} >> $RESULT_FILE
  done
done < $MATRIX_LIST
echo ""