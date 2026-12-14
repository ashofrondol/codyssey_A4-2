#!/bin/bash
# =============================================================================
# codyssey_A4-2 자동 시연: 한국어 정보 추출과 감성 분석
#
# OrbStack의 Ubuntu 24.04 LTS 머신에서 설치부터 실행까지 한 번에 한다.
# Mac 터미널에서 이 저장소 폴더 안에서:
#
#   bash scripts/orbstack_demo.sh          # 시연
#   bash scripts/orbstack_demo.sh --full   # 시연 + 나머지 실험까지 전체 재현 (오래 걸림)
#
# 하는 일
#   1) OrbStack에 Ubuntu 24.04 머신(이름 codyssey, MACHINE=이름 으로 바꿈)이 없으면 만든다
#   2) 이 폴더(git이 관리하는 파일)를 머신 안 ~/codyssey/codyssey_A4-2 로 복사한다. Mac 쪽 파일은 바꾸지 않는다
#   3) 머신 안에서 시스템 패키지(한글 글꼴 등), uv, Python 라이브러리(uv sync --locked)를 설치한다
#   4) 시연 단계를 차례로 실행하고, 끝나면 결과 폴더를 Finder로 연다
# Ubuntu에서 직접 실행하면 1·2를 건너뛰고 지금 폴더에서 3·4를 한다.
# 준비: https://orbstack.dev/download 에서 OrbStack 설치 후 앱을 한 번 실행 (Intel Mac은 Intel용)
# =============================================================================
set -euo pipefail

REPO="codyssey_A4-2"
MACHINE="${MACHINE:-codyssey}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVE_PORT=""
SERVE_PATH=""
RESULTS="logs"
MODE=demo
SERVE=0
INSIDE=0
for a in "$@"; do
  case "$a" in
    --full) MODE=full ;;
    --serve) SERVE=1 ;;
    --inside) INSIDE=1 ;;
    -h|--help) sed -n '3,/^# =====/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "알 수 없는 옵션: $a  (--help 참고)"; exit 2 ;;
  esac
done
if [ "$SERVE" = 1 ] && [ -z "$SERVE_PORT" ]; then
  echo "이 과제에는 --serve로 띄울 화면이 없습니다."; exit 2
fi

say() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

# -----------------------------------------------------------------------------
# 과제별 단계
# -----------------------------------------------------------------------------
demo_steps() {
  step 'NSMC와 감성사전 받기' 'uv run python main.py --prepare'
  step '문장 하나 분석' 'uv run python main.py --text '"'"'이 식당은 정말 맛있지 않았어요'"'"''
  step '개인정보가 섞인 문장' 'uv run python main.py --text '"'"'홍길동 고객님 010-1234-5678로 연락 주세요. 배송은 빨랐는데 포장이 엉망이에요'"'"''
  step '테스트' 'uv run pytest -q'
}

full_steps() {
  step '평가 전체 재현 (1~3분)' 'uv run python main.py --evaluate all'
  step '구조 그림' 'uv run python -m src.architecture'
  step '계보 그림' 'uv run python -m src.plot_lineage'
}

serve_app() {
  :
}

# -----------------------------------------------------------------------------
# 공통: 단계 실행
# -----------------------------------------------------------------------------
STEP_NO=0
step() {
  STEP_NO=$((STEP_NO + 1))
  say "$STEP_NO. $1"
  echo "\$ $2"
  local t0=$SECONDS
  if ! bash -c "$2"; then
    printf '\n\033[1;31m%s단계가 실패했습니다: %s\033[0m\n' "$STEP_NO" "$1"
    exit 1
  fi
  echo "(${STEP_NO}단계 $((SECONDS - t0))초)"
}

# -----------------------------------------------------------------------------
# 머신 안(또는 Ubuntu): 설치 → 시연
# -----------------------------------------------------------------------------
run_inside() {
  cd "$ROOT"
  export PATH="$HOME/.local/bin:$PATH"
  export UV_PYTHON_PREFERENCE=only-managed   # Python도 uv가 받은 것을 쓴다 (Ubuntu 기본 3.12와 섞지 않음)
  export MPLBACKEND=Agg                       # 창 없이 그림 파일만 만든다
  export PYTHONUNBUFFERED=1
  # Jupyter 접속 비밀번호(토큰). Mac에서 실행하면 Mac이 만들어 넘겨 주고, Ubuntu에서 직접 실행하면 여기서 만든다
  export JUPYTER_TOKEN="${JUPYTER_TOKEN:-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')}"

  say "설치 1/3: 시스템 패키지"
  if [ "$(uname -s)" = "Linux" ] && command -v apt-get >/dev/null 2>&1; then
    # fonts-nanum: 그림의 한글, libgl1·libglib2.0-0t64: OpenCV, libgomp1: 병렬 계산
    local need="" p
    for p in git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1; do
      dpkg -s "$p" >/dev/null 2>&1 || need="$need $p"
    done
    if [ -n "$need" ]; then
      echo "설치할 패키지:$need"
      sudo apt-get update -y
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $need
      fc-cache -f >/dev/null
      rm -rf "$HOME/.cache/matplotlib"
    else
      echo "이미 모두 설치됨"
    fi
  else
    echo "Ubuntu가 아니어서 건너뜀"
  fi

  say "설치 2/3: uv"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  uv --version

  say "설치 3/3: Python과 라이브러리 (uv.lock 그대로)"
  uv sync --locked

  demo_steps
  if [ "$MODE" = full ]; then full_steps; fi

  say "끝 ($STEP_NO단계). 결과가 있는 곳 (저장소 안):"
  local d
  for d in $RESULTS; do
    [ -e "$d" ] || continue
    echo "  $d/"
    ls -t "$d" 2>/dev/null | head -8 | sed 's/^/    /'
  done

  if [ "$SERVE" = 1 ]; then
    say "화면 띄우기 (끝내려면 Ctrl+C)"
    serve_app
  fi
}

# -----------------------------------------------------------------------------
# Mac: 머신 준비 → 복사 → 머신 안에서 이 스크립트를 다시 실행
# -----------------------------------------------------------------------------
run_on_mac() {
  local d
  for d in "$HOME/.orbstack/bin" /usr/local/bin /opt/homebrew/bin \
           /Applications/OrbStack.app/Contents/MacOS/bin "$HOME/Applications/OrbStack.app/Contents/MacOS/bin"; do
    if [ -x "$d/orb" ]; then PATH="$d:$PATH"; fi
  done
  if ! command -v orb >/dev/null 2>&1; then
    echo "OrbStack(orb 명령)을 찾지 못했습니다."
    echo "https://orbstack.dev/download 에서 OrbStack을 설치하고 앱을 한 번 실행한 뒤 다시 실행하세요."
    exit 1
  fi
  orb start >/dev/null 2>&1 || true
  JUPYTER_TOKEN="$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"

  if ! orb list 2>/dev/null | awk '{print $1}' | grep -qx "$MACHINE"; then
    say "Ubuntu 24.04 LTS 머신 '$MACHINE' 만들기 (처음 한 번, 1~2분)"
    orb create ubuntu:noble "$MACHINE"
  fi

  local lhome dest
  lhome="$(orb -m "$MACHINE" bash -c 'printf %s "$HOME"')"
  dest="$lhome/codyssey/$REPO"
  say "이 폴더를 머신 안 $dest 로 복사"
  orb -m "$MACHINE" mkdir -p "$dest"
  (
    cd "$ROOT"
    export COPYFILE_DISABLE=1   # macOS의 ._ 파일을 넣지 않는다
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      # git이 관리하는 파일 + 아직 커밋 안 한 새 파일 (data/, .venv 같은 무시 목록은 제외)
      git ls-files -z -co --exclude-standard | tar --null -T - -cf - 2>/dev/null || true
    else
      tar --exclude ./.venv --exclude ./.git --exclude ./data -cf - . 2>/dev/null || true
    fi
  ) | orb -m "$MACHINE" tar -xf - -C "$dest"

  if [ "$SERVE" = 1 ]; then
    # 서버가 뜰 시간을 두고 Mac 브라우저를 연다 (OrbStack이 머신의 포트를 Mac localhost로 연결)
    ( sleep 20; open "http://localhost:$SERVE_PORT$SERVE_PATH${SERVE_PATH:+$JUPYTER_TOKEN}" ) >/dev/null 2>&1 &
  fi

  say "머신 '$MACHINE' 안에서 설치와 시연 시작"
  local args=(--inside)
  [ "$MODE" = full ] && args+=(--full)
  [ "$SERVE" = 1 ] && args+=(--serve)
  orb -m "$MACHINE" env JUPYTER_TOKEN="$JUPYTER_TOKEN" bash "$dest/scripts/orbstack_demo.sh" "${args[@]}"

  local view="$HOME/OrbStack/$MACHINE$dest"
  say "끝. Mac에서 결과 보기: $view"
  echo "머신에 들어가 직접 실행하려면:  orb -m $MACHINE   다음  cd ~/codyssey/$REPO"
  [ -d "$view" ] && open "$view" || true
}

if [ "$(uname -s)" = "Darwin" ] && [ "$INSIDE" = 0 ]; then
  run_on_mac
else
  run_inside
fi
