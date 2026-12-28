# 이 과제를 실행할 준비를 한 번에 한다. 저장소 맨 위 폴더에서 실행한다.
#
#   source ./setup.sh        uv와 Python을 준비하고 라이브러리를 설치한다
#   source ./setup.sh off    uv.sh가 잠시 끈 python·pip 별칭(alias)을 되돌린다
#
# 하는 일
#   1) https://github.com/Rara-rookie/CabinMacSetupFile 을 ~/.cache/codyssey 에 클론한다 (처음 한 번)
#   2) 그 안의 uv.sh 를 불러와 uv 를 활성화한다 (uv 가 없으면 관리자 권한 없이 ~/.local/bin 에 설치)
#   3) uv sync --locked 로 uv.lock 에 적힌 버전 그대로 .venv 를 만든다
# 터미널 설정(PATH)을 바꾸므로 bash setup.sh 가 아니라 source 로 실행한다. zsh 와 bash 에서 동작한다.

_codyssey_setup() {
    local url=https://github.com/Rara-rookie/CabinMacSetupFile.git
    # 내용을 확인한 커밋으로 고정한다. 새 버전을 쓰려면 내용을 읽어 본 뒤 이 값을 바꾼다.
    local ref=c6492a7386d4e5a21bd65167bf0d0dcb1d90b333
    local dir="$HOME/.cache/codyssey/CabinMacSetupFile"

    if [ "${1:-}" = off ]; then
        [ ! -f "$dir/uv.sh" ] || . "$dir/uv.sh" off
        return 0
    fi
    if [ -n "${1:-}" ]; then
        echo '사용법: source ./setup.sh [off]' >&2
        return 2
    fi
    if [ ! -f ./setup.sh ] || [ ! -f ./uv.lock ]; then
        echo '저장소 맨 위 폴더에서 source ./setup.sh 로 실행하세요.' >&2
        return 1
    fi

    if [ ! -d "$dir/.git" ]; then
        mkdir -p "${dir%/*}" && git clone -q "$url" "$dir"
    fi
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$ref" ]; then
        git -C "$dir" checkout -q --detach "$ref" 2>/dev/null ||
            { git -C "$dir" fetch -q origin && git -C "$dir" checkout -q --detach "$ref"; }
    fi
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$ref" ]; then
        . "$dir/uv.sh" || return 1
    elif command -v uv >/dev/null 2>&1; then
        echo '설정 스크립트를 받지 못해, 이미 설치된 uv로 계속합니다.' >&2
    else
        echo '설정 스크립트를 받지 못했습니다. 인터넷 연결을 확인하고 다시 실행하세요.' >&2
        return 1
    fi

    uv sync --locked || return 1
    echo '준비가 끝났습니다. README의 명령을 uv run python ... 으로 실행하세요.'
}

if { [ -n "${ZSH_VERSION:-}" ] && [ "${ZSH_EVAL_CONTEXT%:file}" = "$ZSH_EVAL_CONTEXT" ]; } ||
   { [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE:-}" = "$0" ]; }; then
    echo '현재 터미널에서 source ./setup.sh 로 실행하세요.' >&2
    exit 2
fi
if _codyssey_setup "$@"; then
    unset -f _codyssey_setup
else
    unset -f _codyssey_setup
    return 1
fi
