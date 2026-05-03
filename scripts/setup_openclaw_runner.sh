#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a machine for running generated OpenClaw teacher trajectories.
#
# The script is intentionally environment-variable driven because runner
# machines may use different OpenClaw packages, Docker images, and workspace
# mount policies.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

RUNNER_ROOT="${RUNNER_ROOT:-$HOME/agent_distill_runner}"
OPENCLAW_STATE_DIR="${OPENCLAW_STATE_DIR:-$RUNNER_ROOT/openclaw_state}"
WORKSPACE_MOUNT="${WORKSPACE_MOUNT:-/tmp_workspace}"
ENV_FILE="${ENV_FILE:-$RUNNER_ROOT/runner.env}"

INSTALL_UV="${INSTALL_UV:-1}"
RUN_UV_SYNC="${RUN_UV_SYNC:-1}"
INSTALL_DOCKER="${INSTALL_DOCKER:-0}"
ADD_USER_TO_DOCKER_GROUP="${ADD_USER_TO_DOCKER_GROUP:-0}"
INSTALL_NODE="${INSTALL_NODE:-0}"
INSTALL_OPENCLAW="${INSTALL_OPENCLAW:-1}"
CREATE_TMP_WORKSPACE="${CREATE_TMP_WORKSPACE:-0}"
RUN_SMOKE_TEST="${RUN_SMOKE_TEST:-1}"
ALLOW_WORKSPACE_REPLACE="${ALLOW_WORKSPACE_REPLACE:-0}"

OPENCLAW_PACKAGE="${OPENCLAW_PACKAGE:-openclaw}"
OPENCLAW_INSTALL_CMD="${OPENCLAW_INSTALL_CMD:-npm install -g ${OPENCLAW_PACKAGE}}"
OPENCLAW_BIN="${OPENCLAW_BIN:-}"
OPENCLAW_PROFILE="${OPENCLAW_PROFILE:-}"
OPENCLAW_THINKING="${OPENCLAW_THINKING:-}"
OPENCLAW_CONFIG_PATH="${OPENCLAW_CONFIG_PATH:-}"

DOCKER_IMAGE="${DOCKER_IMAGE:-}"
DOCKER_IMAGE_TAR="${DOCKER_IMAGE_TAR:-}"

log() {
  printf '[setup-openclaw-runner] %s\n' "$*"
}

warn() {
  printf '[setup-openclaw-runner] WARNING: %s\n' "$*" >&2
}

die() {
  printf '[setup-openclaw-runner] ERROR: %s\n' "$*" >&2
  exit 1
}

have() {
  command -v "$1" >/dev/null 2>&1
}

need_sudo() {
  if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    "$@"
  elif have sudo; then
    sudo "$@"
  else
    die "command requires root privileges and sudo is not available: $*"
  fi
}

install_uv() {
  if have uv; then
    log "uv found: $(command -v uv)"
    return
  fi
  [[ "$INSTALL_UV" == "1" ]] || die "uv is missing. Set INSTALL_UV=1 or install uv manually."
  have curl || die "curl is required to install uv"
  log "installing uv with astral installer"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  have uv || die "uv install completed but uv is still not on PATH"
}

install_docker_ubuntu() {
  log "installing Docker via apt"
  need_sudo apt-get update
  need_sudo apt-get install -y docker.io docker-compose-plugin
}

ensure_docker() {
  if have docker; then
    log "docker found: $(command -v docker)"
  elif [[ "$INSTALL_DOCKER" == "1" ]]; then
    if [[ -f /etc/os-release ]] && grep -qiE 'ubuntu|debian' /etc/os-release; then
      install_docker_ubuntu
    else
      die "Docker is missing and automatic install is only implemented for Debian/Ubuntu"
    fi
  else
    warn "docker is missing. Set INSTALL_DOCKER=1 on Debian/Ubuntu, or install Docker manually."
  fi

  if have docker && ! docker ps >/dev/null 2>&1; then
    warn "docker command exists but current user cannot access the daemon"
    if [[ "$ADD_USER_TO_DOCKER_GROUP" == "1" ]]; then
      need_sudo usermod -aG docker "$USER"
      warn "added $USER to docker group; log out and back in before running Docker without sudo"
    fi
  fi
}

ensure_node() {
  if have npm; then
    log "npm found: $(command -v npm)"
    return
  fi
  [[ "$INSTALL_NODE" == "1" ]] || die "npm is missing. Install Node.js/npm or set INSTALL_NODE=1 on Debian/Ubuntu."
  if [[ -f /etc/os-release ]] && grep -qiE 'ubuntu|debian' /etc/os-release; then
    log "installing nodejs/npm via apt"
    need_sudo apt-get update
    need_sudo apt-get install -y nodejs npm
  else
    die "automatic Node.js install is only implemented for Debian/Ubuntu"
  fi
}

ensure_openclaw() {
  if [[ -n "$OPENCLAW_BIN" ]]; then
    [[ -x "$OPENCLAW_BIN" ]] || die "OPENCLAW_BIN is set but not executable: $OPENCLAW_BIN"
    log "using OPENCLAW_BIN=$OPENCLAW_BIN"
    return
  fi

  if have openclaw; then
    OPENCLAW_BIN="$(command -v openclaw)"
    log "openclaw found: $OPENCLAW_BIN"
    return
  fi

  [[ "$INSTALL_OPENCLAW" == "1" ]] || die "openclaw is missing. Set OPENCLAW_BIN or INSTALL_OPENCLAW=1."
  ensure_node
  log "installing OpenClaw with: $OPENCLAW_INSTALL_CMD"
  bash -lc "$OPENCLAW_INSTALL_CMD"
  have openclaw || die "OpenClaw install completed but openclaw is still not on PATH"
  OPENCLAW_BIN="$(command -v openclaw)"
}

prepare_dirs() {
  mkdir -p "$RUNNER_ROOT" "$OPENCLAW_STATE_DIR"

  if [[ "$WORKSPACE_MOUNT" == "/tmp_workspace" ]]; then
    if [[ -e "$WORKSPACE_MOUNT" ]]; then
      log "workspace mount exists: $WORKSPACE_MOUNT"
      if [[ "$ALLOW_WORKSPACE_REPLACE" != "1" ]]; then
        warn "$WORKSPACE_MOUNT already exists. The teacher runner will refuse to replace it unless ALLOW_WORKSPACE_REPLACE=1."
      fi
    elif [[ "$CREATE_TMP_WORKSPACE" == "1" ]]; then
      log "creating /tmp_workspace"
      need_sudo mkdir -p "$WORKSPACE_MOUNT"
      need_sudo chown "$(id -u):$(id -g)" "$WORKSPACE_MOUNT"
      ALLOW_WORKSPACE_REPLACE=1
      warn "created /tmp_workspace and enabled ALLOW_WORKSPACE_REPLACE=1. The teacher runner still needs permission to rename this path."
    else
      warn "/tmp_workspace does not exist. The runner creates a symlink there per task, so the process must be allowed to create it."
      warn "The most reliable setup is running the teacher runner inside an isolated Docker container as root."
    fi
  else
    mkdir -p "$(dirname "$WORKSPACE_MOUNT")"
    if [[ -e "$WORKSPACE_MOUNT" ]]; then
      log "workspace mount exists: $WORKSPACE_MOUNT"
    else
      log "workspace mount will be created by the teacher runner: $WORKSPACE_MOUNT"
    fi
    warn "generated tasks usually mention /tmp_workspace; non-default WORKSPACE_MOUNT only works if prompts/configs use the same path."
  fi
}

prepare_docker_image() {
  if [[ -n "$DOCKER_IMAGE_TAR" ]]; then
    have docker || die "DOCKER_IMAGE_TAR is set but docker is not installed"
    [[ -f "$DOCKER_IMAGE_TAR" ]] || die "DOCKER_IMAGE_TAR does not exist: $DOCKER_IMAGE_TAR"
    log "loading Docker image tar: $DOCKER_IMAGE_TAR"
    docker load -i "$DOCKER_IMAGE_TAR"
  fi

  if [[ -n "$DOCKER_IMAGE" ]]; then
    have docker || die "DOCKER_IMAGE is set but docker is not installed"
    log "pulling Docker image: $DOCKER_IMAGE"
    docker pull "$DOCKER_IMAGE"
  fi
  return 0
}

sync_project() {
  [[ "$RUN_UV_SYNC" == "1" ]] || return 0
  [[ -f "$PROJECT_ROOT/pyproject.toml" ]] || die "pyproject.toml not found under PROJECT_ROOT=$PROJECT_ROOT"
  log "syncing Python environment with uv"
  (cd "$PROJECT_ROOT" && uv sync --dev)
}

write_env_file() {
  mkdir -p "$(dirname "$ENV_FILE")"
  cat >"$ENV_FILE" <<EOF
# Generated by scripts/setup_openclaw_runner.sh
export AGENT_DISTILL_OPENCLAW_BIN="$OPENCLAW_BIN"
export AGENT_DISTILL_OPENCLAW_STATE_DIR="$OPENCLAW_STATE_DIR"
export AGENT_DISTILL_WORKSPACE_MOUNT="$WORKSPACE_MOUNT"
export AGENT_DISTILL_ALLOW_WORKSPACE_REPLACE="$ALLOW_WORKSPACE_REPLACE"
EOF

  if [[ -n "$OPENCLAW_PROFILE" ]]; then
    printf 'export AGENT_DISTILL_OPENCLAW_PROFILE=%q\n' "$OPENCLAW_PROFILE" >>"$ENV_FILE"
  fi
  if [[ -n "$OPENCLAW_THINKING" ]]; then
    printf 'export AGENT_DISTILL_OPENCLAW_THINKING=%q\n' "$OPENCLAW_THINKING" >>"$ENV_FILE"
  fi
  if [[ -n "$OPENCLAW_CONFIG_PATH" ]]; then
    printf 'export AGENT_DISTILL_OPENCLAW_CONFIG_PATH=%q\n' "$OPENCLAW_CONFIG_PATH" >>"$ENV_FILE"
  fi

  log "wrote runner env: $ENV_FILE"
}

smoke_test() {
  [[ "$RUN_SMOKE_TEST" == "1" ]] || return 0
  log "running smoke checks"
  "$OPENCLAW_BIN" --version || "$OPENCLAW_BIN" --help >/dev/null
  if have docker; then
    docker version >/dev/null 2>&1 || warn "docker daemon is not accessible yet"
  fi
  (cd "$PROJECT_ROOT" && uv run python scripts/run_teacher.py --help >/dev/null)
}

main() {
  log "project root: $PROJECT_ROOT"
  log "runner root: $RUNNER_ROOT"
  install_uv
  ensure_docker
  ensure_openclaw
  prepare_dirs
  prepare_docker_image
  sync_project
  write_env_file
  smoke_test

  cat <<EOF

Runner setup complete.

Use this on the runner machine:

  source "$ENV_FILE"
  GENERATED_ROOT=data/generated_tasks_rewrite_demo \\
  TEACHER_RUNS_ROOT=data/teacher_runs_openclaw \\
  TEACHER_RECORDS=data/normalized/teacher_runs_openclaw.jsonl \\
  bash scripts/pipeline/real_openclaw_teacher.sh

Useful install knobs:

  INSTALL_DOCKER=1              install Docker on Debian/Ubuntu
  ADD_USER_TO_DOCKER_GROUP=1    add current user to docker group
  INSTALL_NODE=1                install nodejs/npm on Debian/Ubuntu
  OPENCLAW_INSTALL_CMD='...'    override OpenClaw npm install command
  DOCKER_IMAGE='name:tag'       pull a trajectory runtime image
  DOCKER_IMAGE_TAR=/path/img.tar load an offline Docker image
  ALLOW_WORKSPACE_REPLACE=1     let the runner replace an existing workspace mount
  CREATE_TMP_WORKSPACE=1        create /tmp_workspace with sudo and enable replacement

EOF
}

main "$@"
