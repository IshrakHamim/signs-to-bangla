"""Static checks on docker-compose.yml: healthchecks, start order, LLM wiring, baked-in models."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def test_every_service_has_a_healthcheck():
    for name, svc in COMPOSE["services"].items():
        assert svc.get("healthcheck", {}).get("test"), name


def test_start_order_waits_for_health():
    assert COMPOSE["services"]["api"]["depends_on"]["tts"]["condition"] == "service_healthy"
    assert COMPOSE["services"]["web"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_llm_declared_and_wired_into_api():
    assert COMPOSE["models"]["llm"]["model"] == CFG["llm"]["model"]
    wiring = COMPOSE["services"]["api"]["models"]["llm"]
    assert wiring == {"endpoint_var": "LLM_URL", "model_var": "LLM_MODEL"}


def test_only_web_and_mlflow_published():
    assert COMPOSE["services"]["web"]["ports"] == [f"{CFG['ports']['web']}:80"]
    assert COMPOSE["services"]["mlflow"]["ports"] == [f"{CFG['ports']['mlflow']}:5000"]
    assert "ports" not in COMPOSE["services"]["api"] and "ports" not in COMPOSE["services"]["tts"]


def test_dockerfiles_bake_models():
    assert "COPY models/champion" in (ROOT / "api/Dockerfile").read_text()
    assert "snapshot_download('facebook/mms-tts-ben'" in (ROOT / "tts/Dockerfile").read_text()
    assert "default.conf.template" in (ROOT / "web/Dockerfile").read_text()
