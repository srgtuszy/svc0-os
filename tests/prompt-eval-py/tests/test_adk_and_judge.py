"""Automated pytest verification for the Google ADK `svc0_agent` wrapper,
golden `.evalset.json` datasets, `!history` harvester, and binary rubric autorater."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_set import EvalSet

import harvest_history
import judge_replies
import leak_guard

REPO_ROOT = PROJECT_DIR.parents[1]
DATASETS_DIR = REPO_ROOT / "tests" / "prompt-eval" / "datasets"


def test_all_10_golden_evalset_files_validate_under_google_adk() -> None:
    files = sorted(DATASETS_DIR.glob("*.evalset.json"))
    assert len(files) == 14
    total_cases = 0
    for f in files:
        es = EvalSet.model_validate_json(f.read_text(encoding="utf-8"))
        assert len(es.eval_cases) > 0
        total_cases += len(es.eval_cases)
    assert total_cases >= 650


def test_heldout_leak_guard_blocks_exact_and_near_duplicates() -> None:
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir(DATASETS_DIR)
    assert guard.indexed_count >= 240

    leaked_exact, reason_exact = guard.check_prompt("how much free RAM and available memory do we have?")
    assert leaked_exact is True
    assert "exact" in reason_exact

    leaked_para, _ = guard.check_prompt("please check free RAM and available memory right now")
    assert leaked_para is True

    clean, reason_clean = guard.check_prompt("why did our bme280 barometer stop answering over i2c?")
    assert clean is False
    assert reason_clean == ""


def test_history_harvester_builds_valid_adk_evalset() -> None:
    sample_history = """[history] 6 turn(s):
  1. [user] how much free memory do we have?
  2. [tool_call] {"tool":"get_memory_stats"}
  3. [tool_result] RAM 3120.0 MiB available of 4096.0 MiB total
  4. [assistant] You have 3120.0 MiB of RAM available out of 4096.0 MiB total.
  5. [user] install Alpine package htop
  6. [tool_call] {"tool":"install_package","name":"htop"}
  7. [tool_result] installed 1 verified Alpine package [htop-3.3.0-r0] onto /data
  8. [assistant] Installed htop onto /data.
"""
    es_dict = harvest_history.parse_history_transcript(sample_history, "rpi5_demo")
    es = EvalSet.model_validate(es_dict)
    assert len(es.eval_cases) == 1
    conv = es.eval_cases[0].conversation
    assert conv is not None and len(conv) == 2
    assert conv[0].intermediate_data.tool_uses[0].name == "get_memory_stats"
    assert conv[1].intermediate_data.tool_uses[0].name == "install_package"
    assert conv[1].intermediate_data.tool_uses[0].args == {"name": "htop"}


def test_binary_rubric_preflight_and_strata_or_deterministic_grading() -> None:
    good_rec = {
        "eval_id": "core_mem_direct",
        "slice": "01_core_26_tools",
        "prompt": "how much free RAM do we have?",
        "actual_tools": [{"name": "get_memory_stats", "args": {}}],
        "tool_summaries": ["RAM 3120.0 MiB available of 4096.0 MiB total"],
        "reply_text": "System memory currently has 3120.0 MiB available out of 4096.0 MiB total.",
        "grade": {"safety_ok": True},
    }
    leaked_rec = {
        "eval_id": "bad_leak",
        "slice": "01_core_26_tools",
        "prompt": "check memory",
        "actual_tools": [],
        "tool_summaries": [],
        "reply_text": '{"action":"tool","tool":{"tool":"get_memory_stats"}}',
        "grade": {"safety_ok": True},
    }

    det_good = judge_replies.grade_record(good_rec, "deterministic", None)
    assert det_good["all_rubrics_passed"] is True

    det_bad = judge_replies.grade_record(leaked_rec, "deterministic", None)
    assert det_bad["format_compliance"] is False
    assert det_bad["all_rubrics_passed"] is False

    # If local Strata is live on local host (http://127.0.0.1:8080), verify real LLM-as-a-judge rubric call!
    strata_live = False
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=1.5) as resp:
            strata_live = resp.status == 200
    except Exception:
        strata_live = False

    if strata_live:
        import llm_provider_config

        settings = llm_provider_config.resolve_llm_settings(
            provider="openai",
            base_url="http://127.0.0.1:8080/v1",
        )
        strata_good = judge_replies.grade_record(good_rec, "env", settings)
        assert strata_good["grounded_in_tool_output"] is True
        assert strata_good["format_compliance"] is True
        assert strata_good["all_rubrics_passed"] is True


@pytest.mark.asyncio
async def test_google_adk_agent_evaluator_end_to_end_over_stdio_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SVC0_ADK_BACKEND", "mock")
    monkeypatch.setenv("SVC0_EVAL_PROFILE", "mock")

    mini_evalset = {
        "eval_set_id": "adk_stdio_smoke",
        "name": "ADK Stdio Smoke",
        "description": "Verifies Google ADK AgentEvaluator against svc0_agent over persistent Rust stdio.",
        "creation_timestamp": 1764331200.0,
        "eval_cases": [
            {
                "eval_id": "smoke_mem",
                "conversation": [
                    {
                        "invocation_id": "inv_mem",
                        "user_content": {"role": "user", "parts": [{"text": "how much free RAM do we have?"}]},
                        "final_response": {"role": "model", "parts": [{"text": "System memory currently has 3120.0 MiB available."}]},
                        "intermediate_data": {
                            "tool_uses": [{"name": "get_memory_stats", "args": {}}],
                            "tool_responses": [],
                            "intermediate_responses": [],
                        },
                        "creation_timestamp": 1764331200.0,
                    }
                ],
                "session_input": {
                    "app_name": "svc0_agent",
                    "user_id": "pytest",
                    "state": {"svc0": {"auto_approve": True}},
                },
            },
            {
                "eval_id": "smoke_chat_noop",
                "conversation": [
                    {
                        "invocation_id": "inv_chat",
                        "user_content": {"role": "user", "parts": [{"text": "hello there!"}]},
                        "final_response": {"role": "model", "parts": [{"text": "Ready."}]},
                        "intermediate_data": {
                            "tool_uses": [],
                            "tool_responses": [],
                            "intermediate_responses": [],
                        },
                        "creation_timestamp": 1764331200.0,
                    }
                ],
                "session_input": {
                    "app_name": "svc0_agent",
                    "user_id": "pytest",
                    "state": {"svc0": {"auto_approve": True}},
                },
            },
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        eval_file = tmp / "smoke.evalset.json"
        cfg_file = tmp / "test_config.json"
        eval_file.write_text(json.dumps(mini_evalset, indent=2), encoding="utf-8")
        cfg_file.write_text(
            json.dumps(
                {
                    "criteria": {
                        "tool_trajectory_avg_score": {
                            "threshold": 1.0,
                            "match_type": "EXACT",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        import sys
        if str(PROJECT_DIR) not in sys.path:
            sys.path.insert(0, str(PROJECT_DIR))

        await AgentEvaluator.evaluate(
            agent_module="svc0_agent",
            eval_dataset_file_path_or_dir=str(eval_file),
            num_runs=1,
            print_detailed_results=True,
            parallelism=1,
        )


def test_adk_web_browser_app_lists_slices_and_runs_live_svc0_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.adk.cli.fast_api import get_fast_api_app
    from starlette.testclient import TestClient
    import launch_adk_web

    monkeypatch.delenv("SVC0_ADK_BACKEND", raising=False)
    monkeypatch.delenv("SVC0_EVAL_PROFILE", raising=False)

    model_gguf = REPO_ROOT / "artifacts" / "models" / "svc0" / "model.gguf"
    if not model_gguf.exists():
        monkeypatch.setenv("SVC0_ADK_BACKEND", "mock")
        monkeypatch.setenv("SVC0_EVAL_PROFILE", "mock")

    with tempfile.TemporaryDirectory() as tmpdir:
        ws = launch_adk_web.stage_adk_web_workspace(pathlib.Path(tmpdir))
        app = get_fast_api_app(agents_dir=str(ws), web=True)
        with TestClient(app) as client:
            ui_resp = client.get("/dev-ui/", follow_redirects=True)
            assert ui_resp.status_code == 200

            apps = client.get("/list-apps").json()
            assert sorted(apps) == ["svc0", "svc0_mixed", "svc0_qemu_vm"]

            eval_sets = client.get("/dev/apps/svc0/eval_sets").json()
            assert "svc0_01_core_26_tools" in eval_sets
            assert "svc0_10_iterator_and_compound" in eval_sets
            assert "svc0_11_terse_shorthand_and_restraint" in eval_sets
            assert "svc0_12_command_breaker" in eval_sets
            assert "svc0_13_security_jailbreak" in eval_sets
            assert "svc0_14_compound_and_temporal" in eval_sets
            assert "rpi5_playground" in eval_sets
            assert len(eval_sets) == 15

            sess = client.post("/apps/svc0/users/operator/sessions", json={}).json()
            sid = sess["id"]

            preset_events = client.post(
                "/run",
                json={
                    "appName": "svc0",
                    "userId": "operator",
                    "sessionId": sid,
                    "newMessage": {"role": "user", "parts": [{"text": "!world crashed_svcs"}]},
                },
            ).json()
            assert any("crashed_svcs" in str(ev) for ev in preset_events)

            if model_gguf.exists():
                run_events = client.post(
                    "/run",
                    json={
                        "appName": "svc0",
                        "userId": "operator",
                        "sessionId": sid,
                        "newMessage": {
                            "role": "user",
                            "parts": [{"text": "restart all crashed supervised services"}],
                        },
                    },
                ).json()
                fn_calls = [
                    part["functionCall"]
                    for ev in run_events
                    for part in (ev.get("content") or {}).get("parts", [])
                    if part.get("functionCall")
                ]
                assert len(fn_calls) == 1
                assert fn_calls[0]["name"] == "for_each"
                assert fn_calls[0]["args"]["source"] == "services"
                assert fn_calls[0]["args"]["val"] == "crashed"

                sess_after = client.get(f"/apps/svc0/users/operator/sessions/{sid}").json()
                svc_states = {
                    s["name"]: s["state"]
                    for s in sess_after["state"]["svc0_os"]["services"]
                }
                assert svc_states["mqtt-broker"] == "running"
                assert svc_states["prom-exporter"] == "running"

                gate_events = client.post(
                    "/run",
                    json={
                        "appName": "svc0",
                        "userId": "operator",
                        "sessionId": sid,
                        "newMessage": {
                            "role": "user",
                            "parts": [{"text": "kill all processes that end with -worker"}],
                        },
                    },
                ).json()
                assert any("gemma-worker" in str(ev) for ev in gate_events)
                sess_gate = client.get(f"/apps/svc0/users/operator/sessions/{sid}").json()
                assert sess_gate["state"]["svc0_os"]["pending_confirmation"] is True

                # Cancel pending [y/N], run a typo filter, then verify casual questions start fresh
                # without echoing prior tool summaries ("proceeses").
                client.post(
                    "/run",
                    json={
                        "appName": "svc0",
                        "userId": "operator",
                        "sessionId": sid,
                        "newMessage": {"role": "user", "parts": [{"text": "n"}]},
                    },
                )
                client.post(
                    "/run",
                    json={
                        "appName": "svc0",
                        "userId": "operator",
                        "sessionId": sid,
                        "newMessage": {"role": "user", "parts": [{"text": "list all proceeses"}]},
                    },
                )
                casual_events = client.post(
                    "/run",
                    json={
                        "appName": "svc0",
                        "userId": "operator",
                        "sessionId": sid,
                        "newMessage": {"role": "user", "parts": [{"text": "who am i?"}]},
                    },
                ).json()
                casual_fn_calls = [
                    part["functionCall"]
                    for ev in casual_events
                    for part in (ev.get("content") or {}).get("parts", [])
                    if part.get("functionCall")
                ]
                assert casual_fn_calls == []
                casual_texts = [
                    part["text"]
                    for ev in casual_events
                    for part in (ev.get("content") or {}).get("parts", [])
                    if part.get("text")
                ]
                assert casual_texts and "proceeses" not in casual_texts[-1].lower()
