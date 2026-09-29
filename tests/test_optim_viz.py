"""Viewer regressions: modern JSONL coverage, Craftax observations, real ID prompts."""
import asyncio
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'offline_learning'))
import build_optim_viz as V
import invdyn_core as C


def test_craftax_layers_do_not_use_arc_palette_and_pixels_are_embedded(tmp_path):
    obs = 'GRID0\n[[21,2]]\nGRID1\n[[5,0]]\nGRID2\n[[0,0]]\nVEC\n[9,8,7]'
    result = V.grid_summary(obs)
    assert result['kind'] == 'layers'
    assert result['layers']['GRID0'] == [[21, 2]]
    assert result['vector'] == [9, 8, 7]
    assert V.movement(obs, obs)['kind'] == 'nochange'
    png = tmp_path / 'frame.png'
    png.write_bytes(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6xKkAAAAASUVORK5CYII='))
    image = V.grid_summary(str(png))
    assert image['kind'] == 'image'
    assert base64.b64decode(V.IMAGE_POOL[image['image']].split(',', 1)[1]) == png.read_bytes()
    assert V.grid_summary('[["black","green"]]') == {'h': 1, 'w': 2, 'cells': [[0, 1, 'green']], 'bg': 'black'}


def test_jsonl_only_run_has_all_cells_and_preserves_gate_and_contrastive_scores(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    run.mkdir()
    tr = V.Transition('[[1]]', '[[2]]', 'up')
    monkeypatch.setattr(V, 'reconstruct_split', lambda args: ([{'tr': tr, 'choices': ['up', 'left']}], [], ['up', 'left']))
    candidates = [{'idx': i, 'parents': [] if i == 0 else [0], 'train_score': score,
                   'perception': f'code{i}', 'world_knowledge': ''} for i, score in enumerate([0.0, 0.5])]
    (run / 'candidates.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in candidates))
    preds = [dict(cand_hash=V.content_hash(c['perception'], ''), tr_hash=V.content_hash(tr.x_t, tr.x_t1, tr.action),
                  pred=['up'] if i == 0 else ['up', 'left'], id_score=1.0 if i == 0 else 0.5,
                  id_hit=True, id_set_size=i + 1, cfd_score=1.0, cfd_pred=2,
                  cfd_prompt='saved CFD question', cfd_response='saved CFD answer',
                  gate_zeroed=i == 0, score=c['train_score']) for i, c in enumerate(candidates)]
    (run / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in preds))
    (run / 'process_log.jsonl').write_text(json.dumps({'i': 1, 'selected': 0, 'new_idx': 1,
        'new_score': 0.5, 'verdict': 'accepted'}) + '\n')
    model = V.build_model(SimpleNamespace(run_dir=run))
    assert model['cand_cols'] == [0, 1]
    assert len(model['cells']) == 2
    assert model['timeline'] == [{'i': 1, 'selected': 0, 'born': 1, 'val_mean': 0.5}]
    gated, partial = model['cells']['0,0'], model['cells']['0,1']
    assert gated['score'] == 0 and gated['det']['id_score'] == 1
    assert gated['det']['gate_zeroed'] and gated['det']['cfd_score'] == 1
    assert partial['label'] == '{up, left}' and partial['ok'] is None
    assert partial['det']['cfd_prompt'] == 'saved CFD question'


def test_historical_run_log_still_supplies_cells(tmp_path, monkeypatch):
    tr = V.Transition('[[1]]', '[[2]]', 'up')
    monkeypatch.setattr(V, 'reconstruct_split', lambda args: ([{'tr': tr}], [], ['up']))
    (tmp_path / 'candidates.json').write_text(json.dumps([{'perception': '', 'world_knowledge': ''}]))
    (tmp_path / 'run_log.json').write_text(json.dumps([{'i': 0, 'selected_program_candidate': 0,
        'subsample_ids': [0], 'subsample_scores': [1.0]}]))
    model = V.build_model(SimpleNamespace(run_dir=tmp_path))
    assert model['cand_cols'] == [0]
    assert model['cells']['0,0']['score'] == 1
    assert model['cells']['0,0']['ok'] is True


@pytest.mark.parametrize('context_k', [0, 1])
def test_reconstructed_set_prompt_matches_scorer(context_k, monkeypatch):
    captured = []

    async def fake_call(*args, **kwargs):
        captured.append(args[1])
        return '<actions>\nup\n</actions>', 0.0

    monkeypatch.setattr(C, '_llm_call', fake_call)
    actions = ['noop', 'up', 'do']
    monkeypatch.setattr(C, 'DEFAULT_KNOWLEDGE', C.default_knowledge_for('craftax', actions))
    code = 'def perceive(history):\n    return history[-1]\n'
    tr = V.Transition('current', 'next', 'up', ctx_prev=[('previous', 'noop')])
    row = {'choices': ['up', 'do'], 'z_t': 'current', 'z_t1': 'next'}
    if context_k:
        win, _ = C.build_window(code, tr)
        asyncio.run(C.predict_action_set_from_window(None, win, '', row['choices'], asyncio.Semaphore(1)))
    else:
        asyncio.run(C.predict_action_set(None, row['z_t'], row['z_t1'], '', row['choices'], asyncio.Semaphore(1)))
    prompt, exact, raw = V.reconstruct_test_prompts(row, row, tr, code, '', context_k,
        id_set_loss=True, env_name='craftax', actions=actions)
    assert exact is True
    assert prompt == captured[0]
    assert 'click ROW COL' not in prompt
    assert 'SET of plausible hidden actions' in raw
