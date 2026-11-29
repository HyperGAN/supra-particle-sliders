from types import SimpleNamespace

import pytest
from PIL import Image

from supra.vibe import SupraVibe, file_hash, main, pair_checker, training_manifest


def test_curated_media_must_match_collection_receipt(tmp_path):
    vibe = pytest.importorskip('particle_sliders_vibe')

    media = tmp_path / 'native.png'
    Image.new('RGB', (256, 256)).save(media)
    changed = tmp_path / 'changed.png'
    Image.new('RGB', (256, 256), 'red').save(changed)
    output = dict(path=str(media), sha256=file_hash(media))
    edited = dict(path=str(changed), sha256=file_hash(changed))
    case = dict(seed=7, gain=0.75,
                neutral=dict(output=output, judgment=dict(score=0.1, presentation=dict(source_sha256=output['sha256']))),
                positive=dict(output=edited, judgment=dict(score=0.85, presentation=dict(source_sha256=edited['sha256']))))
    ranking = [dict(prompt=dict(neutral='knight', positive='boss knight'),
                    fitness=0.75, cases=[case])]
    collection = dict(identity=dict(schema=vibe.SCHEMA, product=dict(product='supra-particle-sliders')),
                      rounds=[dict(index=0, ranking=ranking)])

    check = lambda c: dict(inputs=dict(neutral=output['sha256'], positive=edited['sha256']), judgment=dict(score=1))
    assert training_manifest(collection, check_pair=check)['rows'][0]['seed'] == 7
    Image.new('RGB', (256, 256), 'blue').save(media)
    with pytest.raises(ValueError, match='curated Supra media changed'):
        training_manifest(collection, check_pair=check)


def test_changed_judge_presentation_is_rejected_before_scoring(tmp_path):
    calls = []

    def score(vibe, output, *, request_id):
        calls.append(request_id)
        with Image.open(output['path']) as image:
            assert image.size == (512, 512)
        return {'score': 1.0}

    product = SupraVibe.__new__(SupraVibe)
    product.workflows = SimpleNamespace(score=score)
    product.score_directory = tmp_path / 'judgments'
    native = tmp_path / 'native.png'
    Image.new('RGB', (256, 256)).save(native)
    output = {'path': str(native), 'sha256': file_hash(native)}

    presentation = product.score('boss', output, request_id='first')['presentation']
    assert product.score('boss', output, request_id='repeat')['presentation'] == presentation
    Image.new('RGB', (512, 512), 'blue').save(presentation['presented'])
    with pytest.raises(ValueError, match='judge presentation differs'):
        product.score('boss', output, request_id='tampered')
    assert calls == ['first', 'repeat']


def test_invalid_min_score_is_rejected_before_collection(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(['--vibe', 'boss', '--out', str(tmp_path), '--min-score', 'nan'])
    assert error.value.code == 2
    assert '--min-score must be in [0,1]' in capsys.readouterr().err


def test_manifest_keeps_best_intact_distinct_prompt_pair_and_binds_evidence(tmp_path):
    vibe = pytest.importorskip('particle_sliders_vibe')
    from copy import deepcopy

    def candidate(n, p, seed):
        prompt = dict(neutral='a tree', positive='A golden tree')
        case = dict(seed=seed, gain=p-n)
        for side, score in [('neutral', n), ('positive', p)]:
            path = tmp_path / f'{side}-{seed}.png'
            Image.new('RGB', (256, 256), (seed, 64 if side == 'positive' else 0, 32)).save(path)
            case[side] = dict(output=dict(path=str(path), sha256=file_hash(path)), judgment=dict(score=score, presentation=dict(source_sha256=file_hash(path))))
        return dict(prompt=prompt, fitness=p-n, cases=[case])

    weaker, broken, best, baseline = (candidate(.18, .80, 1), candidate(.01, .98, 2),
                                      candidate(.10, .90, 3), candidate(.75, .99, 4))
    best['prompt']['neutral'] = 'A   TREE'
    single = deepcopy(best)
    single['prompt'] = dict(neutral='bowl', positive='gold bowl')
    single['cases'][0]['positive']['output'] = single['cases'][0]['neutral']['output']
    single['cases'][0]['positive']['judgment']['presentation']['source_sha256'] = single['cases'][0]['neutral']['output']['sha256']
    collection = dict(identity=dict(schema=vibe.SCHEMA, product=dict(product='supra-particle-sliders')),
                      rounds=[dict(index=i, ranking=[x]) for i,x in enumerate([weaker, broken, best, baseline, single])])
    calls = []
    def judge(_vibe, output, *, request_id):
        with Image.open(output['path']) as panel:
            assert panel.size == (1024, 512)
            seed = panel.getpixel((0, 0))[0]
            assert panel.getpixel((513, 0)) == (seed, 64, 32)
        calls.append(seed)
        return dict(score=0 if seed == 2 else 1)

    check = pair_checker(SimpleNamespace(score=judge, identity={'judge':'test'}), tmp_path, 'gold', False, scope='test-collection')
    manifest = training_manifest(collection, check_pair=check)
    assert [row['seed'] for row in manifest['rows']] == [3]
    assert calls == [2, 3]
    assert training_manifest(collection, check_pair=check) == manifest
    assert calls == [2, 3]

    baseline['cases'][0]['gain'] = .95
    with pytest.raises(ValueError, match='gain disagrees'):
        training_manifest(collection, check_pair=check)
