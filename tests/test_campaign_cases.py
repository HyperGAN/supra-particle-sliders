from pathlib import Path
from types import SimpleNamespace

import yaml

from supra.campaign import SupraCampaignRun


def test_verification_cases_report_exposure_of_the_actual_rendered_prompt():
    config = yaml.safe_load((Path(__file__).resolve().parents[1]
                            / 'configs/supra/prompts-final-boss.yaml').read_text())
    config['verification'].append(dict(name='preservation', prompt=config['preservation'][0],
                                       teacher='unseen preservation variant'))
    campaign = SupraCampaignRun(None, SimpleNamespace(config=config), None, None)
    cases = list(campaign.render_cases())
    assert len(cases) == 5 * 2 * 4
    for case in cases:
        expected = (case['row_id'] in {'bridge_heldout', 'fruit_control'}
                    or (case['row_id'], case['label']) == ('preservation', 'teacher'))
        assert case['heldout_training'] is expected
