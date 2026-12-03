"""Reference-independent routing of sound-event evidence before ASR segmentation."""
import math

from dataflow.utils.speech.benchmark import union

SPEECH = frozenset({
    'Speech', 'Male speech, man speaking', 'Female speech, woman speaking',
    'Child speech, kid speaking', 'Conversation', 'Narration, monologue',
    'Whispering', 'Speech synthesizer', 'Hubbub, speech noise, speech babble',
    'Babbling', 'Shout', 'Yell', 'Children shouting',
})
VOICE_UNCERTAIN = frozenset({'Human voice', 'Human sounds', 'Human group actions', 'Crowd', 'Children playing'})
VOCAL_OTHER = frozenset({'Singing', 'Male singing', 'Female singing', 'Child singing',
    'Synthetic singing', 'Humming', 'Chant', 'Choir', 'Rapping', 'Mantra', 'Yodeling'})
NON_SPEECH = frozenset({'Music', 'Generic impact sounds', 'Bang', 'Hammer', 'Knock',
    'Smash, crash', 'Thump, thud', 'Whack, thwack', 'Clang', 'Clatter', 'Clunk',
    'Slam', 'Slap, smack', 'Tap', 'Thunk', 'Crockery breaking and smashing',
    'Glass shatter', 'Breaking', 'Chop', 'Crack', 'Stomp, stamp'})

POLICY = dict(version='sed-routing-2', detection_threshold=.3, speech_guard_threshold=.3,
              event_threshold=.5, voice_padding_seconds=.5, minimum_skip_seconds=1.,
              scene_coverage=.7, maximum_scene_seconds=120.,
              unknown_action='asr', vocal_other_action='skip_without_asr_or_subset_scoring',
              speech_labels=sorted(SPEECH), voice_uncertain_labels=sorted(VOICE_UNCERTAIN),
              vocal_other_labels=sorted(VOCAL_OTHER), non_speech_labels=sorted(NON_SPEECH),
              generic_noise_action='never exclude on noise or VAD alone')


def route_events(events, frames, sr=16000):
    """Partition every sample once, without consulting text, CER, or references.

    Low-threshold speech/broad voice evidence protects +/-0.5s. A <=120s scene
    with >=70% explicit events and no protected voice may be held as a whole,
    including small detector gaps; that inference is recorded, not acoustic truth.
    Other skips only use explicit >=0.5 events lasting >=1s after protection.
    Singing/humming is skipped too, never described as absence of human voice.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0 or sr <= 0:
        raise ValueError('Positive audio frames/sample rate required')
    if not isinstance(events, list):
        raise ValueError('Missing SED evidence must not become silence')
    protected, nonspeech, vocals = [], [], []
    for event in events:
        label = event.get('label')
        a, b, score = [event.get(k) for k in ('start_seconds', 'end_seconds', 'confidence')]
        if (not isinstance(label, str) or any(isinstance(v, bool) or not isinstance(v, (int, float))
            or not math.isfinite(v) for v in (a,b,score)) or not 0 <= a <= b <= frames/sr+1e-6
            or not 0 <= score <= 1):
            raise ValueError('Invalid SED evidence')
        lo, hi = max(0, round(a*sr)), min(frames, round(b*sr))
        if hi <= lo:
            continue
        if label in SPEECH | VOICE_UNCERTAIN and score >= POLICY['speech_guard_threshold']:
            pad = round(POLICY['voice_padding_seconds']*sr)
            protected.append((max(0,lo-pad),min(frames,hi+pad)))
        if score >= POLICY['event_threshold']:
            if label in NON_SPEECH:
                nonspeech.append((lo,hi))
            if label in VOCAL_OTHER:
                vocals.append((lo,hi))
    protected, nonspeech, vocals = [union(x) for x in (protected,nonspeech,vocals)]
    explicit = union(nonspeech+vocals)
    coverage = sum(b-a for a,b in explicit)/frames
    if not protected and frames/sr <= POLICY['maximum_scene_seconds'] and coverage >= POLICY['scene_coverage']:
        route = 'skip_non_speech'
        timeline = [dict(start_sample=0,end_sample=frames,route=route,
                         reason=('dominant_nonspoken_vocal_scene' if vocals else
                                 'dominant_event_scene_without_detected_speech'),scene_inference=True)]
    else:
        cuts = sorted({0,frames,*[t for spans in (protected,nonspeech,vocals) for a,b in spans for t in (a,b)]})
        timeline=[]
        def active(spans,a,b):return any(x<b and y>a for x,y in spans)
        for a,b in zip(cuts,cuts[1:]):
            if active(protected,a,b):
                route, reason = 'asr','speech_or_uncertain_voice_protected'
            elif active(vocals,a,b):
                route, reason = 'skip_non_speech','nonspoken_vocal_candidate'
            elif active(nonspeech,a,b):
                route, reason = 'skip_non_speech','explicit_non_speech_event'
            else:
                route, reason = 'asr','unknown_keep_for_asr'
            if timeline and timeline[-1]['route']==route and timeline[-1]['reason']==reason:
                timeline[-1]['end_sample']=b
            else:
                timeline.append(dict(start_sample=a,end_sample=b,route=route,reason=reason,scene_inference=False))
        for row in timeline:
            if row['route']!='asr' and row['end_sample']-row['start_sample']<POLICY['minimum_skip_seconds']*sr:
                row.update(route='asr',reason='short_event_keep_context')
    assert timeline[0]['start_sample']==0 and timeline[-1]['end_sample']==frames
    assert all(a['end_sample']==b['start_sample'] for a,b in zip(timeline,timeline[1:]))
    return dict(timeline=timeline,explicit_event_coverage=coverage,policy=dict(POLICY),
                human_voice_absence_confirmed=False)


def asr_scopes(routing, scopes):
    return union((max(a,r['start_sample']),min(b,r['end_sample'])) for a,b in scopes
                 for r in routing['timeline'] if r['route']=='asr' and r['start_sample']<b and r['end_sample']>a)
