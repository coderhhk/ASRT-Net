"""Signal-cleaning helpers extracted from the VEED ICA pipeline."""

import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from scipy import signal

from .features import MAIN

CAP = None
PROTOCOL=dict(version='conservative_v1',fs_output=500,filter_fit_hz=[1,100],
    filter_final_hz=[1,75],filter='4th-order Butterworth SOS forward-backward; separate valid stretches',
    notch='50 Hz, Q=35, all participants; forward-backward',
    reference='good scalp channel average before ICA; all 62 average after interpolation',
    montage='generic device-cap coordinates from CURRY parameter file; not individual digitization',
    ica='Picard, extended=True, ortho=False (extended Infomax objective), tol=1e-6, max_iter=500, random_state=20261103',
    fit_samples='up to 200 uniformly spaced valid 4-second epochs at 250 Hz (800 seconds); no baseline correction',
    component_rules='eye >=0.80; muscle >=0.90 AND 30-90/1-90 power >=0.35; line/channel >=0.95; brain probability <0.10 for all exclusions; no automatic other/heart exclusion',
    masks='source saturation/flat/jumps with 2s padding, filter edges 2s, residual 1s amplitude/muscle flags',
    residual_p2p_uv=200,residual_rms_floor_uv=0.1,
    muscle_residual='1-second 30-70Hz Hilbert envelope: robust z >5 AND >=4 scalp channels',
    alignment='all original native samples, markers and task boundaries retained; never concatenate across rejected time',
    manual_confirmed_bad_channels={})


def write_json(p,x):
    def default(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=default),encoding='utf-8')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def runs(mask):
    z=np.diff(np.r_[False,mask,False].astype(np.int8));return list(zip(np.flatnonzero(z==1),np.flatnonzero(z==-1)))


def expanded(mask,pad):
    out=mask.copy()
    for a,b in runs(mask):out[max(0,a-pad):min(len(out),b+pad)]=True
    return out


def montage():
    t=CAP.read_text(encoding='utf-8-sig')
    def section(k):return t.split(k+' START_LIST',1)[1].split(k+' END_LIST',1)[0].splitlines()[1:]
    names=[l.strip() for l in section('LABELS') if l.strip()]
    xyz=np.array([[float(v) for v in l.split()] for l in section('SENSORS') if l.strip()])*.001
    assert len(names)==len(xyz)==64
    xyz[:,:2]*=-1;xyz[:,2]-=.065
    return mne.channels.make_dig_montage(ch_pos={c:xyz[names.index(c)] for c in MAIN},
        nasion=[0,.115,0],lpa=[-.09,0,0],rpa=[.09,0,0],coord_frame='head')


def info(fs,bads=()):
    i=mne.create_info(MAIN,fs,'eeg');i.set_montage(montage());i['bads']=list(bads)
    return i


def filter_valid(x,valid,fs):
    # Reflection at each valid stretch; BAD boundaries never bridged by filtering.
    y=x.copy();sos=signal.butter(4,[1,100],btype='bandpass',fs=fs,output='sos')
    b,a=signal.iirnotch(50,35,fs=fs)
    for start,end in runs(valid):
        if end-start<fs:continue
        y[:,start:end]=signal.sosfiltfilt(sos,signal.filtfilt(b,a,x[:,start:end],axis=-1),axis=-1)
    return y


def flat_masks(x,fs):
    masks=[];fractions=[]
    for v in x:
        equal=np.diff(v)==0;mask=np.zeros(len(v),bool)
        for a,b in runs(equal):
            # ADC plateau >=100ms above 800uV, or any flat run >=500ms.
            if b-a>=int(.5*fs) or (b-a>=int(.1*fs) and abs(v[a])>=800e-6):mask[a:b+1]=True
        masks.append(mask);fractions.append(mask.mean())
    return masks,np.array(fractions)


