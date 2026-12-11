"""Shared channel order, EEG feature extraction, and per-subject scaling."""

import configparser
import numpy as np
from scipy import signal

MAIN='FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2'.split()
BANDS = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 50))


def read_header(path):
    text=path.read_text(encoding='utf-8-sig');p=configparser.ConfigParser(interpolation=None);p.read_string(text.split('\n',1)[1]);c=p['Common Infos']
    binary_format=p['Binary Infos']['BinaryFormat'] if p.has_section('Binary Infos') else c['BinaryFormat']
    assert c['DataOrientation']=='MULTIPLEXED' and binary_format=='IEEE_FLOAT_32'
    entries=[p['Channel Infos'][k].split(',') for k in sorted(p['Channel Infos'],key=lambda s:int(s[2:]))]
    names=[x[0] for x in entries];scales=np.array([float(x[2])*{'µV':1,'μV':1,'uV':1,'V':1e6,'mV':1e3}[x[3]] for x in entries])
    binary=path.parent/c['DataFile'];marker=path.parent/c['MarkerFile']
    assert binary.exists() and marker.exists() and len(names)==int(c['NumberOfChannels']) and binary.stat().st_size%(4*len(names))==0
    return names,scales,1e6/float(c['SamplingInterval']),binary,marker,text


def lds(y):
    u=np.empty_like(y,dtype=np.float64);v=np.empty(len(y));p=.01;prior=y.mean(0)
    gain=p/(p+1);u[0]=prior+gain*(y[0]-prior);v[0]=(1-gain)*p
    for t in range(1,len(y)):
        p=v[t-1]+.0001;gain=p/(p+1);u[t]=u[t-1]+gain*(y[t]-u[t-1]);v[t]=(1-gain)*p
    for t in range(len(y)-2,-1,-1):
        gain=v[t]/(v[t]+.0001);u[t]+=gain*(u[t+1]-u[t])
    return u


def fit(frames):
    assert frames.ndim==3 and frames.shape[1:]==(62,5) and len(frames)>0 and np.isfinite(frames).all()
    frames=frames.astype(np.float64)
    mean=frames.mean(axis=0);std=np.maximum(frames.std(axis=0),1e-5)
    assert mean.shape==std.shape==(62,5)
    return mean,std


def transform(x,mean,std):
    assert x.shape[-2:]==mean.shape==std.shape==(62,5)
    result=((x-mean)/std).astype(np.float32)
    assert np.isfinite(result).all();return result


def differential_entropy(frames, sampling_hz, bands=BANDS, power_floor=1e-20):
    """Compute DE for a batch of shape (frames, channels, samples)."""
    hz, psd = signal.periodogram(
        frames, fs=sampling_hz, window="hann", detrend="constant", axis=-1
    )
    power = np.stack(
        [psd[..., (hz >= lo) & (hz < hi)].sum(axis=-1) * (hz[1] - hz[0])
         for lo, hi in bands],
        axis=-1,
    )
    if power_floor is None:
        if not (power > 0).all():
            raise ValueError("SEED DE requires positive band power.")
    else:
        power = np.maximum(power, power_floor)
    return (0.5 * np.log(2 * np.pi * np.e * power)).astype(np.float32)
